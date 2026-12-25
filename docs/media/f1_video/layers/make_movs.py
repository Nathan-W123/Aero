#!/usr/bin/env python3
"""Make one editor clip per layer: QuickTime .mov, Apple ProRes 4444 with alpha, 30 fps.

    python3 make_movs.py [--only NAME[,NAME...]] [--codec prores|png] [--qscale Q] [--out DIR]
                         [--limit N] [--threads T]

For each layer of layers.json (in-stack layers and the alternates; a layer with a "switched_off" block,
whose element groups are off in edit/copy.json "groups", is skipped and left out of the report):
  * the clip covers the layer's span, first to last visible frame (clip length = span); frames
    between visible runs and frames with no PNG are fully transparent;
  * RGBA PNG (straight alpha, 8-bit sRGB) -> yuva444p10le with the BT.709 matrix, limited range
    (ffmpeg scale, accurate rounding), tagged bt709/bt709/bt709/tv; alpha is kept as is (straight);
  * --codec prores (default): prores_ks -profile:v 4444 -vendor apl0 -alpha_bits 16
    (--qscale Q switches from the default bit budget to a fixed quantiser);
    --codec png: QuickTime PNG (lossless RGBA) in .mov, for comparison;
  * ffprobe: codec, profile, pix_fmt, frame count, fps;
  * round trip: 3 frames (first visible, a middle visible, last visible) are decoded back to RGBA
    with the same BT.709 limited-range matrix (16 bits per channel, rounded to 8) and compared
    with the PNGs;
  * png_fingerprint: sha256 of the PNG files the clip was made from (layers/clip_status.py uses it to
    tell whether a clip is out of date).
Each clip is written to <name>.part.mov and renamed into place when ffmpeg has finished, so a failed
encode never leaves a half clip and an existing link or hard link is replaced, not written through.
Writes <out>/_mov_report.json: "movs" = the clips of layers.json's layers that are not switched off (the
download); "not_in_manifest" = report entries of clips whose layer is not in layers.json (05_fluid in the
smoke cut), kept so going back to that cut needs no re-encode. Switched-off layers are dropped.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from clip_status import fingerprint

HERE = Path(__file__).resolve().parent
SCRATCH = Path(os.environ.get("MOV_SEQ_TMP", "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp"))

SCALE_IN = "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int"
SCALE_OUT = "scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int"
TAGS = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]


def build_seq(L, root, blank, seqdir):
    first, last = L["span"]["frames"]
    if seqdir.exists():
        shutil.rmtree(seqdir)
    seqdir.mkdir(parents=True)
    png_dir = root / L["files"]["png_dir"]
    n_png = 0
    for f in range(first, last + 1):
        src = png_dir / f"{f:04d}.png"
        if src.exists():
            n_png += 1
        os.symlink(src if src.exists() else blank, seqdir / f"{f:04d}.png")
    return first, last, n_png


def encode(seqdir, first, n, out, codec, qscale, threads):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-threads", str(threads),
           "-framerate", "30", "-start_number", str(first), "-i", str(seqdir / "%04d.png"),
           "-frames:v", str(n)]
    if codec == "prores":
        cmd += ["-vf", SCALE_IN + ",format=yuva444p10le",
                "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le",
                "-vendor", "apl0", "-alpha_bits", "16"]
        if qscale is not None:
            cmd += ["-qscale:v", str(qscale)]
        cmd += TAGS
    else:
        cmd += ["-c:v", "png", "-pix_fmt", "rgba", "-pred", "mixed"]
    cmd += ["-r", "30", "-an", "-movflags", "+write_colr", str(out)]
    subprocess.run(cmd, check=True)
    return cmd


def probe(out):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                        "-show_entries", "stream=codec_name,codec_tag_string,profile,width,height,pix_fmt,"
                        "r_frame_rate,avg_frame_rate,nb_read_frames,nb_frames,color_space,color_transfer,"
                        "color_primaries,color_range:format=duration,size",
                        "-of", "json", str(out)], check=True, capture_output=True, text=True)
    j = json.loads(r.stdout)
    s, f = j["streams"][0], j["format"]
    return {
        "codec": s.get("codec_name"), "codec_tag": s.get("codec_tag_string"), "profile": s.get("profile"),
        "pix_fmt": s.get("pix_fmt"), "width": s.get("width"), "height": s.get("height"),
        "fps": s.get("r_frame_rate"), "avg_fps": s.get("avg_frame_rate"),
        "nb_frames": int(s.get("nb_read_frames") or 0), "nb_frames_header": int(s.get("nb_frames") or 0),
        "duration_s": float(f.get("duration", 0)), "bytes": int(f.get("size", 0)),
        "color": [s.get("color_space"), s.get("color_transfer"), s.get("color_primaries"), s.get("color_range")],
    }


def decode_frames(out, idxs, codec, w, h):
    # Decoded at 16 bits per channel and rounded to 8 bits here (x / 257). ffmpeg's own 12-bit ->
    # 8-bit alpha conversion is off by one level on about 1 in 10 edge pixels, although the stored
    # alpha maps one-to-one onto the original 8-bit values; the 16-bit path shows that.
    sel = "+".join(f"eq(n\\,{k})" for k in idxs)
    vf = f"select='{sel}'," + (SCALE_OUT + "," if codec == "prores" else "") + "format=rgba64le"
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(out), "-vf", vf,
                        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgba64le", "-"],
                       check=True, capture_output=True)
    a = np.frombuffer(r.stdout, np.uint16)
    assert a.size == len(idxs) * w * h * 4, (a.size, len(idxs))
    a = np.clip(np.floor(a.astype(np.float64) / 257.0 + 0.5), 0, 255).astype(np.uint8)
    return a.reshape(len(idxs), h, w, 4)


def compare(dec, png):
    """dec, png: HxWx4 uint8. Returns alpha and colour errors in 8-bit levels."""
    da = np.abs(dec[..., 3].astype(np.int16) - png[..., 3].astype(np.int16))
    ap = png[..., 3:4].astype(np.float32) / 255
    ad = dec[..., 3:4].astype(np.float32) / 255
    # premultiplied colour (what the layer adds over black) -- the visible error
    pm = np.abs(dec[..., :3].astype(np.float32) * ad - png[..., :3].astype(np.float32) * ap)
    vis = png[..., 3] > 0
    opaque = png[..., 3] == 255
    sc = np.abs(dec[..., :3].astype(np.int16) - png[..., :3].astype(np.int16)).max(axis=2)

    def pct(x, q):
        return float(np.percentile(x, q)) if x.size else 0.0
    return {
        "alpha_max_abs": int(da.max()), "alpha_px_diff": int((da > 0).sum()),
        "visible_px": int(vis.sum()),
        "premul_mean": round(float(pm.mean()), 4), "premul_p999": round(pct(pm, 99.9), 2),
        "premul_max": round(float(pm.max()), 2),
        "premul_mean_on_visible": round(float(pm[vis].mean()), 4) if vis.any() else 0.0,
        "straight_rgb_max_on_opaque": int(sc[opaque].max()) if opaque.any() else None,
        "straight_rgb_mean_on_opaque": round(float(sc[opaque].mean()), 4) if opaque.any() else None,
        "straight_rgb_p999_on_opaque": round(pct(sc[opaque], 99.9), 2) if opaque.any() else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(HERE / "layers.json"))
    ap.add_argument("--only", default=None)
    ap.add_argument("--codec", choices=["prores", "png"], default="prores")
    ap.add_argument("--qscale", type=int, default=None)
    ap.add_argument("--out", default=str(HERE / "mov"))
    ap.add_argument("--limit", type=int, default=None, help="test: encode only the first N frames of each span")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    man = json.loads(Path(a.manifest).read_text())
    root = Path(a.manifest).resolve().parent
    W, H = man["canvas"]
    layers = [L for L in man["layers"] if not L.get("switched_off")]
    skipped_off = [L["name"] for L in man["layers"] if L.get("switched_off")]
    if a.only:
        want = a.only.split(",")
        layers = [L for L in layers if L["name"] in want]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    blank = SCRATCH / "_mov_blank_rgba.png"
    Image.new("RGBA", (W, H), (0, 0, 0, 0)).save(blank)
    report_path = out_dir / "_mov_report.json"
    old = []
    if report_path.exists() and not a.limit:
        r = json.loads(report_path.read_text())
        old = r.get("movs", []) + r.get("not_in_manifest", [])
    old = {m["name"]: m for m in old}
    for L in layers:
        name = L["name"]
        t0 = time.time()
        seqdir = SCRATCH / f"_mov_seq_{name}"
        first, last, n_png = build_seq(L, root, blank, seqdir)
        n = last - first + 1 if a.limit is None else min(a.limit, last - first + 1)
        out = out_dir / f"{name}.mov"
        part = out_dir / f"{name}.part.mov"
        files = sorted((root / L["files"]["png_dir"]).glob("[0-9][0-9][0-9][0-9].png"))
        fp = fingerprint(files) if a.limit is None else None
        cmd = encode(seqdir, first, n, part, a.codec, a.qscale, a.threads)
        os.replace(part, out)
        t_enc = time.time() - t0
        pr = probe(out)
        # round-trip frames: first visible, middle visible (most alpha), last visible
        vis = [f for f in range(first, first + n) if (root / L["files"]["png_dir"] / f"{f:04d}.png").exists()]
        mid = vis[len(vis) // 2]
        picks = sorted(set([vis[0], mid, vis[-1]]))
        dec = decode_frames(out, [f - first for f in picks], a.codec, W, H)
        rt = []
        for i, f in enumerate(picks):
            png = np.asarray(Image.open(root / L["files"]["png_dir"] / f"{f:04d}.png"))
            rt.append({"video_frame": f, "clip_frame": f - first, **compare(dec[i], png)})
        shutil.rmtree(seqdir)
        ok = (pr["nb_frames"] == n and pr["fps"] == "30/1" and pr["width"] == W and pr["height"] == H
              and (pr["pix_fmt"] or "").startswith(("yuva", "rgba")) and all(r["alpha_max_abs"] == 0 for r in rt))
        m = {"name": name, "file": f"{out_dir.name}/{name}.mov", "span": [first, first + n - 1],
             "png_frames": n_png, "png_fingerprint": fp, **pr, "roundtrip": rt, "ok": ok,
             "encode_s": round(t_enc, 1), "codec_opt": a.codec, "qscale": a.qscale,
             "ffmpeg": " ".join(cmd).replace(str(seqdir), "<seq>").replace(str(out_dir), "<mov>")}
        old[name] = m
        worst_pm = max(r["premul_max"] for r in rt)
        print(f"{name:<26} {pr['codec']}/{pr['profile']} {pr['pix_fmt']} {pr['nb_frames']} fr @ {pr['fps']} "
              f"{pr['bytes'] / 1e6:8.1f} MB  {t_enc:5.1f} s  alpha err {max(r['alpha_max_abs'] for r in rt)}  "
              f"premul mean {max(r['premul_mean'] for r in rt):.3f} max {worst_pm:.1f}  {'ok' if ok else 'CHECK'}",
              flush=True)
    order = {L["name"]: i for i, L in enumerate(man["layers"])}
    for name in skipped_off:                       # switched off: no clip in the report (an old file may still be on disk)
        old.pop(name, None)
    if skipped_off:
        print("skipped (switched off in copy.json groups): " + ", ".join(skipped_off))
    movs = sorted((m for m in old.values() if m["name"] in order), key=lambda m: order[m["name"]])
    extra = sorted((m for m in old.values() if m["name"] not in order), key=lambda m: m["name"])
    if extra:
        print("kept in the report but not in layers.json (not in the download): " + ", ".join(m["name"] for m in extra))
    if not a.limit:
        tmp = report_path.with_name(report_path.name + ".tmp")
        tmp.write_text(json.dumps({"movs": movs, "total_bytes": sum(m["bytes"] for m in movs),
                                   "not_in_manifest": extra}, indent=1) + "\n")
        os.replace(tmp, report_path)
    print(f"total {sum(m['bytes'] for m in movs) / 1e9:.3f} GB in {len(movs)} files")


if __name__ == "__main__":
    sys.exit(main())
