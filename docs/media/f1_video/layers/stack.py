#!/usr/bin/env python3
"""Stack the in-stack layers of layers.json and compare every frame with the reference video frames.

    python3 stack.py [--ref DIR] [--frames all|a-b|f,f,...] [--workers N] [--json OUT]
                     [--write-3d DIR] [--write-all DIR] [--source png|mov] [--mov-decode rgba64|rgba]

Independent of the build agents' own checks: it reads only layers.json, the layer PNGs and the
reference frames.

--ref DIR        the flattened frames to compare with. Default: layers.json "reference_frames" (relative to
                 the pipeline folder): the current cut's own flattened frames, render/final_text/frames for
                 the smoke cut (layers/build_layers_json.py CUT). Without that key --ref is required.

Stacking: bottom -> top in layers.json 'order', every layer a straight-alpha RGBA PNG,
Normal blend ("over") in 8-bit sRGB, starting from opaque black:
    out = src * a + dst * (1 - a),  a = alpha / 255
Two variants are computed in the same pass:
    round8 (the measured one): the result is rounded to 8 bits after every layer, as an 8-bit
           editor or an 8-bit compositor would hold it;
    float:  no rounding until the end (a 32-bit float editor).
A layer with no PNG for a frame is transparent on that frame.

Metrics, per frame and per R/G/B channel, of |stack - reference| in 8-bit levels:
    mean, p99.9 (inverted-CDF percentile of the integer differences: the smallest d with
    count(|diff| <= d) >= 0.999 N), max, and the number of pixels with any channel > 4.
Target: every channel mean < 0.5 and p99.9 <= 4 on every frame.

--source mov     stack the editor clips (mov/<name>.mov, as in the zip) instead of the PNGs: each clip is
                 decoded with ffmpeg (BT.709 limited range, the clip's own tags) and placed at its
                 first_video_frame; default JSON stack_check_mov_<decode>.json.
--mov-decode     rgba64 (default): decoded at 16 bits per channel and rounded to 8 here (what a 16-bit or
                 float editor gets); rgba: ffmpeg's own 8-bit output (its 12 -> 8 bit alpha step is off by
                 one level on some edge pixels).
--write-3d DIR   also writes the round8 stack of the 3D in-stack layers only (RGB PNG, %04d.png),
                 i.e. the video without text, and compares it with <ref>/../frames3d if present.
--write-all DIR  writes the round8 stack of all in-stack layers (RGB PNG).
                 Both are refused (render/out_guard.py) if DIR is or goes through a symlink, lies inside
                 video_ref (or another frozen folder), holds symlinks, or is the reference's own folder.
                 Frames are written to a temporary file and renamed into place.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "render"))
from out_guard import check_out_dir, safe_save            # noqa: E402
SCALE_OUT = "scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int"   # as make_movs.py
MOV_CHUNK = 10
TARGET_MEAN = 0.5
TARGET_P999 = 4

G = {}


def load_rgba(p):
    im = Image.open(p)
    if im.mode != "RGBA":
        raise SystemExit(f"{p}: mode {im.mode}, expected RGBA")
    return np.asarray(im)


def over(dst, rgba, rounding):
    a = rgba[..., 3:4].astype(np.float32) * (1.0 / 255.0)
    src = rgba[..., :3].astype(np.float32)
    out = src * a + dst * (1.0 - a)
    if rounding:
        out = np.floor(out + 0.5)
    return out


def stats(stack_f, ref):
    """stack_f: float HxWx3 (already integral for round8), ref uint8 HxWx3."""
    s = np.clip(np.floor(stack_f + 0.5), 0, 255).astype(np.int16)
    d = np.abs(s - ref.astype(np.int16)).astype(np.uint8)
    n = d.shape[0] * d.shape[1]
    out = {"mean": [], "p999": [], "max": []}
    for c in range(3):
        h = np.bincount(d[..., c].ravel(), minlength=256)
        cum = np.cumsum(h)
        out["mean"].append(float((h * np.arange(256)).sum() / n))
        out["p999"].append(int(np.searchsorted(cum, 0.999 * n)))
        out["max"].append(int(np.nonzero(h)[0].max()))
    out["px_gt4"] = int((d.max(axis=2) > 4).sum())
    return out, s.astype(np.uint8)


def init(cfg):
    G.update(cfg)


def decode_mov(path, k0, k, decode, w, h):
    """k frames of a clip from clip frame k0 (every ProRes frame is a key frame, so -ss is exact)."""
    fmt = "rgba64le" if decode == "rgba64" else "rgba"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{(k0 - 0.25) / 30.0:.6f}", "-i", str(path),
           "-frames:v", str(k), "-vf", f"{SCALE_OUT},format={fmt}", "-f", "rawvideo", "-pix_fmt", fmt, "-"]
    r = subprocess.run(cmd, check=True, capture_output=True)
    a = np.frombuffer(r.stdout, np.uint16 if decode == "rgba64" else np.uint8)
    if a.size != k * w * h * 4:
        raise SystemExit(f"{path}: decoded {a.size} values for {k} frames from clip frame {k0}")
    if decode == "rgba64":
        a = np.clip(np.floor(a.astype(np.float64) / 257.0 + 0.5), 0, 255).astype(np.uint8)
    return a.reshape(k, h, w, 4)


def layer_frames(f):
    """{layer name: RGBA uint8} for one frame from the PNGs (missing = transparent)."""
    out = {}
    for L in G["layers"]:
        p = Path(G["root"]) / L["png_dir"] / f"{f:04d}.png"
        if p.exists():
            out[L["name"]] = load_rgba(p)
    return out


def stack_frame(f, have):
    t0 = time.time()
    h, w = G["size"][1], G["size"][0]
    acc_r = np.zeros((h, w, 3), np.float32)
    acc_f = np.zeros((h, w, 3), np.float32)
    used = []
    res = {"frame": f}
    for L in G["layers"]:
        rgba = have.get(L["name"])
        if rgba is not None:
            if rgba.shape[:2] != (h, w):
                raise SystemExit(f"{L['name']} frame {f}: size {rgba.shape[1]}x{rgba.shape[0]}")
            acc_r = over(acc_r, rgba, True)
            acc_f = over(acc_f, rgba, False)
            used.append(L["name"])
        if L["name"] == G["last_3d"]:
            # 3D-only stack (no text): compare with frames3d and optionally write it
            if G.get("ref3d"):
                ref3d = np.asarray(Image.open(Path(G["ref3d"]) / f"{f:04d}.png").convert("RGB"))
                res["vs_frames3d"], s3 = stats(acc_r, ref3d)
            else:
                s3 = np.clip(acc_r, 0, 255).astype(np.uint8)
            if G.get("write_3d"):
                safe_save(Image.fromarray(s3), Path(G["write_3d"]) / f"{f:04d}.png", compress_level=1)
    ref = np.asarray(Image.open(Path(G["ref"]) / f"{f:04d}.png").convert("RGB"))
    res["round8"], s_all = stats(acc_r, ref)
    res["float"], _ = stats(acc_f, ref)
    if G.get("write_all"):
        safe_save(Image.fromarray(s_all), Path(G["write_all"]) / f"{f:04d}.png", compress_level=1)
    res["layers_present"] = used
    res["seconds"] = round(time.time() - t0, 3)
    return res


def do_frame(f):
    return stack_frame(f, layer_frames(f))


def do_chunk(chunk):
    """--source mov: a run of consecutive frames; each clip is decoded once for the run."""
    w, h = G["size"]
    a, b = chunk[0], chunk[-1]
    have = {f: {} for f in chunk}
    for L in G["layers"]:
        first, n = L["mov_first"], L["mov_frames"]
        lo, hi = max(a, first), min(b, first + n - 1)
        if lo > hi:
            continue
        dec = decode_mov(Path(G["root"]) / L["mov"], lo - first, hi - lo + 1, G["decode"], w, h)
        for i, f in enumerate(range(lo, hi + 1)):
            if f in have and dec[i][..., 3].any():
                have[f][L["name"]] = dec[i]
    return [stack_frame(f, have[f]) for f in chunk]


def passes(st):
    return max(st["mean"]) < TARGET_MEAN and max(st["p999"]) <= TARGET_P999


def summarize(results, key):
    rs = [r for r in results if key in r]
    if not rs:
        return None
    fails = [r["frame"] for r in rs if not passes(r[key])]
    wm = sorted(rs, key=lambda r: (-max(r[key]["mean"]), r["frame"]))[:10]
    wp = sorted(rs, key=lambda r: (-max(r[key]["p999"]), -max(r[key]["mean"]), r["frame"]))[:10]
    wx = sorted(rs, key=lambda r: (-max(r[key]["max"]), r["frame"]))[:10]
    row = lambda r: {"frame": r["frame"], "mean": [round(x, 4) for x in r[key]["mean"]],
                     "p999": r[key]["p999"], "max": r[key]["max"], "px_gt4": r[key]["px_gt4"]}
    return {
        "frames": len(rs),
        "frames_failing": fails,
        "frames_identical": sum(1 for r in rs if max(r[key]["max"]) == 0),
        "max_mean_per_channel": [round(max(r[key]["mean"][c] for r in rs), 4) for c in range(3)],
        "max_p999_per_channel": [max(r[key]["p999"][c] for r in rs) for c in range(3)],
        "max_abs_per_channel": [max(r[key]["max"][c] for r in rs) for c in range(3)],
        "mean_of_frame_means": round(float(np.mean([np.mean(r[key]["mean"]) for r in rs])), 4),
        "max_px_gt4": max(r[key]["px_gt4"] for r in rs),
        "worst10_by_mean": [row(r) for r in wm],
        "worst10_by_p999": [row(r) for r in wp],
        "worst10_by_max": [row(r) for r in wx],
    }


def parse_frames(s, n):
    if s == "all":
        return list(range(n))
    if "-" in s and "," not in s:
        a, b = map(int, s.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(HERE / "layers.json"))
    ap.add_argument("--ref", default=None, help="default: layers.json reference_frames")
    ap.add_argument("--frames", default="all")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--json", default=None)
    ap.add_argument("--source", choices=["png", "mov"], default="png")
    ap.add_argument("--mov-decode", choices=["rgba64", "rgba"], default="rgba64")
    ap.add_argument("--write-3d", default=None)
    ap.add_argument("--write-all", default=None)
    a = ap.parse_args()
    if a.json is None:
        a.json = str(HERE / ("stack_check.json" if a.source == "png" else f"stack_check_mov_{a.mov_decode}.json"))

    man = json.loads(Path(a.manifest).read_text())
    root = Path(a.manifest).resolve().parent
    if a.ref is None:
        if not man.get("reference_frames"):
            raise SystemExit("no --ref given and layers.json has no reference_frames: give --ref <flattened frames>")
        a.ref = str((root.parent / man["reference_frames"]).resolve())
        ref_from = "layers.json reference_frames (" + man["reference_frames"] + ")"
    else:
        ref_from = "--ref"
    if not Path(a.ref).is_dir():
        raise SystemExit(f"reference frames not found: {a.ref}")
    layers = sorted([L for L in man["layers"] if L["in_stack"]], key=lambda L: L["order"])
    last_3d = [L["name"] for L in layers if L["kind"] == "3d"][-1]
    ref3d = Path(a.ref).parent / "frames3d"
    for opt, d in (("--write-3d", a.write_3d), ("--write-all", a.write_all)):
        if d:
            p = check_out_dir(d, f"{opt} folder")
            for r in (a.ref, ref3d):
                if Path(r).exists() and os.path.realpath(p) == os.path.realpath(r):
                    raise SystemExit(f"refused: {opt} {d} is the reference folder {r} itself")
            os.makedirs(p, exist_ok=True)
            check_out_dir(p, f"{opt} folder")
            setattr(a, opt[2:].replace("-", "_"), str(p))
    cfg = {
        "layers": [{"name": L["name"], "png_dir": L["files"]["png_dir"], "mov": L["files"]["mov"]["path"],
                    "mov_first": L["files"]["mov"]["first_video_frame"], "mov_frames": L["files"]["mov"]["frames"]}
                   for L in layers],
        "decode": a.mov_decode,
        "root": str(root), "ref": a.ref, "ref3d": str(ref3d) if ref3d.is_dir() else None,
        "size": man["canvas"], "last_3d": last_3d, "write_3d": a.write_3d, "write_all": a.write_all,
    }
    frames = parse_frames(a.frames, man["frames"])
    print(f"stacking {len(layers)} layers ({', '.join(L['name'] for L in layers)}) on {len(frames)} frames, "
          f"{a.workers} workers; source {a.source}" + (f" ({a.mov_decode} decode)" if a.source == "mov" else "")
          + f"; reference {a.ref} ({ref_from})", flush=True)
    t0 = time.time()
    results = []
    with Pool(a.workers, initializer=init, initargs=(cfg,)) as pool:
        if a.source == "png":
            it = pool.imap(do_frame, frames, chunksize=2)
        else:
            runs, cur = [], []
            for f in frames:                       # runs of consecutive frames, at most MOV_CHUNK long
                if cur and (f != cur[-1] + 1 or len(cur) == MOV_CHUNK):
                    runs.append(cur)
                    cur = []
                cur.append(f)
            runs.append(cur)
            it = (r for rs in pool.imap(do_chunk, runs) for r in rs)
        for i, r in enumerate(it):
            results.append(r)
            if (i + 1) % 69 == 0:
                print(f"  {i + 1}/{len(frames)} frames, {time.time() - t0:.0f} s", flush=True)
    wall = time.time() - t0
    results.sort(key=lambda r: r["frame"])
    summary = {k: summarize(results, k) for k in ("round8", "float", "vs_frames3d")}
    ok = not summary["round8"]["frames_failing"]
    out = {
        "command": "cd layers && python3 stack.py " + " ".join(sys.argv[1:]),
        "manifest": str(Path(a.manifest).resolve()),
        "cut": man.get("cut"),
        "reference": a.ref,
        "reference_from": ref_from,
        "reference_resolved": os.path.realpath(a.ref),
        "reference_rel": (os.path.relpath(os.path.realpath(a.ref), os.path.realpath(root.parent))
                          if os.path.realpath(a.ref).startswith(os.path.realpath(root.parent) + os.sep) else None),
        "reference_3d": cfg["ref3d"],
        "frames_checked": "all" if len(frames) == man["frames"] else a.frames,
        "stack_order_bottom_to_top": [L["name"] for L in layers],
        "source": a.source if a.source == "png" else f"mov ({a.mov_decode} decode, BT.709 limited range)",
        "blend": "normal (straight-alpha over), 8-bit sRGB, from opaque black; missing PNG = transparent",
        "target": {"mean_abs_per_channel_lt": TARGET_MEAN, "p99_9_abs_per_channel_le": TARGET_P999,
                   "units": "8-bit levels (x/255)"},
        "measured_variant": "round8",
        "summary": {"passes_target_all_frames": ok, "wall_s": round(wall, 1), "workers": a.workers,
                    "frames": len(results), **{k: v for k, v in summary.items() if v is not None}},
        "per_frame": [{"frame": r["frame"],
                       "mean": [round(x, 4) for x in r["round8"]["mean"]],
                       "p999": r["round8"]["p999"], "max": r["round8"]["max"], "px_gt4": r["round8"]["px_gt4"],
                       "float_mean": [round(x, 4) for x in r["float"]["mean"]],
                       "float_p999": r["float"]["p999"], "float_max": r["float"]["max"],
                       **({"frames3d_mean": [round(x, 4) for x in r["vs_frames3d"]["mean"]],
                           "frames3d_p999": r["vs_frames3d"]["p999"], "frames3d_max": r["vs_frames3d"]["max"]}
                          if "vs_frames3d" in r else {}),
                       "layers_present": len(r["layers_present"])}
                      for r in results],
    }
    Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    s = summary["round8"]
    print(f"done in {wall:.0f} s -> {a.json}")
    for k in ("round8", "float", "vs_frames3d"):
        v = summary[k]
        if v:
            print(f"[{k}] frames {v['frames']}, failing {len(v['frames_failing'])}, identical {v['frames_identical']}, "
                  f"max mean {v['max_mean_per_channel']}, max p99.9 {v['max_p999_per_channel']}, "
                  f"max |diff| {v['max_abs_per_channel']}, max px>4 {v['max_px_gt4']}")
    print("worst 10 by mean (round8):", [(r["frame"], max(r["mean"])) for r in s["worst10_by_mean"]])
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
