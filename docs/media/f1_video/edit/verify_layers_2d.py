"""Check the 2D layers against a reference render, frame by frame.

    python3 verify_layers_2d.py <render dir> [<layers png dir>]

<render dir> must hold frames3d/ (3D only) and frames/ (the full composite compose.py made).  For every
frame: stack the 2D layers in their order over frames3d and compare with frames/, two ways:
  pil   : PIL Image.alpha_composite, the integer straight-alpha "over" compose.py itself uses;
  float : straight-alpha over in float, rounded once at the end (what a video editor does in 8-bit sRGB).
Also: pixels where two 2D layers both have alpha > 0 (the split is exact only where they never do),
and each layer's frame span against its elements' text.json / readout.json windows.
Writes <layers>/../verify_2d.json (per frame) and a "verification" block in <layers>/../layers_2d.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

VIDEO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(VIDEO / "render"))
import compose as C  # noqa: E402

REF = Path(sys.argv[1])
LAY = Path(sys.argv[2]) if len(sys.argv) > 2 else VIDEO / "layers" / "png"
TARGET = {"mean_abs_per_channel_max": 0.5, "p99_9_abs_per_channel_max": 4}


def stats(a, b):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    if not d.any():
        return {"exact": True, "max": 0, "mean": [0.0, 0.0, 0.0], "p99_9": [0, 0, 0], "n_diff_px": 0}
    return {"exact": False, "max": int(d.max()), "mean": [float(d[..., c].mean()) for c in range(3)],
            "p99_9": [float(np.percentile(d[..., c], 99.9)) for c in range(3)], "n_diff_px": int(d.any(-1).sum())}


def main():
    members = C.group_members()
    order = list(members)
    efr = C.element_frames()
    expect = {g: set().union(*(C.window(efr[i]) for i in ids)) for g, ids in members.items()}
    have = {g: {int(p.stem) for p in (LAY / g).glob("[0-9][0-9][0-9][0-9].png")} for g in order}
    span_ok = {g: {"files": len(have[g]), "expected": len(expect[g]),
                   "outside_window": sorted(have[g] - expect[g]), "missing_in_window": sorted(expect[g] - have[g])}
               for g in order}
    per, t0 = [], time.time()
    for f in range(C.TOTAL):
        base = Image.open(REF / "frames3d" / f"{f:04d}.png").convert("RGBA")
        ref = np.asarray(Image.open(REF / "frames" / f"{f:04d}.png").convert("RGB"))
        acc = base
        fl = np.asarray(base, dtype=np.float64)[..., :3].copy()
        cover = np.zeros((C.H, C.W), np.uint8)
        used = []
        for g in order:
            p = LAY / g / f"{f:04d}.png"
            if not p.exists():
                continue
            im = Image.open(p)
            assert im.mode == "RGBA" and im.size == (C.W, C.H), (p, im.mode, im.size)
            arr = np.asarray(im)
            a = arr[..., 3]
            cover += (a > 0)
            acc = Image.alpha_composite(acc, im)
            af = a[..., None].astype(np.float64) / 255.0
            fl = fl * (1.0 - af) + arr[..., :3].astype(np.float64) * af
            used.append(g)
        s_pil = stats(np.asarray(acc.convert("RGB")), ref)
        s_flt = stats(np.clip(np.rint(fl), 0, 255).astype(np.uint8), ref)
        per.append({"frame": f, "layers": used, "overlap_px": int((cover > 1).sum()), "pil": s_pil, "float": s_flt})
        if f % 115 == 0:
            print(f"frame {f}: pil max {s_pil['max']}, float max {s_flt['max']}, overlap {per[-1]['overlap_px']} "
                  f"({time.time() - t0:.0f} s)", flush=True)

    def worst(key, metric):
        if metric == "max":
            v = [(r[key]["max"], r["frame"]) for r in per]
        else:
            v = [(max(r[key][metric]), r["frame"]) for r in per]
        v.sort(reverse=True)
        return v[:5]

    summ = {}
    for key in ("pil", "float"):
        ok = all(max(r[key]["mean"]) < TARGET["mean_abs_per_channel_max"] and
                 max(r[key]["p99_9"]) <= TARGET["p99_9_abs_per_channel_max"] for r in per)
        summ[key] = {"frames_exact": sum(r[key]["exact"] for r in per), "frames": len(per),
                     "max_abs_any_frame": max(r[key]["max"] for r in per),
                     "worst_mean_abs": worst(key, "mean"), "worst_p99_9": worst(key, "p99_9"), "worst_max": worst(key, "max"),
                     "within_target_all_frames": ok}
    ver = {
        "reference": str(REF), "layers": str(LAY), "checked_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "target": TARGET,
        "pil_over": summ["pil"], "float_over": summ["float"],
        "frames_with_overlapping_2d_layers": [r["frame"] for r in per if r["overlap_px"]],
        "max_overlap_px": max(r["overlap_px"] for r in per),
        "span_check": {"all_match": all(not v["outside_window"] and not v["missing_in_window"] for v in span_ok.values()),
                       "per_layer": span_ok},
        "per_frame_file": str(LAY.parent / "verify_2d.json"),
    }
    (LAY.parent / "verify_2d.json").write_text(json.dumps({"summary": ver, "frames": per}, indent=0))
    mp = LAY.parent / "layers_2d.json"
    if mp.exists():
        doc = json.loads(mp.read_text())
        doc["verification"] = ver
        mp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in ver.items() if k != "span_check"}, indent=1))
    print("span check all match:", ver["span_check"]["all_match"])
    for g, v in span_ok.items():
        print(f"  {g}: {v['files']} files / {v['expected']} expected; outside {len(v['outside_window'])}, missing {len(v['missing_in_window'])}")
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
