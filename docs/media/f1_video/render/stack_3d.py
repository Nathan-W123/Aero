#!/usr/bin/env python3
"""Stack the 3D layers (straight-alpha "over", 8-bit sRGB, Normal blend) and compare with the
reference 3D frame (frames3d of the frozen render).

usage: python3 stack_3d.py [--layers <layers/png>] [--ref <final_v3>] [--frames all|a-b|f,f]
                           [--order 01_background_road,02_road_shadow,...] [--float] [--json out.json]
                           [--save-diff <dir>] [--workers N]

Compositing (one layer at a time, as an 8-bit editor does):  D <- round(C a/255 + D (1 - a/255)).
With --float the running result stays in float and is rounded once at the end.
A layer folder with no file for a frame is transparent on that frame.

Per frame: mean / p99.9 / max |diff| over all pixels and the three channels (in 8-bit levels), and the
same over a 1-px band around the car silhouette (reference masks/, the halo check) and around the
fluid layer's own edges (pixels where the fluid alpha changes from 0 to > 0).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.dirname(HERE)
DEF_ORDER = ["01_background_road", "02_road_shadow", "03_car", "04_arrow", "05_fluid", "06_inset_underside"]


def load_rgba(p):
    return np.asarray(Image.open(p).convert("RGBA"))


def stack(layers_dir, order, f, use_float=False):
    acc = None
    alphas = {}
    for name in order:
        p = os.path.join(layers_dir, name, f"{f:04d}.png")
        if not os.path.exists(p):
            continue
        L = load_rgba(p).astype(np.float64)
        a = L[..., 3:4] / 255.0
        alphas[name] = L[..., 3]
        if acc is None:
            acc = L[..., :3] * a + 0.0 * (1 - a)      # bottom layer (opaque) over black
        else:
            acc = L[..., :3] * a + acc * (1 - a)
        if not use_float:
            acc = np.floor(acc + 0.5)
    return np.floor(acc + 0.5).astype(np.int32), alphas


def band(mask):
    """1-px band on both sides of a boolean mask's edge (4-neighbourhood)."""
    m = mask
    e = np.zeros_like(m)
    e[:-1] |= m[:-1] != m[1:]
    e[1:] |= m[:-1] != m[1:]
    e[:, :-1] |= m[:, :-1] != m[:, 1:]
    e[:, 1:] |= m[:, :-1] != m[:, 1:]
    return e


def stats(d):
    if d.size == 0:
        return {"n": 0}
    return {"n": int(d.shape[0]) if d.ndim > 1 else int(d.size), "mean": float(d.mean()),
            "p999": float(np.percentile(d, 99.9)), "max": int(d.max())}


def one(args):
    f, layers_dir, ref, order, use_float, save_diff = args
    out, alphas = stack(layers_dir, order, f, use_float)
    R = load_rgba(os.path.join(ref, "frames3d", f"{f:04d}.png"))[..., :3].astype(np.int32)
    d = np.abs(out - R)                                # H x W x 3
    flat = d.reshape(-1)
    res = {"frame": f, "mean": float(flat.mean()), "p999": float(np.percentile(flat, 99.9)), "max": int(flat.max()),
           "px_gt4": int((d.max(-1) > 4).sum()), "px_gt1": int((d.max(-1) > 1).sum()),
           "per_channel_mean": [float(d[..., c].mean()) for c in range(3)],
           "per_channel_p999": [float(np.percentile(d[..., c], 99.9)) for c in range(3)]}
    # signed error on the 1-px band around the car silhouette (halo check)
    mp = os.path.join(ref, "masks", f"{f:04d}.png")
    if os.path.exists(mp):
        m = np.asarray(Image.open(mp).convert("L")) > 127
        b = band(m)
        s = (out - R)[b]
        res["car_edge"] = {"px": int(b.sum()), "mean_abs": float(np.abs(s).mean()) if s.size else 0.0,
                           "mean_signed": float(s.mean()) if s.size else 0.0,
                           "p999": float(np.percentile(np.abs(s), 99.9)) if s.size else 0.0,
                           "max": int(np.abs(s).max()) if s.size else 0}
        # the same band split by whether a tracer is there: the car matte alone vs car edge + tracer
        fl0 = alphas.get("05_fluid")
        if fl0 is not None:
            for key, sel in (("car_edge_no_fluid", b & (fl0 == 0)), ("car_edge_with_fluid", b & (fl0 > 0))):
                s2 = (out - R)[sel]
                res[key] = {"px": int(sel.sum()), "mean_signed": float(s2.mean()) if s2.size else 0.0,
                            "mean_abs": float(np.abs(s2).mean()) if s2.size else 0.0,
                            "max": int(np.abs(s2).max()) if s2.size else 0}
    # errors > 4 levels away from the car's anti-aliased outline (0 < car alpha < 255, grown by 1 px):
    # the MSAA outline error cannot be removed with separate layers; anything else is a real defect
    ca = alphas.get("03_car")
    if ca is not None:
        e = (ca > 0) & (ca < 255)
        g = e.copy()
        g[1:] |= e[:-1]
        g[:-1] |= e[1:]
        g[:, 1:] |= e[:, :-1]
        g[:, :-1] |= e[:, 1:]
        g[1:, 1:] |= e[:-1, :-1]
        g[:-1, :-1] |= e[1:, 1:]
        g[1:, :-1] |= e[:-1, 1:]
        g[:-1, 1:] |= e[1:, :-1]
        off = (d.max(-1) > 4) & ~g
        res["off_car_edge"] = {"px_gt4": int(off.sum()), "max": int(d.max(-1)[~g].max()) if (~g).any() else 0}
    fl = alphas.get("05_fluid")
    if fl is not None:
        b = band(fl > 0)
        s = (out - R)[b]
        res["fluid_edge"] = {"px": int(b.sum()), "mean_abs": float(np.abs(s).mean()) if s.size else 0.0,
                             "mean_signed": float(s.mean()) if s.size else 0.0,
                             "p999": float(np.percentile(np.abs(s), 99.9)) if s.size else 0.0,
                             "max": int(np.abs(s).max()) if s.size else 0}
    if save_diff and d.max() > 0:
        os.makedirs(save_diff, exist_ok=True)
        Image.fromarray(np.clip(d.max(-1) * 16, 0, 255).astype(np.uint8)).save(os.path.join(save_diff, f"{f:04d}.png"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default=os.path.join(VIDEO, "layers", "png"))
    ap.add_argument("--ref", default="/tmp/claude-0/s/085857966881/scratchpad/video_ref/render/final_v3")
    ap.add_argument("--frames", default="all")
    ap.add_argument("--order", default=",".join(DEF_ORDER))
    ap.add_argument("--float", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--save-diff", default=None)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.frames == "all":
        frames = list(range(690))
    elif "-" in a.frames and "," not in a.frames:
        x, y = map(int, a.frames.split("-"))
        frames = list(range(x, y + 1))
    else:
        frames = [int(x) for x in a.frames.split(",")]
    order = a.order.split(",")
    jobs = [(f, a.layers, a.ref, order, a.float, a.save_diff) for f in frames]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, jobs, chunksize=4))
    worst = sorted(res, key=lambda r: (-r["p999"], -r["mean"]))[:10]
    worst_mean = sorted(res, key=lambda r: -r["mean"])[:10]
    summ = {
        "order": order, "float": a.float, "frames": len(res),
        "mean_of_means": float(np.mean([r["mean"] for r in res])),
        "max_mean": max(r["mean"] for r in res), "max_p999": max(r["p999"] for r in res), "max_abs": max(r["max"] for r in res),
        "frames_failing": [r["frame"] for r in res if not (r["mean"] < 0.5 and r["p999"] <= 4)],
        "frames_identical": sum(1 for r in res if r["max"] == 0),
        "car_edge_max_mean_abs": max((r.get("car_edge", {}).get("mean_abs", 0) for r in res), default=0),
        "car_edge_signed_mean_range": [min((r.get("car_edge", {}).get("mean_signed", 0) for r in res), default=0),
                                       max((r.get("car_edge", {}).get("mean_signed", 0) for r in res), default=0)],
        "car_edge_max_p999": max((r.get("car_edge", {}).get("p999", 0) for r in res), default=0),
        "per_channel_max_mean": [max(r["per_channel_mean"][c] for r in res) for c in range(3)],
        "per_channel_max_p999": [max(r["per_channel_p999"][c] for r in res) for c in range(3)],
        "max_px_gt4": max(r["px_gt4"] for r in res),
        "car_edge_no_fluid_max": max((r.get("car_edge_no_fluid", {}).get("max", 0) for r in res), default=0),
        "car_edge_no_fluid_signed_mean_range": [min((r.get("car_edge_no_fluid", {}).get("mean_signed", 0) for r in res), default=0),
                                                max((r.get("car_edge_no_fluid", {}).get("mean_signed", 0) for r in res), default=0)],
        "car_edge_with_fluid_max": max((r.get("car_edge_with_fluid", {}).get("max", 0) for r in res), default=0),
        "car_edge_with_fluid_signed_mean_range": [min((r.get("car_edge_with_fluid", {}).get("mean_signed", 0) for r in res), default=0),
                                                  max((r.get("car_edge_with_fluid", {}).get("mean_signed", 0) for r in res), default=0)],
        "fluid_edge_max_mean_abs": max((r.get("fluid_edge", {}).get("mean_abs", 0) for r in res), default=0),
        "fluid_edge_signed_mean_range": [min((r.get("fluid_edge", {}).get("mean_signed", 0) for r in res), default=0),
                                         max((r.get("fluid_edge", {}).get("mean_signed", 0) for r in res), default=0)],
        "fluid_edge_max_p999": max((r.get("fluid_edge", {}).get("p999", 0) for r in res), default=0),
        "off_car_edge_px_gt4_total": sum(r.get("off_car_edge", {}).get("px_gt4", 0) for r in res),
        "off_car_edge_frames_with_px_gt4": sum(1 for r in res if r.get("off_car_edge", {}).get("px_gt4", 0)),
        "off_car_edge_max_px_gt4": max((r.get("off_car_edge", {}).get("px_gt4", 0) for r in res), default=0),
        "off_car_edge_max_abs": max((r.get("off_car_edge", {}).get("max", 0) for r in res), default=0),
        "off_car_edge_note": "pixels more than 4 levels off that are not on or next to the car layer's anti-aliased "
                             "outline (0 < car alpha < 255, grown by 1 px)",
        "worst10_by_p999": [{k: r[k] for k in ("frame", "mean", "p999", "max", "px_gt4")} for r in worst],
        "worst10_by_mean": [{k: r[k] for k in ("frame", "mean", "p999", "max", "px_gt4")} for r in worst_mean],
    }
    print(json.dumps(summ, indent=1))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"summary": summ, "per_frame": res}, fh, indent=1)


if __name__ == "__main__":
    sys.exit(main())
