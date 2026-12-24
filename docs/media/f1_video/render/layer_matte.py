#!/usr/bin/env python3
"""Turn raw canvas read-backs from car.html's layer mode into straight-alpha RGBA PNG layers.

Worker for capture_layers.mjs: reads one JSON job per line on stdin, answers one JSON line per job
on stdout.  Raw inputs are W*H*4 bytes of premultiplied RGBA8 exactly as gl.readPixels returns them
(bottom row first); they are deleted after use unless the job says keep.

Jobs
  {"op": "premul16", "raw": p, "out": png}
      the fluid layer, read from car.html's half-float target (?fluidfloat=1) as W*H*4 little-endian
      uint16 = round(65535 v) of premultiplied colour Cp and coverage A (bottom row first): alpha =
      round(255 A), colour = round(255 Cp / A), colour zeroed where the 8-bit alpha is 0.
  {"op": "premul", "raw": p, "out": png}
      transparent-canvas layer (car, arrow, fluid, inset, alternates): the canvas holds premultiplied
      colour Cp and coverage A (the GPU blended into 0,0,0,0 with the same blend functions as the
      full frame), so the straight-alpha layer is  alpha = A,  colour = round(255 Cp / A).
  {"op": "opaque", "raw": p, "out": png}
      opaque layer (background + belt): colour as read, alpha 255.
  {"op": "shadow", "raw_n": p_no_shadow, "raw_f": p_with_shadow, "out": png}
      the contact shadow as a black layer: for each pixel the integer alpha a in 0..255 that makes
      "black over N" = round(N (1 - a/255)) closest to F on all three channels (least squares start,
      then the best of a-2..a+2 by max then summed squared error).  N is the belt without the
      shadow (layer background_road), F the belt with it, as in the full frame.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

W, H = 1080, 1350
COMPRESS = int(os.environ.get("LAYER_PNG_LEVEL", "6"))


def load_raw(p):
    a = np.fromfile(p, dtype=np.uint8)
    if a.size != W * H * 4:
        raise ValueError(f"{p}: {a.size} bytes, expected {W * H * 4}")
    return a.reshape(H, W, 4)[::-1]          # readPixels is bottom row first


def save(rgba, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp.png"
    Image.fromarray(np.ascontiguousarray(rgba), "RGBA").save(tmp, compress_level=COMPRESS)
    os.replace(tmp, out)


def load_raw16(p):
    a = np.fromfile(p, dtype="<u2")
    if a.size != W * H * 4:
        raise ValueError(f"{p}: {a.size} values, expected {W * H * 4}")
    return a.reshape(H, W, 4)[::-1]          # readPixels is bottom row first


def premul16_to_straight(px):
    v = px.astype(np.float64) / 65535.0
    cp, A = v[..., :3], v[..., 3]
    a8 = np.clip(np.floor(A * 255.0 + 0.5), 0, 255)
    over = int(np.count_nonzero(cp > A[..., None] + 1.0 / 65535))   # invalid premultiplied values (should be 0)
    c = np.zeros_like(cp)
    nz = a8 > 0
    c[nz] = np.clip(np.floor(255.0 * cp[nz] / A[nz][:, None] + 0.5), 0, 255)
    out = np.dstack([c, a8]).astype(np.uint8)
    return out, {"premul_violations": over, "nonzero_alpha_px": int(nz.sum()),
                 "opaque_px": int((a8 == 255).sum()), "dropped_px_alpha_below_half_level": int(((A > 0) & ~nz).sum())}


def premul_to_straight(px):
    cp = px[..., :3].astype(np.int32)
    a = px[..., 3].astype(np.int32)
    over = int(np.count_nonzero(cp > a[..., None]))           # invalid premultiplied values (should be 0)
    c = np.zeros_like(cp)
    nz = a > 0
    c[nz] = (cp[nz] * 255 + a[nz][:, None] // 2) // a[nz][:, None]   # round(255 Cp / A)
    c = np.clip(c, 0, 255)
    out = np.dstack([c, a]).astype(np.uint8)
    return out, {"premul_violations": over, "nonzero_alpha_px": int(nz.sum()),
                 "opaque_px": int((a == 255).sum())}


def shadow_alpha(n_px, f_px):
    # only pixels where the shadow changes anything (elsewhere alpha 0 is exact)
    diff = (n_px[..., :3] != f_px[..., :3]).any(-1)
    out = np.zeros((H, W, 4), np.uint8)
    n = n_px[..., :3][diff].astype(np.float64)
    f = f_px[..., :3][diff].astype(np.float64)
    if n.shape[0] == 0:
        return out, {"fit_max_err": 0, "fit_px_err_gt1": 0, "shadow_px": 0, "max_alpha": 0, "n_gt_f_violations": 0}
    nn = (n * n).sum(-1)
    ratio = np.where(nn > 0, (n * f).sum(-1) / np.maximum(nn, 1e-9), 1.0)
    a0 = np.clip(np.rint(255.0 * (1.0 - ratio)), 0, 255).astype(np.int32)
    best_a = a0.copy()
    best_key = None
    for d in (-2, -1, 0, 1, 2):
        a = np.clip(a0 + d, 0, 255)
        pred = np.floor(n * (255 - a)[..., None] / 255.0 + 0.5)
        err = np.abs(pred - f)
        key = err.max(-1) * 1e6 + (err * err).sum(-1)
        if best_key is None:
            best_key = key
            best_a = a
        else:
            better = key < best_key
            best_key = np.where(better, key, best_key)
            best_a = np.where(better, a, best_a)
    pred = np.floor(n * (255 - best_a)[..., None] / 255.0 + 0.5)
    err = np.abs(pred - f)
    a_full = np.zeros((H, W), np.uint8)
    a_full[diff] = best_a.astype(np.uint8)
    out[..., 3] = a_full
    return out, {"fit_max_err": int(err.max()), "fit_px_err_gt1": int((err.max(-1) > 1).sum()),
                 "shadow_px": int((best_a > 0).sum()), "max_alpha": int(best_a.max()),
                 "n_gt_f_violations": int((f > n + 0.5).any(-1).sum())}


def run(job):
    op = job["op"]
    info = {}
    if op == "premul16":
        out, info = premul16_to_straight(load_raw16(job["raw"]))
        save(out, job["out"])
        used = [job["raw"]]
    elif op == "premul":
        px = load_raw(job["raw"])
        out, info = premul_to_straight(px)
        save(out, job["out"])
        used = [job["raw"]]
    elif op == "opaque":
        px = load_raw(job["raw"]).copy()
        info = {"min_alpha": int(px[..., 3].min())}
        px[..., 3] = 255
        save(px, job["out"])
        used = [job["raw"]]
    elif op == "shadow":
        n_px = load_raw(job["raw_n"])
        f_px = load_raw(job["raw_f"])
        out, info = shadow_alpha(n_px, f_px)
        save(out, job["out"])
        used = [job["raw_n"], job["raw_f"]]
    else:
        raise ValueError(op)
    if not job.get("keep"):
        for p in used:
            try:
                os.remove(p)
            except OSError:
                pass
    return info


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        job = json.loads(line)
        try:
            info = run(job)
            print(json.dumps({"ok": True, "out": job.get("out"), **info}), flush=True)
        except Exception as e:  # report and carry on
            print(json.dumps({"ok": False, "out": job.get("out"), "error": repr(e)}), flush=True)


if __name__ == "__main__":
    main()
