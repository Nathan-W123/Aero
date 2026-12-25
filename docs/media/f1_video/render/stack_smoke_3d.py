#!/usr/bin/env python3
"""Build the smoke cut's 3D frames as the stack of its 3D layers, so the video and its layers agree by
construction (the camera is unchanged, so layers 01-04 and 06 are the existing ones; only 05 differs).

usage: python3 stack_smoke_3d.py <out render dir> [all | a-b | f,f,...] [--layers ../layers/png]
                                 [--order NAME,NAME,...] [--workers 3]

Writes <out>/frames3d/%04d.png (RGB) and, for all 690 frames, <out>/frames3d_stack.json.  Compositing as
layers/stack.py round8 (the measured variant): Normal, straight-alpha "over", 8-bit sRGB, rounded after
every layer: D <- floor(C a/255 + D (1 - a/255) + 0.5). A layer folder with no file for a frame is
transparent on that frame (04_arrow, 06_inset_underside).

--order: default = the in-stack 3D layers of layers/layers.json, bottom to top. So 06_inset_underside is
stacked exactly when edit/copy.json groups.b5.inset is on (apply_wording.py rebuilds layers.json); while
it is off the default is 01_background_road,02_road_shadow,03_car,04_arrow,05_smoke. Without layers.json
the fallback is ORDER below (with 06).

Safety (render/out_guard.py): <out> and <out>/frames3d must not be or go through a symlink, must not lie
inside video_ref (or another frozen folder), and frames3d/ must not hold symlinks. A folder made by
linking frames3d to another render is refused: rm the link first. Frames are written to a temporary
file and renamed into place.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from out_guard import check_out_dir, safe_save

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.dirname(HERE)
ORDER = ["01_background_road", "02_road_shadow", "03_car", "04_arrow", "05_smoke", "06_inset_underside"]
MANIFEST = os.path.join(VIDEO, "layers", "layers.json")
CFG = {}


def default_order():
    """The in-stack 3D layers of layers.json, bottom to top (fallback: ORDER)."""
    if not os.path.exists(MANIFEST):
        return ORDER, "ORDER in stack_smoke_3d.py (no layers/layers.json)"
    man = json.load(open(MANIFEST))
    names = [L["name"] for L in sorted((L for L in man["layers"] if L["in_stack"] and L["kind"] == "3d"),
                                       key=lambda L: L["order"])]
    return names, "the in-stack 3D layers of layers/layers.json"


def over(dst, rgba):
    a = rgba[..., 3:4].astype(np.float32) * (1.0 / 255.0)
    return np.floor(rgba[..., :3].astype(np.float32) * a + dst * (1.0 - a) + 0.5)


def stack(f):
    acc = None
    used = []
    for n in CFG["order"]:
        p = os.path.join(CFG["layers"], n, f"{f:04d}.png")
        if not os.path.exists(p):
            if n in ("01_background_road", "03_car", "05_smoke"):
                raise SystemExit(f"missing {p}")
            continue
        im = Image.open(p)
        if im.mode != "RGBA":
            raise SystemExit(f"{p}: mode {im.mode}, expected RGBA")
        im = np.asarray(im)
        if acc is None:
            acc = np.zeros(im.shape[:2] + (3,), np.float32)
        acc = over(acc, im)
        used.append(n)
    out = np.clip(acc, 0, 255).astype(np.uint8)
    safe_save(Image.fromarray(out, "RGB"), os.path.join(CFG["out"], "frames3d", f"{f:04d}.png"), compress_level=3)
    return f, used


def init(cfg):
    CFG.update(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("frames", nargs="?", default="all")
    ap.add_argument("--layers", default=os.path.join(VIDEO, "layers", "png"))
    ap.add_argument("--order", default=None, help="default: the in-stack 3D layers of layers/layers.json")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.frames == "all":
        frames = list(range(690))
    elif "-" in a.frames and "," not in a.frames:
        x, y = map(int, a.frames.split("-"))
        frames = list(range(x, y + 1))
    else:
        frames = [int(v) for v in a.frames.split(",")]
    if a.order:
        order, order_from = a.order.split(","), "--order"
    else:
        order, order_from = default_order()
    out_dir = check_out_dir(a.out, "render folder", links_inside_ok=True)
    check_out_dir(out_dir / "frames3d", "frames3d folder")
    os.makedirs(out_dir / "frames3d", exist_ok=True)
    check_out_dir(out_dir / "frames3d", "frames3d folder")          # again, now that it exists
    cfg = dict(out=str(out_dir), layers=os.path.abspath(a.layers), order=order)
    print(f"order ({order_from}): {','.join(order)}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(cfg,)) as ex:
        res = list(ex.map(stack, frames, chunksize=8))
    used = {}
    for f, u in res:
        used.setdefault(",".join(u), []).append(f)
    info = dict(frames=len(frames), wall_s=time.time() - t0, layers=cfg["layers"], order=cfg["order"],
                order_from=order_from,
                blend="Normal, straight-alpha over, 8-bit, rounded after every layer (layers/stack.py round8)",
                layers_used={k: [min(v), max(v), len(v)] for k, v in used.items()})
    if len(frames) == 690:
        js = os.path.join(cfg["out"], "frames3d_stack.json")
        with open(js + ".tmp", "w") as fh:
            json.dump(info, fh, indent=1)
        os.replace(js + ".tmp", js)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
