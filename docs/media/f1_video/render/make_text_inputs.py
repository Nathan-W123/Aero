#!/usr/bin/env python3
"""Copy, from a capture.mjs render folder, the small part the 2D (text) layers need, so the wording can be
re-rendered without the 3D frames:

    python3 make_text_inputs.py <render dir> [<dest>, default render/text_inputs]

compose.py --layers / --cards read only three things from a render folder (see compose.py):
  meta/%04d.json     the 3D inflow arrow's screen position (the 'Air' label follows it) and the inset
                     rectangle (its outline follows it).  Kept: frame, arrow, inset, cp_mix.
  masks/%04d.png     the car silhouette, only to keep the 'Air' label clear of the car
                     (compose.air_label_offsets reads mask > 127 on the label's frames).  Kept: the
                     label's frames only, as 1-bit PNGs (the same mask > 127).
  scene_info.json    the tracer and pressure colours of the legends.
The result is itself a render folder for compose.py (no frames3d/), about 0.5 MB:

    (cd render && python3 compose.py text_inputs all --layers ../layers/png --only 10_b1_headline)

It stays valid while the 3D picture does not change (camera, arrow, inset, colours, B2 timing).
After a 3D change make a new capture.mjs render and run this again on it.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
TEXT = json.load(open(HERE.parent / "numbers" / "text.json"))


def main():
    src = Path(sys.argv[1]).resolve()
    dest = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE / "text_inputs"
    (dest / "meta").mkdir(parents=True, exist_ok=True)
    (dest / "masks").mkdir(parents=True, exist_ok=True)
    for p in list((dest / "meta").glob("*.json")) + list((dest / "masks").glob("*.png")):
        p.unlink()
    n_meta = 0
    for p in sorted((src / "meta").glob("[0-9][0-9][0-9][0-9].json")):
        m = json.load(open(p))
        keep = {k: m[k] for k in ("frame", "arrow", "inset", "cp_mix") if k in m}
        (dest / "meta" / p.name).write_text(json.dumps(keep, separators=(",", ":")) + "\n")
        n_meta += 1
    fr = next(e["frames"] for e in TEXT["elements"] if e["id"] == "b2.air_label")
    frames = range(fr["fade_in"][0], fr["fade_out"][1] + 1)        # the frames air_label_offsets reads
    n_mask = 0
    for f in frames:
        p = src / "masks" / f"{f:04d}.png"
        if not p.exists():
            continue
        m = np.asarray(Image.open(p).convert("L")) > 127
        Image.fromarray((m * 255).astype(np.uint8)).convert("1").save(dest / "masks" / p.name, optimize=True)
        n_mask += 1
    si = src / "scene_info.json"
    (dest / "scene_info.json").write_bytes(si.read_bytes())
    (dest / "source.json").write_text(json.dumps({"render_dir": str(src), "meta_files": n_meta, "mask_frames": [
        frames[0], frames[-1]], "mask_files": n_mask}, indent=1) + "\n")
    (dest / "README.md").write_text(
        "# Text inputs (from a 3D render)\n\n"
        f"Made by `render/make_text_inputs.py` from `{src.name}`: what `compose.py --layers` and `--cards` read from a\n"
        "render folder, without the 3D frames. Use this folder as `<render>` to re-render the text layers:\n\n"
        "    (cd render && python3 compose.py text_inputs all --layers ../layers/png --only 10_b1_headline)\n\n"
        f"- `meta/` ({n_meta} files): per frame, the inflow arrow's screen position (the Air label follows it) and the\n"
        "  inset rectangle (its outline follows it); fields frame, arrow, inset, cp_mix of capture.mjs's meta.\n"
        f"- `masks/` ({n_mask} files, frames {frames[0]}-{frames[-1]}): the car silhouette (1-bit, = mask > 127) on the\n"
        "  Air label's frames, to keep the label clear of the car.\n"
        "- `scene_info.json`: the tracer and pressure colours of the two legends.\n\n"
        "Valid while the 3D picture is unchanged (camera, arrow, inset, colours, B2 timing). After a 3D change, make a\n"
        "new render with capture.mjs and run make_text_inputs.py on it.\n")
    print(f"text inputs: {n_meta} meta, {n_mask} masks (frames {frames[0]}-{frames[-1]}), scene_info.json -> {dest}")


if __name__ == "__main__":
    main()
