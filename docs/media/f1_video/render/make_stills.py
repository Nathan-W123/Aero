"""Export the approval stills, the review frames and a contact sheet from a composed render.

    python3 make_stills.py <out dir> [--voxel]

Needs <out>/frames/%04d.png (compose.py).  Writes
  ../stills/tNN*.png      the approval stills (frame numbers below, chosen per beat)
  ../stills/voxel_overlay.png   with --voxel: voxshot.mjs -> compose_voxel.py (same camera as before)
  ../review/%04d.png      every 30th frame plus the last one, and ../review/contact_sheet.png
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
VIDEO = HERE.parent
TEXT = json.load(open(VIDEO / "numbers" / "text.json"))

STILLS = {                     # name -> frame (seconds = frame / 30)
    "t00": 0,                  # B1 hero / poster frame
    "t05": 150,                # B2 setup: arrow, caption, real-car line, tracer legend
    "t10": 300,                # B4 readout while counting (replaying the force history)
    "t12_readout_final": 360,  # B4 final readout: Cd 1.95 . Cl +0.39 (lift), mean of steps 6,000-12,000
    "t15": 450,                # B5 Cp reveal + underside inset + claims
    "t16_bars": 500,           # B5 lift-by-part bars
    "t20": 600,                # B6 sphere check
    "t21_end_card": 640,       # B7 end card (settled)
}
VOX_OPTS = {"az": 146, "el": 24, "dist": 5.4, "target": [0.8, 0.34, -0.25], "label": [0.10, 0.33, -0.875]}


def main():
    out = Path(sys.argv[1])
    st = VIDEO / "stills"
    rv = VIDEO / "review"
    old = st / "_superseded_before_review_fixes"
    st.mkdir(exist_ok=True)
    rv.mkdir(exist_ok=True)
    # the stills the reviewers saw were moved once into _superseded_before_review_fixes/; later runs
    # only overwrite the files they write (the voxel still only with --voxel)
    if not old.exists():
        old.mkdir()
        for p in list(st.glob("*.png")):
            shutil.move(str(p), old / p.name)
    for name, f in STILLS.items():
        shutil.copy2(out / "frames" / f"{f:04d}.png", st / f"{name}.png")
    for p in rv.glob("[0-9][0-9][0-9][0-9].png"):
        p.unlink()
    frames = list(range(0, 690, 30)) + [689]
    for f in frames:
        shutil.copy2(out / "frames" / f"{f:04d}.png", rv / f"{f:04d}.png")
    # contact sheet: 6 columns, 270 x 337 thumbnails with the frame number
    cols, tw, th = 6, 270, 337
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (0, 0, 0))
    d = ImageDraw.Draw(sheet)
    for i, f in enumerate(frames):
        im = Image.open(out / "frames" / f"{f:04d}.png").resize((tw, th))
        x, y = (i % cols) * tw, (i // cols) * th
        sheet.paste(im, (x, y))
        d.text((x + 6, y + th - 18), f"{f}", fill=(255, 255, 0))
    sheet.save(rv / "contact_sheet.png")
    if "--voxel" in sys.argv:
        raw = HERE / "vox" / "voxel_raw.png"
        raw.parent.mkdir(exist_ok=True)
        subprocess.run(["node", str(HERE / "voxshot.mjs"), str(raw), json.dumps(VOX_OPTS)], check=True, cwd=HERE)
        subprocess.run([sys.executable, str(HERE / "compose_voxel.py"), str(raw), str(raw.with_suffix(".json")),
                        str(st / "voxel_overlay.png")], check=True, cwd=HERE)
    print(f"stills: {', '.join(f'{k}={v}' for k, v in STILLS.items())}; review frames {len(frames)}")


if __name__ == "__main__":
    main()
