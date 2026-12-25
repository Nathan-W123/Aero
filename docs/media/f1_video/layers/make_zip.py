#!/usr/bin/env python3
"""Build the download for editors: layers/aero_f1_layers.zip (everything under one folder aero_f1_layers/).

    python3 make_zip.py [--out PATH] [--allow-stale]

Contents (paths inside the zip; sources relative to the pipeline folder):
    aero_f1_layers/mov/*.mov, mov/_mov_report.json      layers/mov/  (in-stack layers and the 2 alternates; not the
                                                        layers switched off in edit/copy.json "groups")
    aero_f1_layers/timeline/                            layers/timeline/ (Premiere XML, FCPXML, OTIO, the check,
                                                        make_absolute.py)
    aero_f1_layers/text_cards/*.png                     layers/text_cards/
    aero_f1_layers/layers.json, README_EDITING.md       layers/
    aero_f1_layers/edit/copy.json, HOW_TO_EDIT_TEXT.md, copy_status.md    edit/
    aero_f1_layers/aero_f1_4x5.mp4, aero_f1_4x5_no_text.mp4               layers/
The PNG sequences (layers/png/) are not in the zip (layers.json lists them for the pipeline folder).
Video and image files are stored (already compressed); text files are deflated. A file listed here that
does not exist stops the build. The zip is written to a temporary name and renamed when complete.
A clip that layers/clip_status.py reports MISSING or STALE (older than its PNG layer) also stops the build
(--allow-stale: build anyway, for a test). An MP4 older than a layer PNG of the stack only gets a warning:
the MP4s come from the flattened render (render/encode.sh), which apply_wording.py does not rebuild; use
build_deliverables.sh for a complete download. Check the zip with verify_zip.py; split it for upload
with split_zip.py.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

from clip_status import status as clip_status

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOP = "aero_f1_layers"
STORE = {".mov", ".mp4", ".png"}


def members():
    man = json.loads((HERE / "layers.json").read_text())
    out = []
    for L in man["layers"]:
        if L.get("switched_off"):
            continue
        out.append((HERE / L["files"]["mov"]["path"], f"mov/{Path(L['files']['mov']['path']).name}"))
    out.append((HERE / "mov" / "_mov_report.json", "mov/_mov_report.json"))
    for n in ("aero_f1_premiere.xml", "aero_f1.fcpxml", "aero_f1.otio", "_timeline_check.json", "make_absolute.py"):
        out.append((HERE / "timeline" / n, f"timeline/{n}"))
    for p in sorted((HERE / "text_cards").glob("*.png")):
        out.append((p, f"text_cards/{p.name}"))
    out += [(HERE / "layers.json", "layers.json"), (HERE / "README_EDITING.md", "README_EDITING.md")]
    for n in ("copy.json", "HOW_TO_EDIT_TEXT.md", "copy_status.md"):
        out.append((ROOT / "edit" / n, f"edit/{n}"))
    out += [(HERE / "aero_f1_4x5.mp4", "aero_f1_4x5.mp4"), (HERE / "aero_f1_4x5_no_text.mp4", "aero_f1_4x5_no_text.mp4")]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "aero_f1_layers.zip"))
    ap.add_argument("--allow-stale", action="store_true", help="zip clips that are out of date (tests only)")
    a = ap.parse_args()
    files = members()
    missing = [str(s) for s, _ in files if not s.is_file()]
    if missing:
        raise SystemExit("missing, zip not built:\n  " + "\n  ".join(missing))
    st = clip_status(HERE / "layers.json")
    bad = [r for r in st["clips"] if r["state"] != "ok"]
    if bad and not a.allow_stale:
        raise SystemExit("clips out of date, zip not built (python3 make_movs.py --only " + ",".join(r["name"] for r in bad)
                         + "):\n  " + "\n  ".join(f"{r['name']}: {r['state']} ({'; '.join(r['why'])})" for r in bad))
    man = json.loads((HERE / "layers.json").read_text())
    newest = max((p.stat().st_mtime for L in man["layers"] if L["in_stack"]
                  for p in (HERE / L["files"]["png_dir"]).glob("*.png")), default=0)
    for mp4 in ("aero_f1_4x5.mp4", "aero_f1_4x5_no_text.mp4"):
        if (HERE / mp4).stat().st_mtime < newest:
            print(f"WARNING: {mp4} is older than a layer PNG of the stack; it may not show the current layers "
                  "(rebuild it from the flattened render: build_deliverables.sh)")
    out = Path(a.out)
    tmp = out.with_name(out.name + ".part")
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for src, arc in files:
            ct = zipfile.ZIP_STORED if src.suffix.lower() in STORE else zipfile.ZIP_DEFLATED
            z.write(src, f"{TOP}/{arc}", compress_type=ct)
    tmp.replace(out)
    with zipfile.ZipFile(out) as z:
        bad = z.testzip()
        n = len(z.infolist())
    if bad:
        raise SystemExit(f"CRC check failed on {bad}")
    print(f"{out}: {n} files, {out.stat().st_size / 1e9:.3f} GB, CRC check ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
