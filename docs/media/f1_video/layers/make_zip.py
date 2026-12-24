#!/usr/bin/env python3
"""Build the download for editors: layers/aero_f1_layers.zip (everything under one folder aero_f1_layers/).

    python3 make_zip.py [--out PATH]

Contents (paths inside the zip; sources relative to the pipeline folder):
    aero_f1_layers/mov/*.mov, mov/_mov_report.json      layers/mov/  (in-stack layers and the 2 alternates)
    aero_f1_layers/timeline/                            layers/timeline/ (Premiere XML, FCPXML, OTIO, the check,
                                                        make_absolute.py)
    aero_f1_layers/text_cards/*.png                     layers/text_cards/
    aero_f1_layers/layers.json, README_EDITING.md       layers/
    aero_f1_layers/edit/copy.json, HOW_TO_EDIT_TEXT.md, copy_status.md    edit/
    aero_f1_layers/aero_f1_4x5.mp4, aero_f1_4x5_no_text.mp4               layers/
The PNG sequences (layers/png/) are not in the zip (layers.json lists them for the pipeline folder).
Video and image files are stored (already compressed); text files are deflated. A file listed here that
does not exist stops the build. The zip is written to a temporary name and renamed when complete.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOP = "aero_f1_layers"
STORE = {".mov", ".mp4", ".png"}


def members():
    man = json.loads((HERE / "layers.json").read_text())
    out = []
    for L in man["layers"]:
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
    a = ap.parse_args()
    files = members()
    missing = [str(s) for s, _ in files if not s.is_file()]
    if missing:
        raise SystemExit("missing, zip not built:\n  " + "\n  ".join(missing))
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
