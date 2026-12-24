#!/usr/bin/env python3
"""Write copies of the timeline files whose media paths are absolute file:// URLs.

    python3 make_absolute.py            (run it where it is, in the unzipped timeline/ folder)

The timeline files point at the clips by the relative path ../mov/<name>.mov, which works as long as
mov/ and timeline/ stay side by side. Some editors want absolute paths in FCP7 XML (Premiere) and
FCPXML (Final Cut Pro) and show the clips offline otherwise. This script resolves ../mov/ from the
folder it sits in and writes, next to the originals:

    aero_f1_premiere_absolute.xml   <pathurl>file://localhost/.../mov/<name>.mov</pathurl>
    aero_f1_absolute.fcpxml         src="file:///.../mov/<name>.mov"
    aero_f1_absolute.otio           "target_url": "file:///.../mov/<name>.mov"

Import the *_absolute file instead of the original. Run it again after moving the folder.
Python 3 standard library only (no install needed); macOS, Windows and Linux.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = re.compile(r"\.\./mov/([A-Za-z0-9_]+\.mov)")


def url_for(name, localhost):
    p = (HERE.parent / "mov" / name).resolve()
    if not p.exists():
        raise SystemExit(f"missing clip: {p} (keep mov/ next to timeline/)")
    uri = p.as_uri()                                   # file:///Users/... or file:///C:/...
    return uri.replace("file:///", "file://localhost/", 1) if localhost else uri


def convert(src, dst, localhost):
    text = (HERE / src).read_text(encoding="utf-8")
    n = len(REL.findall(text))
    out = REL.sub(lambda m: url_for(m.group(1), localhost), text)
    (HERE / dst).write_text(out, encoding="utf-8")
    print(f"{dst}: {n} media paths made absolute")
    return n


def main():
    total = 0
    for src, dst, localhost in (("aero_f1_premiere.xml", "aero_f1_premiere_absolute.xml", True),
                                ("aero_f1.fcpxml", "aero_f1_absolute.fcpxml", False),
                                ("aero_f1.otio", "aero_f1_absolute.otio", False)):
        if (HERE / src).exists():
            total += convert(src, dst, localhost)
    if not total:
        print("no timeline files with ../mov/ paths found next to this script", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
