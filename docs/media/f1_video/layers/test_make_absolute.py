#!/usr/bin/env python3
"""Test timeline/make_absolute.py on the download layout and write logs/make_absolute_test.json.

    python3 test_make_absolute.py [--zip aero_f1_layers.zip]

Without --zip: copies timeline/ into a scratch folder next to a mov/ that links to layers/mov (the layout of
the unzipped download). With --zip: extracts the zip's timeline/ and links its mov/ the same way (the clips
are not extracted). Runs make_absolute.py there, then parses the three *_absolute files (XML / JSON) and
checks that every media path is an absolute file:// URL of an existing clip, and that the number of paths
equals the number in the original (relative) files. README_EDITING.md quotes the result only while those
counts match the current timeline (timeline/_timeline_check.json).
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
FILES = (("aero_f1_premiere.xml", "aero_f1_premiere_absolute.xml"), ("aero_f1.fcpxml", "aero_f1_absolute.fcpxml"),
         ("aero_f1.otio", "aero_f1_absolute.otio"))
REL = re.compile(r"\.\./mov/[A-Za-z0-9_]+\.mov")
ABS = re.compile(r"file://(?:localhost)?/[^\"<>\s]+?\.mov")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=None)
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="abs_test_"))
    try:
        top = tmp / "aero_f1_layers"
        (top / "timeline").mkdir(parents=True)
        if a.zip:
            with zipfile.ZipFile(a.zip) as z:
                for n in z.namelist():
                    if n.startswith("aero_f1_layers/timeline/") and not n.endswith("/"):
                        (top / "timeline" / Path(n).name).write_bytes(z.read(n))
        else:
            for p in (HERE / "timeline").iterdir():
                if p.is_file() and not p.name.endswith(("_absolute.xml", "_absolute.fcpxml", "_absolute.otio")):
                    shutil.copy2(p, top / "timeline" / p.name)
        (top / "mov").symlink_to(HERE / "mov", target_is_directory=True)
        r = subprocess.run([sys.executable, "make_absolute.py"], cwd=top / "timeline", capture_output=True, text=True)
        res = {"what": "timeline/make_absolute.py run on a copy of the download layout (timeline/ + mov/ side by side"
                       + (", timeline/ taken from " + Path(a.zip).name if a.zip else "") + "); each output parsed "
                       "(XML / JSON) and every path checked to be an absolute file:// URL of an existing clip",
               "utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "rc": r.returncode,
               "stdout": r.stdout.strip().splitlines(), "relative_paths_in_originals": {}, "files": []}
        ok = r.returncode == 0
        for src, dst in FILES:
            text = (top / "timeline" / src).read_text(encoding="utf-8")
            n_rel = len(REL.findall(text))
            res["relative_paths_in_originals"][src] = n_rel
            out = top / "timeline" / dst
            if not out.exists():
                res["files"].append({"file": dst, "paths": 0, "ok": False})
                ok = False
                continue
            body = out.read_text(encoding="utf-8")
            if dst.endswith(".otio"):
                json.loads(body)
            else:
                import xml.etree.ElementTree as ET
                ET.fromstring(body)
            urls = ABS.findall(body)
            exist = [Path(unquote(urlparse(u.replace("file://localhost/", "file:///")).path)).exists() for u in urls]
            f_ok = len(urls) == n_rel and all(exist) and not REL.search(body)
            ok &= f_ok
            res["files"].append({"file": dst, "paths": len(urls), "ok": f_ok,
                                 "example": urls[0].replace(str(tmp), "<scratch>") if urls else None})
        tlc = HERE / "timeline" / "_timeline_check.json"
        if tlc.exists():
            res["timeline_clips"] = {f["file"]: f["clips"] for f in json.loads(tlc.read_text())["files"]}
        res["ok"] = ok
        (HERE / "logs").mkdir(exist_ok=True)
        (HERE / "logs" / "make_absolute_test.json").write_text(json.dumps(res, indent=1) + "\n")
        for f in res["files"]:
            print(f"{f['file']}: {f['paths']} paths, absolute and existing: {f['ok']}")
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
