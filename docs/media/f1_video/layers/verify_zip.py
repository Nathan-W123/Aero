#!/usr/bin/env python3
"""Check the editors' zip against layers.json and the files it was built from.

    python3 verify_zip.py [--zip aero_f1_layers.zip] [--json logs/verify_zip.json]

Passes when:
  * the zip's file list is exactly make_zip.py's list (no file missing, no extra file), under aero_f1_layers/;
  * every member has the size and CRC-32 of its source file now (so layers.json, README_EDITING.md and every
    clip in the zip are the ones on disk), and the zip's own CRC test passes;
  * the clips in it are exactly those of layers.json's layers that are not switched off (no clip of a
    switched-off layer, none of a layer that is not in layers.json such as 05_fluid in the smoke cut), and
    every one is current (layers/clip_status.py).
Exit 0 on PASS, 1 on FAIL.
"""
import argparse
import json
import sys
import zipfile
import zlib
from pathlib import Path

from clip_status import status as clip_status
from make_zip import TOP, members

HERE = Path(__file__).resolve().parent


def crc32(p):
    c = 0
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            c = zlib.crc32(chunk, c)
    return c & 0xFFFFFFFF


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=str(HERE / "aero_f1_layers.zip"))
    ap.add_argument("--json", default=str(HERE / "logs" / "verify_zip.json"))
    a = ap.parse_args()
    problems = []
    exp = {f"{TOP}/{arc}": src for src, arc in members()}
    if not Path(a.zip).is_file():
        print(f"{a.zip}: no such zip (python3 make_zip.py builds it); FAIL")
        return 1
    with zipfile.ZipFile(a.zip) as z:
        infos = {i.filename: i for i in z.infolist() if not i.is_dir()}
        bad = z.testzip()
    if bad:
        problems.append(f"zip CRC test failed on {bad}")
    for n in sorted(set(exp) - set(infos)):
        problems.append(f"missing from the zip: {n}")
    for n in sorted(set(infos) - set(exp)):
        problems.append(f"in the zip but not in make_zip.py's list: {n}")
    for n in sorted(set(exp) & set(infos)):
        src, i = exp[n], infos[n]
        if not src.is_file():
            problems.append(f"{n}: source {src} is gone")
            continue
        if i.file_size != src.stat().st_size:
            problems.append(f"{n}: {i.file_size} bytes in the zip, {src.stat().st_size} on disk")
        elif i.CRC != crc32(src):
            problems.append(f"{n}: CRC differs from {src}")
    man = json.loads((HERE / "layers.json").read_text())
    want = {f"{L['name']}.mov" for L in man["layers"] if not L.get("switched_off")}
    got = {Path(n).name for n in infos if n.startswith(f"{TOP}/mov/") and n.endswith(".mov")}
    if want != got:
        problems.append(f"clips in the zip {sorted(got - want)} not wanted; wanted but absent {sorted(want - got)}")
    off = {f"{L['name']}.mov" for L in man["layers"] if L.get("switched_off")}
    if got & off:
        problems.append(f"switched-off clips in the zip: {sorted(got & off)}")
    st = clip_status(HERE / "layers.json")
    stale = [r["name"] for r in st["clips"] if r["state"] != "ok"]
    if stale:
        problems.append("clips out of date with their PNG layers: " + ", ".join(stale))
    zsize = Path(a.zip).stat().st_size
    res = {"zip": str(Path(a.zip).resolve()), "bytes": zsize, "members": len(infos), "clips": sorted(got),
           "cut": man.get("cut"), "stack_order_bottom_to_top": man.get("stack_order_bottom_to_top"),
           "problems": problems, "ok": not problems}
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    print(f"{a.zip}: {len(infos)} files, {zsize / 1e9:.3f} GB, {len(got)} clips; "
          + ("PASS" if not problems else "FAIL:\n  " + "\n  ".join(problems[:30])))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
