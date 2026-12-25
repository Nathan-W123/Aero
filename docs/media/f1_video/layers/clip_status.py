#!/usr/bin/env python3
"""Which editor clips (mov/<name>.mov) are missing or out of date with their PNG layers.

    python3 clip_status.py            # a table: every clip that belongs in the download, ok / MISSING / STALE + why
    python3 clip_status.py --list     # only the names to rebuild, comma-separated (empty line if none)
    python3 clip_status.py --check    # exit 1 if any clip is missing or stale
    python3 clip_status.py --json OUT # the table as JSON

A clip belongs in the download if its layer is in layers.json and not switched off (the in-stack layers and
the 2 alternates). It is MISSING if mov/<name>.mov does not exist, and STALE if:
  * mov/_mov_report.json (written by make_movs.py) has no entry for it;
  * the report's span or PNG count differs from layers.json (a retimed card, a re-rendered layer);
  * its PNGs changed after the clip was made: make_movs.py records a fingerprint of the PNG files
    (sha256 of every file, in frame order); when it is there it decides. Clips made before the fingerprint
    existed fall back to the file times: any PNG of the layer (or its folder) newer than the clip.
Clips of switched-off layers and of layers not in layers.json (05_fluid in the smoke cut) are listed under
"not in the download" and never need a rebuild.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def png_files(root, L):
    d = root / L["files"]["png_dir"]
    return sorted(d.glob("[0-9][0-9][0-9][0-9].png")) if d.is_dir() else []


def fingerprint(files):
    """sha256 over (file name, sha256 of its bytes) for the files in order: what make_movs.py records."""
    h = hashlib.sha256()
    for p in files:
        fh = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        h.update(p.name.encode() + b"\0" + fh.digest())
    return h.hexdigest()


def layers_signature(layers):
    """sha256 of what the timelines are built from: each in-stack layer's name, order and visible runs.
    make_timeline.py stores it in timeline/_timeline_check.json; build_layers_json.py compares."""
    rows = [[L["name"], L["order"], L["span"]["visible_runs"]] for L in
            sorted((L for L in layers if L["in_stack"]), key=lambda L: L["order"])]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def status(manifest=HERE / "layers.json", strict=False):
    man = json.loads(Path(manifest).read_text())
    root = Path(manifest).resolve().parent
    rep_p = root / "mov" / "_mov_report.json"
    rep = {}
    if rep_p.exists():
        r = json.loads(rep_p.read_text())
        rep = {m["name"]: m for m in r.get("movs", []) + r.get("not_in_manifest", [])}
    rows, other = [], []
    names = set()
    for L in man["layers"]:
        name = L["name"]
        names.add(name)
        if L.get("switched_off"):
            if (root / "mov" / f"{name}.mov").exists():
                other.append({"name": name, "why": "switched off (old clip kept on disk, not in the download)"})
            continue
        mov = root / L["files"]["mov"]["path"]
        why = []
        if not mov.exists():
            rows.append({"name": name, "state": "MISSING", "why": [f"no {L['files']['mov']['path']}"]})
            continue
        m = rep.get(name)
        files = png_files(root, L)
        if m is None:
            why.append("no entry in mov/_mov_report.json")
        else:
            span = L["span"]["frames"]
            if list(m.get("span", [])) != list(span):
                why.append(f"span {m.get('span')} in the report, {span} in layers.json")
            if m.get("png_frames") is not None and m["png_frames"] != len(files):
                why.append(f"{m['png_frames']} PNGs when encoded, {len(files)} now")
            if m.get("bytes") and m["bytes"] != mov.stat().st_size:
                why.append(f"file size {mov.stat().st_size} != the report's {m['bytes']} (clip replaced by hand?)")
        if not why:
            mt = mov.stat().st_mtime
            d = root / L["files"]["png_dir"]
            newer = [p for p in files if p.stat().st_mtime > mt]
            dir_newer = d.is_dir() and d.stat().st_mtime > mt
            fp = (m or {}).get("png_fingerprint")
            if fp and (newer or dir_newer or strict):
                if fingerprint(files) != fp:
                    why.append("the PNGs differ from the ones the clip was encoded from (fingerprint)")
            elif newer or dir_newer:
                why.append(f"{len(newer)} PNG(s) newer than the clip" + (" (and files were added or removed)" if dir_newer
                                                                         and not newer else "")
                           + "; the clip has no PNG fingerprint (made before make_movs.py recorded one)")
        rows.append({"name": name, "state": "STALE" if why else "ok", "why": why})
    for n in sorted(set(rep) - names):
        if (root / "mov" / f"{n}.mov").exists():
            other.append({"name": n, "why": "not in layers.json (e.g. 05_fluid in the smoke cut); not in the download"})
    return {"manifest": str(Path(manifest).resolve()), "cut": man.get("cut"), "clips": rows, "not_in_download": other,
            "to_rebuild": [r["name"] for r in rows if r["state"] != "ok"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(HERE / "layers.json"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--strict", action="store_true", help="always compare fingerprints (reads every PNG)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    st = status(a.manifest, a.strict)
    if a.json:
        Path(a.json).write_text(json.dumps(st, indent=1) + "\n")
    if a.list:
        print(",".join(st["to_rebuild"]))
        return 0
    for r in st["clips"]:
        print(f"{r['name']:<26} {r['state']:<8} {'; '.join(r['why'])}")
    for r in st["not_in_download"]:
        print(f"{r['name']:<26} {'-':<8} {r['why']}")
    print(f"{len(st['to_rebuild'])} of {len(st['clips'])} clips to rebuild"
          + (": " + ",".join(st["to_rebuild"]) if st["to_rebuild"] else ""))
    return 1 if a.check and st["to_rebuild"] else 0


if __name__ == "__main__":
    sys.exit(main())
