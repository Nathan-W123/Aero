#!/usr/bin/env python3
"""Split the editors' zip into parts small enough to upload (each under 500 MB, so also under 500 MiB),
then prove that the parts join back into the same zip.

    python3 split_zip.py [--zip aero_f1_layers.zip] [--out upload_parts] [--part-mib 450] [--keep-rejoined]

Writes into --out (made fresh; refused if it is a symlink or inside video_ref):
    aero_f1_layers.zip.001, .002, ...   byte ranges of the zip, in order (plain split, no re-compression)
    SHA256SUMS                          sha256 of every part and of the whole zip
    JOIN.txt                            how to join them on macOS, Linux and Windows, and how to check the result
Check ("verified rejoin"): the parts are joined with the same command JOIN.txt gives for macOS/Linux
(cat), the joined file is compared byte for byte with the zip (and by sha256), and Python's zipfile
CRC-tests the joined file. Each part is checked to be under 500,000,000 bytes. The joined copy is deleted
afterwards unless --keep-rejoined. A summary goes to <out>/split_check.json. Exit 0 only if all of it passed.
"""
import argparse
import filecmp
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "render"))
from out_guard import check_out_dir          # noqa: E402

LIMIT = 500 * 1000 * 1000                     # the stricter of 500 MB and 500 MiB


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=str(HERE / "aero_f1_layers.zip"))
    ap.add_argument("--out", default=str(HERE / "upload_parts"))
    ap.add_argument("--part-mib", type=float, default=450.0)
    ap.add_argument("--keep-rejoined", action="store_true")
    a = ap.parse_args()
    zp = Path(a.zip).resolve()
    part_bytes = int(a.part_mib * 1024 * 1024)
    if part_bytes >= LIMIT:
        raise SystemExit(f"--part-mib {a.part_mib} gives parts of {part_bytes:,} bytes, not under {LIMIT:,}")
    out = check_out_dir(a.out, "parts folder")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    check_out_dir(out, "parts folder")
    total = zp.stat().st_size
    n = max(1, -(-total // part_bytes))
    parts = []
    with open(zp, "rb") as f:
        for i in range(n):
            p = out / f"{zp.name}.{i + 1:03d}"
            left = min(part_bytes, total - i * part_bytes)
            with open(p, "wb") as g:
                while left:
                    b = f.read(min(1 << 22, left))
                    if not b:
                        raise SystemExit(f"{zp}: short read")
                    g.write(b)
                    left -= len(b)
            parts.append(p)
    zsha = sha256(zp)
    rows = [(sha256(p), p.name, p.stat().st_size) for p in parts]
    (out / "SHA256SUMS").write_text("".join(f"{h}  {nm}\n" for h, nm, _ in rows) + f"{zsha}  {zp.name}\n")
    names = [p.name for p in parts]
    join = f"""{zp.name} was split into {n} parts of at most {part_bytes:,} bytes ({a.part_mib:g} MiB) so that each file
is under 500 MB. Download all {n} parts into one folder, join them in order, then unzip {zp.name}.

macOS or Linux (Terminal, in that folder):
    cat {zp.name}.[0-9][0-9][0-9] > {zp.name}
    shasum -a 256 {zp.name}          # Linux: sha256sum {zp.name}

Windows (Command Prompt, in that folder):
    copy /b {'+'.join(names)} {zp.name}
    certutil -hashfile {zp.name} SHA256

(7-Zip can also open {names[0]} directly and joins the parts itself.)

The joined zip must have this SHA-256:
    {zsha}
SHA256SUMS lists the hash of every part and of the joined zip ({total:,} bytes in all). After joining,
    shasum -a 256 -c SHA256SUMS               # Linux: sha256sum -c SHA256SUMS
checks all of them (before joining, the zip's line reports the zip as missing).
"""
    (out / "JOIN.txt").write_text(join)
    # verified rejoin, with the same command as JOIN.txt (cat), into a scratch folder next to the parts
    rj_dir = out.parent / (out.name + "_rejoin_check")
    if rj_dir.exists():
        shutil.rmtree(rj_dir)
    rj_dir.mkdir()
    rj = rj_dir / zp.name
    subprocess.run(f"cat {zp.name}.[0-9][0-9][0-9] > '{rj}'", shell=True, cwd=out, check=True)
    same = filecmp.cmp(rj, zp, shallow=False)
    rsha = sha256(rj)
    with zipfile.ZipFile(rj) as z:
        crc_bad = z.testzip()
        members = len(z.infolist())
    if not a.keep_rejoined:
        shutil.rmtree(rj_dir)
    problems = []
    if not same or rsha != zsha:
        problems.append("the joined parts differ from the zip")
    if crc_bad:
        problems.append(f"zip CRC test failed on {crc_bad} in the joined file")
    big = [nm for _, nm, sz in rows if sz >= LIMIT]
    if big:
        problems.append("parts not under 500 MB: " + ", ".join(big))
    if sum(sz for _, _, sz in rows) != total:
        problems.append("the parts do not add up to the zip's size")
    res = {"zip": str(zp), "zip_bytes": total, "zip_sha256": zsha, "part_bytes_max": part_bytes,
           "parts": [{"file": nm, "bytes": sz, "sha256": h} for h, nm, sz in rows],
           "rejoin": {"command": f"cat {zp.name}.[0-9][0-9][0-9] > {zp.name}", "identical": same,
                      "sha256": rsha, "zip_members": members, "crc_test": "ok" if not crc_bad else crc_bad},
           "problems": problems, "ok": not problems}
    (out / "split_check.json").write_text(json.dumps(res, indent=1) + "\n")
    for h, nm, sz in rows:
        print(f"{nm}  {sz:,} bytes ({sz / 2**20:.1f} MiB)")
    print(f"rejoined with cat: identical {same}, sha256 {rsha[:16]}..., {members} members, CRC "
          + ("ok" if not crc_bad else f"FAILED on {crc_bad}"))
    print("PASS" if not problems else "FAIL: " + "; ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
