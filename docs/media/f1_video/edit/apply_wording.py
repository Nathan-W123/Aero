#!/usr/bin/env python3
"""Apply the wording in edit/copy.json to the video's text layers: one command after editing copy.json.

    python3 edit/apply_wording.py [--all] [--dry-run] [--check] [--no-mov] [--zip]

Run it from anywhere; paths are found from this file (the pipeline folder = the folder holding edit/,
numbers/, render/ and layers/). What it does, in order:

 1. numbers/compute_numbers.py --wording-only: fills the copy.json templates with the saved values
    (numbers.json), re-measures every text box and checks the layout. A FAIL stops here and nothing in
    numbers/ is changed (the failed outputs go to numbers/check/failed/ for a look).
 2. Finds the text layers whose content changed: text.json elements and sections (by layer), readout.json
    (17_b4_readout), equation.png (14_b3_equation), the element groups switched on or off (copy.json
    "groups": the layers they draw on), and a fresh set of text cards compared with layers/text_cards
    (catches the sparkline label and anything else drawn from copy.json directly). A layer whose groups
    are now all off is "switched off": its PNGs and card are removed, it gets no clip and layers.json
    takes it out of the stack (and so out of the timelines and the zip).
    A change to a part of text.json that belongs to no single layer re-renders all 17 text layers.
    --all re-renders all 17 regardless.
 3. render/compose.py render/text_inputs all --layers layers/png --only <changed>: the PNG sequences of
    those layers only (9-11 s per layer measured; no 3D, no Chromium). Then the text cards.
 4. layers/make_movs.py --only <changed>: their ProRes 4444 clips, if mov/ exists and ffmpeg is installed
    (skip with --no-mov). The timeline files stay valid while no span changes and no layer is switched on
    or off; a WARNING at the end says when they (and the zip and the flattened video) must be rebuilt.
 5. layers/build_layers_json.py and layers/build_readme_editing.py: the manifest and the editing guide.
 6. The voxel still, if a voxel.* entry changed and render/vox/voxel_raw.png exists.
 7. --zip: layers/make_zip.py (the download for editors).

--dry-run does step 1 in a scratch copy and step 2, prints what would be re-rendered, and changes nothing.
--check: like --dry-run, and also renders the text cards from the current numbers/ into a scratch folder and
compares them with layers/text_cards; exit 0 only if no text layer would change (the text layers are current
with copy.json). build_deliverables.sh runs it first.
Each step that cannot run here (missing folder or tool) is reported as skipped, not silently dropped.
"""
import argparse
import ast
import filecmp
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NUM, RENDER, LAYERS, EDIT = ROOT / "numbers", ROOT / "render", ROOT / "layers", ROOT / "edit"
TEXT_INPUTS = RENDER / "text_inputs"
PY = sys.executable

# text.json sections that belong to one layer (anything else that changes -> all layers)
SECTION_LAYER = {"bars": "24_b5_bars", "bars_layout": "24_b5_bars", "bars_axis": "24_b5_bars",
                 "tracer_legend": "13_tracer_legend", "cp_legend": "23_b5_cp_legend", "cp_key": "21_b5_claims",
                 "inset": "22_b5_inset_frame_label"}
# sections that are bookkeeping (no pixels): ignored
SECTION_IGNORE = {"headline_verbatim", "end_card_full_string", "layout_checks"}


def layer_groups():
    """compose.py's LAYER_GROUPS, read without importing compose (which loads every input at import)."""
    tree = ast.parse((RENDER / "compose.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "LAYER_GROUPS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit("LAYER_GROUPS not found in render/compose.py")


GROUPS = layer_groups()
ALL = [g for g, _ in GROUPS]


def group_of(eid):
    for g, ids in GROUPS:
        for i in ids:
            if eid == i or (i.endswith("*") and eid.startswith(i[:-1])):
                return g
    return None


def run(cmd, cwd, log):
    t0 = time.time()
    print("$ (cd " + str(Path(cwd).relative_to(ROOT) if Path(cwd).is_relative_to(ROOT) else cwd) + " && "
          + " ".join(str(c) for c in cmd) + ")", flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, text=True, capture_output=True)
    out = (r.stdout or "") + (r.stderr or "")
    tail = "\n".join(out.rstrip().splitlines()[-12:])
    if tail:
        print("   " + tail.replace("\n", "\n   "), flush=True)
    log.append({"cmd": " ".join(str(c) for c in cmd), "cwd": str(cwd), "rc": r.returncode,
                "s": round(time.time() - t0, 1)})
    return r.returncode, out


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def snapshot(num_dir):
    j = lambda n: json.loads((num_dir / n).read_text()) if (num_dir / n).exists() else None
    return {"text": j("text.json"), "readout": j("readout.json"), "equation": sha(num_dir / "equation.png"),
            "numbers": j("numbers.json")}


def changed_layers(old, new):
    why = {}

    def add(g, reason):
        why.setdefault(g, []).append(reason)
    oe = {e["id"]: e for e in old["text"]["elements"]}
    ne = {e["id"]: e for e in new["text"]["elements"]}
    for eid in sorted(set(oe) | set(ne)):
        if oe.get(eid) != ne.get(eid):
            g = group_of(eid)
            if g:
                add(g, f"text.json element {eid}")
            else:
                for g2 in ALL:
                    add(g2, f"text.json element {eid} (in no layer group)")
    og, ng = old["text"].get("groups") or {}, new["text"].get("groups") or {}
    for g in sorted(set(og) | set(ng)):
        a, b = og.get(g, {}).get("enabled", True), ng.get(g, {}).get("enabled", g != "b5.cp_key")
        if a != b:
            add((ng.get(g) or og.get(g))["layer"], f"group {g} switched {'on' if b else 'off'}")
    for k in sorted(set(old["text"]) | set(new["text"])):
        if k == "elements" or k in SECTION_IGNORE or old["text"].get(k) == new["text"].get(k):
            continue
        if k == "groups":                                  # handled above (only 'enabled' draws anything)
            continue
        if k in SECTION_LAYER:
            add(SECTION_LAYER[k], f"text.json {k}")
        else:
            for g in ALL:
                add(g, f"text.json {k} (shared by all layers)")
    if old["readout"] != new["readout"]:
        add("17_b4_readout", "readout.json")
    if old["equation"] != new["equation"]:
        add("14_b3_equation", "equation.png")
    return why


def switched_off(text):
    """2D layers on which every element group is off (text.json groups), and the 3D layers of groups that are off."""
    groups = text.get("groups") or {}
    by_layer = {}
    for g, v in groups.items():
        by_layer.setdefault(v["layer"], []).append(v["enabled"])
    off2d = [L for L in ALL if L in by_layer and not any(by_layer[L])]
    off3d = sorted({v["layer_3d"] for v in groups.values() if v.get("layer_3d") and not v["enabled"]})
    return off2d, off3d


def card_diffs(tmp, log):
    """Render the text cards from the current inputs into tmp and list the layers whose card differs."""
    if not (LAYERS / "text_cards").is_dir():
        return None, None                              # no cards to compare with (e.g. a fresh clone)
    cards = Path(tmp) / "cards"
    rc, out = run([PY, "compose.py", TEXT_INPUTS, "--cards", cards], RENDER, log)
    if rc:
        raise SystemExit("compose.py --cards failed:\n" + out[-2000:])
    diff = []
    for g in ALL:
        a, b = cards / f"{g}.png", LAYERS / "text_cards" / f"{g}.png"
        if a.exists() != b.exists() or (a.exists() and not filecmp.cmp(a, b, shallow=False)):
            diff.append(g)
    return diff, cards


def voxel_changed(old_nums, new_nums):
    """True if any voxel.* entry's filled text differs from what the voxel still was labelled with."""
    stamp = RENDER / "vox" / "voxel_overlay_copy.json"
    sys.path.insert(0, str(EDIT))
    import copytext
    entries = copytext.load()
    vals = copytext.number_values(new_nums)
    now = {}
    for k in entries:
        if k.startswith("voxel."):
            try:
                now[k] = copytext.text(entries, k, vals)
            except Exception:
                now[k] = copytext.raw(entries, k)        # entries with local values: compare the template
    if not stamp.exists():
        return now, None
    return now, json.loads(stamp.read_text()) != now


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="re-render all 17 text layers")
    ap.add_argument("--dry-run", action="store_true", help="show what would change, change nothing")
    ap.add_argument("--check", action="store_true", help="exit 1 if any text layer would change (changes nothing)")
    ap.add_argument("--no-mov", action="store_true", help="do not re-encode the .mov clips")
    ap.add_argument("--zip", action="store_true", help="rebuild the editors' zip at the end")
    a = ap.parse_args()
    if a.check:
        a.dry_run = True
    t_start = time.time()
    log, skipped = [], []
    if not TEXT_INPUTS.is_dir():
        raise SystemExit(f"missing {TEXT_INPUTS}: make it with (cd render && python3 make_text_inputs.py <render dir>)")

    old = snapshot(NUM)
    tmp = Path(tempfile.mkdtemp(prefix="apply_wording_"))
    try:
        # 1. fill the templates and check the layout
        if a.dry_run:
            work = tmp / "numbers"
            shutil.copytree(NUM, work, ignore=shutil.ignore_patterns("check"))
            shutil.copytree(EDIT, tmp / "edit", ignore=shutil.ignore_patterns("__pycache__"))
            # compute_numbers reads the run data from car2/ next to numbers/ (repo layout) or one level up
            # (scratch layout) and the assets from ../assets; link them into the scratch copy
            data = ROOT if (ROOT / "car2").is_dir() else ROOT.parent
            for extra in ("car2", "validate_refinement.json", "validate_refinement.log"):
                if (data / extra).exists():
                    (tmp / extra).symlink_to(data / extra)
            if (ROOT / "assets").exists():
                (tmp / "assets").symlink_to(ROOT / "assets")
            rc, out = run([PY, "compute_numbers.py", "--wording-only"], work, log)
            new = snapshot(work)
        else:
            rc, out = run([PY, "compute_numbers.py", "--wording-only"], NUM, log)
            new = snapshot(NUM)
        if rc:
            fails = [s for s in out.splitlines() if "FAIL" in s or "NOT WRITTEN" in s or "Error" in s]
            print("\nSTOPPED: the new wording does not pass the layout checks (or the templates have an error).")
            print("\n".join(fails[:20]) or out[-2000:])
            print("Nothing was re-rendered. Shorten the text or split it into more lines, then run this again.")
            return 1

        # 2. what changed
        why = changed_layers(old, new)
        if not a.dry_run:
            cdiff, _ = card_diffs(tmp, log)
            if cdiff is None:
                skipped.append("text-card comparison: no layers/text_cards here (only text.json, readout.json and "
                               "equation.png changes are detected; use --all to be sure)")
            for g in cdiff or []:
                why.setdefault(g, []).append("text card differs")
        elif a.check and not why:
            # numbers/ already equals what step 1 makes, so cards rendered from it show the current wording
            cdiff, _ = card_diffs(tmp, log)
            if cdiff is None:
                print("--check: no layers/text_cards to compare with")
                return 1
            for g in cdiff:
                why.setdefault(g, []).append("text card differs")
        else:
            skipped.append("text-card comparison (needs the new numbers/ outputs in place; not done in --dry-run)")
        todo = ALL if a.all else [g for g in ALL if g in why]
        # smoke cut: no tracer legend is drawn because edit/copy.json groups.tracer_legend is off (compute_numbers.py
        # TRACER_LEGEND only reads that switch), so 13_tracer_legend is handled like every switched-off layer
        # (step 3 removes its PNGs and card and marks it in layers_2d.json; switching the group back on renders
        # it again). It is not dropped from todo here: a layer left with stale PNGs would go back into the stack.
        vox_now, vox_changed = voxel_changed(old["numbers"], new["numbers"])
        print("\nText layers to re-render:" if todo else "\nNo text layer changed.")
        for g in todo:
            print(f"  {g}: " + ("--all" if a.all and g not in why else "; ".join(why[g][:4])
                                + (f" (+{len(why[g]) - 4} more)" if len(why[g]) > 4 else "")))
        if vox_changed:
            print("  voxel still: a voxel.* entry changed")
        if a.check:
            print("\n--check: " + ("the text layers are current with edit/copy.json." if not todo
                                   else "OUT OF DATE (run python3 edit/apply_wording.py)")
                  + (" (The voxel still's labels are out of date; it is not part of the video.)" if vox_changed else "")
                  + " Nothing was changed.")
            return 0 if not todo else 1
        if a.dry_run:
            print("\n--dry-run: nothing was changed.")
            return 0

        # 3. PNG sequences of the changed layers, then the text cards
        spans_before, stack_before, warnings = {}, None, []
        if (LAYERS / "layers.json").exists():
            _man = json.loads((LAYERS / "layers.json").read_text())["layers"]
            spans_before = {L["name"]: (L["span"] or {}).get("visible_runs") for L in _man}   # null while switched off
            stack_before = {L["name"] for L in _man if L["in_stack"]}
        if todo:
            rc, out = run([PY, "compose.py", TEXT_INPUTS, "all", "--layers", LAYERS / "png", "--only", ",".join(todo)],
                          RENDER, log)
            if rc:
                raise SystemExit("compose.py --layers failed:\n" + out[-3000:])
            rc, out = run([PY, "compose.py", TEXT_INPUTS, "--cards", LAYERS / "text_cards"], RENDER, log)
            if rc:
                raise SystemExit("compose.py --cards failed:\n" + out[-3000:])

        # 4. editor clips (none for a layer that is switched off: it has no PNGs)
        off2d, off3d = switched_off(new["text"])
        old_off2d, old_off3d = switched_off(old["text"])
        mov_todo = [g for g in todo if g not in off2d]
        for g in todo:
            if g in off2d and (LAYERS / "mov" / f"{g}.mov").exists():
                skipped.append(f"{g} is switched off: its old clip mov/{g}.mov is left on disk but is no longer in "
                               "layers.json's stack, the timelines or the zip (move it away if you like)")
        if set(off3d) != set(old_off3d):
            smoke = ((LAYERS / "layers.json").exists()
                     and json.loads((LAYERS / "layers.json").read_text()).get("cut") == "smoke")   # build_layers_json.py CUT
            for name in sorted(set(off3d) ^ set(old_off3d)):
                skipped.append(f"3D layer {name} was switched {'off' if name in off3d else 'on'}: the flattened video's "
                               "frames3d still need the matching 3D stack (HOW_TO_EDIT_TEXT.md section 4, 'b5.inset on'). "
                               + ("Smoke cut: (cd render && python3 stack_smoke_3d.py <render> all) after this run; its "
                                  "default order is layers.json's in-stack 3D layers, so it now "
                                  + ("leaves the layer out" if name in off3d else "stacks the layer") if smoke else
                                  "Tracer cut: (cd layers && python3 stack.py --write-3d ../render/<render>/frames3d)")
                               + ". Then python3 render/check_layout.py --inset-only render/<render> must print PASS"
                               + ("" if name in off3d else f"; re-render {name} with capture_layers.mjs only if its window changed"))
        todo_mov_note = todo
        todo = mov_todo
        if todo and a.no_mov:
            skipped.append("make_movs.py (--no-mov): the .mov clips of " + ", ".join(todo) + " are now OUT OF DATE")
        elif todo and not (LAYERS / "mov").is_dir():
            skipped.append("make_movs.py: no layers/mov folder here")
        elif todo and not shutil.which("ffmpeg"):
            skipped.append("make_movs.py: ffmpeg not installed; the .mov clips of " + ", ".join(todo) + " are now OUT OF DATE")
        elif todo:
            rc, out = run([PY, "make_movs.py", "--only", ",".join(todo)], LAYERS, log)
            if rc:
                raise SystemExit("make_movs.py failed:\n" + out[-3000:])
        todo = todo_mov_note

        # 5. manifest and editing guide (only where every layer's PNGs are here: layers.json counts them)
        have_all = False
        if (LAYERS / "layers.json").exists():
            man = json.loads((LAYERS / "layers.json").read_text())
            have_all = all((LAYERS / L["files"]["png_dir"]).is_dir() for L in man["layers"])
        if todo and not have_all:
            skipped.append("build_layers_json.py / build_readme_editing.py: the PNG folders of the other layers are not "
                           "here (layers.json counts them), so layers.json and README_EDITING.md were left as they are")
        elif todo:
            for script in ("build_layers_json.py", "build_readme_editing.py"):
                if (LAYERS / script).exists():
                    rc, out = run([PY, script], LAYERS, log)
                    if rc:
                        skipped.append(f"{script} failed (rc {rc}): " + out.strip().splitlines()[-1][:200])
            if (LAYERS / "layers.json").exists():
                man_after = json.loads((LAYERS / "layers.json").read_text())["layers"]
                after = {L["name"]: (L["span"] or {}).get("visible_runs") for L in man_after}
                moved = [g for g in todo if spans_before.get(g) and after.get(g)          # switched on/off: reported below
                         and after.get(g) != spans_before.get(g)]
                if moved:
                    warnings.append("the frame span of " + ", ".join(moved) + " changed")
                now_in = {L["name"] for L in man_after if L["in_stack"]}
                if stack_before is not None and now_in != stack_before:
                    on_ = sorted(now_in - stack_before)
                    off_ = sorted(stack_before - now_in)
                    warnings.append("layers were " + "; ".join(x for x in (
                        ("switched on: " + ", ".join(on_)) if on_ else "", ("switched off: " + ", ".join(off_)) if off_ else "") if x))
                if warnings:
                    print("\nWARNING: " + "; ".join(warnings) + ". The timeline files and the zip no longer match: "
                          "rebuild them ((cd layers && <python with opentimelineio> make_timeline.py), then make_zip.py), "
                          "and the flattened video (HOW_TO_EDIT_TEXT.md section 4); ./build_deliverables.sh does all of it.")

        # 6. voxel still
        raw = RENDER / "vox" / "voxel_raw.png"
        if vox_changed:
            if raw.exists() and (ROOT / "stills").is_dir():
                rc, out = run([PY, "compose_voxel.py", "vox/voxel_raw.png", "vox/voxel_raw.json",
                               "../stills/voxel_overlay.png"], RENDER, log)
                if rc == 0:
                    (RENDER / "vox" / "voxel_overlay_copy.json").write_text(json.dumps(vox_now, indent=1, ensure_ascii=False) + "\n")
            else:
                skipped.append("voxel still: render/vox/voxel_raw.png or stills/ not here")

        # 7. zip
        if a.zip:
            if (LAYERS / "make_zip.py").exists():
                rc, out = run([PY, "make_zip.py"], LAYERS, log)
                if rc:
                    skipped.append("make_zip.py failed: " + out.strip().splitlines()[-1][:200])
            else:
                skipped.append("make_zip.py not here")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\nDone in {time.time() - t_start:.0f} s. Re-rendered: {', '.join(todo) if todo else 'nothing'}.")
    print("Where every entry is now on screen: edit/copy_status.md")
    if skipped:
        print("Skipped:\n  " + "\n  ".join(skipped))
    (LAYERS / "logs").mkdir(exist_ok=True)
    (LAYERS / "logs" / "apply_wording_last.json").write_text(json.dumps(
        {"utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "rerendered": todo,
         "why": {g: why.get(g, ["--all"]) for g in todo}, "skipped": skipped, "steps": log}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
