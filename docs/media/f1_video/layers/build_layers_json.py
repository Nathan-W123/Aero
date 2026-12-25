#!/usr/bin/env python3
"""Merge layers_3d.json and layers_2d.json into layers.json (the one manifest editors and scripts use).

    python3 build_layers_json.py            # writes layers.json next to this file

Paths inside layers.json are RELATIVE: layer paths (png/, mov/, text_cards/) to the folder holding
layers.json, re-render commands to the pipeline root (the folder holding render/, numbers/, layers/).
If mov/_mov_report.json exists (written by make_movs.py) its measured sizes are copied in.
"reference_frames" is the current cut's flattened frames (REFERENCE below): stack.py compares with them by
default. A stack check (stack_check*.json) is copied in only while it is current: made against those
frames, with this stack order, on all frames, and newer than its inputs (the stack's PNGs or clips, and
the reference frames). "package_status" says which clips, timelines and checks still need a rebuild
(build_deliverables.sh in the pipeline folder does all of it in order). Run it again after stack.py.
Switched-off layers (every element group drawn on a 2D layer is off in copy.json "groups", as
layers_2d.json records; a 3D layer whose group is off, e.g. 06_inset_underside with b5.inset) stay in
the list with "in_stack": false and a "switched_off" block, so stack.py, make_timeline.py, make_movs.py
and make_zip.py leave them out; set the group's enabled back to true to bring them back.
"""
import json
import re
import os
from pathlib import Path

from clip_status import layers_signature, status as clip_status

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FPS = 30
NFRAMES = 690
# Which air layer is in the stack.  "smoke": 05_smoke, white dye carried by the solver's unsteady snapshots
# (smoke/final/gen_smoke.py), with no tracer legend (edit/copy.json groups.tracer_legend enabled false).
# "tracer": 05_fluid, the tracer streaks of the posted video, with the text layer 13_tracer_legend.
# Both 3D folders stay in png/; switching back is this line, groups.tracer_legend.enabled = true (then
# python3 edit/apply_wording.py renders layer 13 again) and a re-run of the two doc scripts.
CUT = "smoke"
SMOKE_PASS = HERE / "logs" / "pass_smoke.json"     # written by render/capture_layers.mjs smoke all
# The flattened frames each cut is checked against (relative to the pipeline folder). Smoke cut: the merged
# render render/final_text (frames3d = the stack of the in-stack 3D layers by render/stack_smoke_3d.py, record
# render/final_text/frames3d_stack.json; frames = compose.py). Tracer cut: the posted video's frozen frames.
# The smoke cut's render folder: $AERO_RENDER (build_deliverables.sh --render sets it), else the one the last
# layers.json named (so a build from render/<own folder> stays the reference), else final_text.
_prev = json.loads((HERE / "layers.json").read_text()).get("reference_frames") if (HERE / "layers.json").exists() else None
_prev = _prev.split("/")[1] if _prev and _prev.startswith("render/") and _prev.endswith("/frames") \
    and (ROOT / _prev).is_dir() else None
RENDER_DIR = os.environ.get("AERO_RENDER") or _prev or "final_text"
REFERENCE = {"smoke": f"render/{RENDER_DIR}/frames", "tracer": "../video_ref/render/final_v3/frames"}[CUT]
REF_3D_RECORD = str(Path(REFERENCE).parent / "frames3d_stack.json")

d3 = json.loads((HERE / "layers_3d.json").read_text())
d2 = json.loads((HERE / "layers_2d.json").read_text())
mov_report = {}
if (HERE / "mov" / "_mov_report.json").exists():
    _r = json.loads((HERE / "mov" / "_mov_report.json").read_text())
    mov_report = {m["name"]: m for m in _r["movs"] + _r.get("not_in_manifest", [])}


def rel_root(p):
    """A path relative to the pipeline folder when it is inside it (so the manifest reads the same in the repo)."""
    if not p:
        return p
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def sec(f):
    return round(f / FPS, 4)


def span_block(runs):
    runs = [list(map(int, r)) for r in runs]
    first, last = runs[0][0], runs[-1][1]
    return {
        "frames": [first, last],
        "seconds": [sec(first), sec(last + 1)],
        "duration_frames": last - first + 1,
        "duration_s": sec(last - first + 1),
        "visible_runs": runs,
        "visible_runs_seconds": [[sec(a), sec(b + 1)] for a, b in runs],
        "visible_frames": sum(b - a + 1 for a, b in runs),
        "seconds_note": "start = first/30, end = (last+1)/30 (end is exclusive, i.e. the clip's out point)",
    }


def files_block(name, runs):
    png_dir = HERE / "png" / name
    pngs = sorted(png_dir.glob("[0-9][0-9][0-9][0-9].png"))
    first, last = runs[0][0], runs[-1][1]
    mov = {
        "path": f"mov/{name}.mov",
        "first_video_frame": first,
        "frames": last - first + 1,
        "note": ("ProRes 4444 + alpha (straight), 30 fps; frame 1 of the clip is video frame "
                 f"{first}, so place it at {sec(first)} s ({first} frames)."),
    }
    if len(runs) > 1:
        mov["note"] += (" The clip runs from the layer's first to its last visible frame; frames between "
                        "its visible runs are fully transparent.")
    if not (HERE / "mov" / f"{name}.mov").exists():
        mov["note"] = "not built yet: python3 make_movs.py --only " + name + ". " + mov["note"]
    if name in mov_report:
        m = mov_report[name]
        mov.update({k: m[k] for k in ("bytes", "codec", "pix_fmt", "nb_frames", "fps", "roundtrip") if k in m})
    return {
        "png_dir": f"png/{name}",
        "png_pattern": "%04d.png (video frame number)",
        "png_count": len(pngs),
        "png_bytes": sum(p.stat().st_size for p in pngs),
        "mov": mov,
    }


TEXT = json.loads((HERE.parent / "numbers" / "text.json").read_text())
ELS = {e["id"]: e for e in TEXT["elements"]}
CPM = TEXT["cp_mix"]
INS = TEXT["inset"]["rect"]
INF = TEXT["inset"].get("frames_if_enabled", TEXT["inset"]["frames"])     # its window when on
GROUPS = TEXT.get("groups") or {}


def on(g):
    return GROUPS.get(g, {}).get("enabled", g != "b5.cp_key")


OFF_3D = {v["layer_3d"]: g for g, v in GROUPS.items() if v.get("layer_3d") and not v["enabled"]}


def off_block(groups):
    return {"groups": groups,
            "note": "switched off: every element group on this layer is off in edit/copy.json 'groups' (" + ", ".join(groups)
                    + "). Not in the stack, the timelines or the zip. To bring it back set the group's \"enabled\" "
                    "to true and run python3 edit/apply_wording.py (it re-renders a 2D layer; a 3D layer needs its frames3d "
                    "stacked again, see edit/HOW_TO_EDIT_TEXT.md section 4)"}


def words(eid):
    e = ELS[eid]
    t = e.get("text")
    if isinstance(t, list):
        t = " / ".join(t)
    return " / ".join(str(t).split("\n"))


PLAIN_3D = {
    "01_background_road": "The dark background and the rolling road (belt with its lit pool, seams and grain). "
                          "Opaque. No car, no shadow.",
    "02_road_shadow": "The car's soft contact shadow on the road, as black with transparency. Lower its opacity "
                      "to lighten the shadow, hide it to remove it.",
    "03_car": "The car exactly as in the video: glossy black, turning into the pressure colours (blue = suction, "
              f"orange/yellow = pressure) over frames {CPM['in'][0]}-{CPM['in'][1]} and back over "
              f"{CPM['out'][0]}-{CPM['out'][1]}.",
    "04_arrow": "The white 3D inflow arrow above the nose in beat 2 (its word label is the separate text layer "
                "12_b2_air_label).",
    "05_fluid": "The flow tracers (the moving air streaks), already cut out where the car hides them. Sits ABOVE "
                "the car layer because the streaks in front of the car are drawn over it.",
    "05_smoke": "The smoke: white dye carried by the solver's unsteady flow, released at the front wing, the tyres, "
                "the floor, the diffuser and the rear wing; undisturbed air is transparent. Already cut out where "
                "the car hides it. Sits ABOVE the car layer because smoke in front of the car is drawn over it.",
    "06_inset_underside": f"The beat-5 view from below: the {INS['w']} x {INS['h']} px panel at x {INS['x']}, "
                          f"y {INS['y']} with the car seen from underneath in pressure colours, including the "
                          "panel's dark background. Opaque inside the panel on every frame, also while it fades "
                          f"in (frames {INF['fade_in'][0]}-{INF['fade_in'][1]}) and out ({INF['fade_out'][0]}-"
                          f"{INF['fade_out'][1]}): the fade is baked in as a colour change from the background "
                          "colour of layer 01, so it only looks right over that background. If you change or "
                          "recolour the background, fade this clip with its Opacity instead.",
    "alt_car_gloss": "ALTERNATE, not in the stack: the car glossy black on every frame. Put it in place of 03_car "
                     "to drop the pressure-colour reveal.",
    "alt_car_cp": "ALTERNATE, not in the stack: the car in pressure colours on every frame. Put it in place of "
                  "03_car to show pressure all the time, or cross-fade 03_car into it at another time.",
}

SMOKE_3D = {
    "name": "05_smoke", "page_layer": "smoke", "span": [0, NFRAMES - 1], "folder": "layers/png/05_smoke",
    "command": "cd render && node capture_layers.mjs smoke all", "seconds_per_frame": None, "pass_wall_s": None,
    "contents": "The smoke, already held out where the car (and the arrow) hide it, dimmed during the Cp beat "
                "with the same gain as the tracers (0.55 at the dimmest).",
    "method": "Dye filaments advected by smoke/final/gen_smoke.py through the solver's unsteady snapshots "
              "(car2/runs/s40_re2750_unsteady, one snapshot every 12 lattice steps: trilinear in space, linear in "
              "time, RK4 with 4 substeps per frame, 12 lattice steps per frame) and drawn by car.html?layer=smoke "
              "as soft ribbons and puffs, accumulated in a half-float target, lit (warm key, cool ambient, "
              "self-shadow) and read back as 16-bit premultiplied RGBA (layer_matte.py premul16). Occlusion: a "
              "4x MSAA depth pre-pass of the belt, car and arrow; smoke behind the car is hidden, smoke in front of "
              "it is drawn at reduced strength.",
}
if CUT == "smoke" and SMOKE_PASS.exists():
    _sp = json.loads(SMOKE_PASS.read_text())
    SMOKE_3D["seconds_per_frame"] = _sp.get("wall_s_per_frame")
    SMOKE_3D["pass_wall_s"] = _sp.get("wall_s")

layers = []
for L in d3["layers"]:
    if CUT == "smoke" and L["name"] == "05_fluid":
        L = {**L, **SMOKE_3D}
    name = L["name"]
    runs = [L["span"]]
    page_layer = L["page_layer"]
    pass_name = {"road_full": "road_shadow"}.get(page_layer, page_layer)
    off = OFF_3D.get(name)
    layers.append({
        "order": L["order"],
        "name": name,
        "kind": "3d",
        "in_stack": bool(L["in_stack"]) and not off,
        **({"swap_for": "03_car"} if not L["in_stack"] else {}),
        **({"switched_off": {**off_block([off]), "files_note": "its PNGs from the last 3D pass are kept in files.png_dir "
                             "(still valid for the window in text.json inset.frames_if_enabled); like every switched-off "
                             "layer it has no clip in the package (files.mov is null; an old mov/" + name + ".mov on disk "
                             "is not in the download: after switching it back on, (cd layers && python3 make_movs.py --only "
                             + name + ") rebuilds it); the flattened video's "
                             "frames3d must be stacked without it: "
                             + ("(cd render && python3 stack_smoke_3d.py <render> all), whose default order is the in-stack "
                                "3D layers of this file" if CUT == "smoke" else
                                "(cd layers && python3 stack.py --write-3d ../render/<render>/frames3d)")
                             + ", or rendered anew; switched back on, the same command stacks it again "
                               "(edit/HOW_TO_EDIT_TEXT.md section 4, 'b5.inset on')"}} if off else {}),
        "span": span_block(runs),
        "blend": "normal",
        "alpha": "straight (un-premultiplied)",
        "description": PLAIN_3D[name],
        # fix3b TB-2: the 03_car Cp window comes from text.json cp_mix (layers_3d.json holds the tracer cut's 540-552)
        "technical": (re.sub(r"cp_mix \d+-\d+ in, \d+-\d+ out",
                             f"cp_mix {CPM['in'][0]}-{CPM['in'][1]} in, {CPM['out'][0]}-{CPM['out'][1]} out", L["contents"])
                      if name == "03_car" else L["contents"]),
        "method": L["method"],
        # fix5 TV-7: a switched-off 3D layer has no clip (mov null, as for switched-off 2D layers); png_dir is kept
        "files": {**files_block(name, runs), "mov": None} if off else files_block(name, runs),
        "rerender": {
            "cwd": "render",
            "command": f"node capture_layers.mjs {pass_name} {'all' if name == '05_smoke' else 'span'}",
            "measured_s_per_frame": L.get("seconds_per_frame"),
            "measured_pass_wall_s": L.get("pass_wall_s"),
            "note": "Renders this layer only, in headless Chromium (SwiftShader), into layers/png/"
                    f"{name}/. Needs assets/ (car, tracers, road shadow)"
                    + (", smoke/final/data (made by (cd smoke/final && python3 gen_smoke.py))" if name == "05_smoke" else "")
                    + " and numbers/text.json. Then re-run layers/make_movs.py --only " + name + " for the .mov.",
        },
    })

for L in d2["layers"]:
    name = L["name"]
    if CUT == "smoke" and name == "13_tracer_legend" and not L.get("switched_off"):
        print("warning: smoke cut with the tracer legend on (edit/copy.json groups.tracer_legend): the legend "
              "describes the tracer colours, not the white smoke")
    if L.get("switched_off"):
        layers.append({
            "order": L["order"], "name": name, "kind": "2d", "in_stack": False,
            "switched_off": off_block(L.get("groups_off", [])),
            "span": None, "blend": "normal", "alpha": "straight (un-premultiplied)", "description": None,
            "element_ids": [], "copy_json_entries": L.get("copy_json_entries", []), "text_card": None,
            "files": {"png_dir": f"png/{name}", "png_pattern": "%04d.png (video frame number)", "png_count": 0,
                      "png_bytes": 0, "mov": None},
            "rerender": {"cwd": "render", "command": f"python3 compose.py text_inputs all --layers ../layers/png --only {name}",
                         "note": "switched off; see switched_off.note"},
        })
        continue
    runs = L["span"]["runs"]
    layers.append({
        "order": L["order"],
        "name": name,
        "kind": "2d",
        "in_stack": True,
        "span": span_block(runs),
        "blend": "normal",
        "alpha": "straight (un-premultiplied)",
        "description": None,  # filled below
        "element_ids": L["element_ids"],
        "copy_json_entries": L.get("copy_json_entries", []),
        "text_card": f"text_cards/{name}.png",
        "files": files_block(name, runs),
        "rerender": {
            "cwd": "render",
            "command": f"python3 compose.py text_inputs all --layers ../layers/png --only {name}",
            "inputs_note": "render/text_inputs holds what the 2D layers follow from the 3D render (arrow and inset "
                           "positions per frame, the car mask on the Air-label frames, the legend colours); "
                           "made by render/make_text_inputs.py from the capture.mjs render folder",
            "measured_s": "8.9-10.9 s per layer (2D build report); all 17 layers 245 s",
            "note": "Wording: edit edit/copy.json, then python3 edit/apply_wording.py does everything (fills "
                    "the templates, re-renders the changed layers, their .mov clips, this file and the README).",
        },
    })

ROLE_2D = {
    "10_b1_headline": "Opening headline (top band). Also on the last 4 frames, where it fades back in for the loop.",
    "11_b2_caption": "Beat-2 caption" + (" and the small Re line under it (the run's Re and the real-F1-car range, "
                                         "38 px)" if on("b2.compare") else "") + " (top band).",
    "12_b2_air_label": "The word label next to the 3D inflow arrow (follows the arrow).",
    "13_tracer_legend": "Tracer colour legend (slow -> fast air): words, end speeds and the gradient bar.",
    "14_b3_equation": ("Beat-3 context line and the" if on("b3.context") else "Beat-3") + " lattice Boltzmann (BGK) equation.",
    "15_b3_method": "Beat-3 method lines.",
    "16_b4_caption": "Beat-4 caption (cells, run time, CPU cores).",
    "17_b4_readout": "Beat-4 live force readout (Cd and Cl counting, step counter" + (", note under it" if on("b4.readout.note") else "") + ").",
    "18_b4_sparkline": "Beat-4 small Cl history graph and its label.",
    "19_b4_progress": "Beat-4 progress bar (no words).",
    "20_re_tag": "Small persistent Reynolds-number tag, beat 3 to beat 6.",
    "21_b5_claims": ("Beat-5 title and the two claims (top band)." if on("b5.title") and on("b5.claim1") and on("b5.claim2")
                     and not on("b5.cp_key") else
                     "Beat-5 " + " and ".join([w for w, g in (("title", "b5.title"), ("claim", "b5.claim1"),
                                                              ("second claim" if on("b5.claim1") else "claim", "b5.claim2"),
                                                              ("colour key (a cool and a warm chip from the car's pressure colours, "
                                                               "with their words)", "b5.cp_key")) if on(g)]) + " (top band)."),
    "22_b5_inset_frame_label": "Thin outline around the underside inset and its label (the inset picture itself "
                               "is 3D layer 06_inset_underside).",
    "23_b5_cp_legend": "Beat-5 vertical pressure-colour legend (words only) and its colour bar.",
    "24_b5_bars": "Beat-5 lift-by-part bar chart: title, axis words, row labels, white bars, whole-car value.",
    "25_b6_sphere": "Beat-6 " + (" and ".join([w for w, g in (("sphere validation card", "b6.check"),
                                                              ("car-grid card (the same car on the coarser Size-30 grid)", "b6.grid"))
                                               if on(g)]) or "card") + ".",
    "26_b7_end_card": "Beat-7 end card (title and subtitle).",
}


def describe_2d(L):
    if L.get("switched_off"):
        return "SWITCHED OFF (copy.json groups: " + ", ".join(L["switched_off"]["groups"]) + "). " + ROLE_2D[L["name"]]
    shown = [words(e) for e in L["element_ids"] if e in ELS and ELS[e].get("text")]
    d = ROLE_2D[L["name"]]
    if shown:
        d += " Shows: " + " | ".join(f"'{w}'" for w in shown) + "."
    return d


for L in layers:
    if L["kind"] == "2d":
        L["description"] = describe_2d(L)
    elif L.get("switched_off"):
        L["description"] = "SWITCHED OFF (copy.json groups: " + ", ".join(L["switched_off"]["groups"]) + "). " + L["description"]

in_stack = sorted([L for L in layers if L["in_stack"]], key=lambda L: L["order"])
alts = [L for L in layers if not L["in_stack"] and not L.get("switched_off")]
offs = sorted([L for L in layers if L.get("switched_off")], key=lambda L: L["order"])
ordered = in_stack + alts + offs

ORDER_NOTE = {
    "tracer": d3["order_note"],
    "smoke": "The order is the GPU's draw order in car.html: belt (opaque, renderOrder -1), car (opaque), arrow "
             "(transparent, renderOrder 0), smoke (transparent, drawn after the car with its car holdout baked in), "
             "then the inset in its own viewport. The smoke sits ABOVE the car because smoke passing in front of "
             "the car is drawn over it (smoke behind the car is already cut out). The flattened 3D frames of this "
             "cut are the stack of these layers in this order (" + REF_3D_RECORD + "), so the order is exact by "
             "construction. The tracer cut's measurement of the same order (05_fluid) is in layers_3d.json order_note.",
}[CUT]

ROOT_REAL = os.path.realpath(ROOT)
REF_REAL = os.path.realpath(ROOT / REFERENCE)
STACK_NAMES = [L["name"] for L in in_stack]


def ref_rel_of(p):
    """A check's reference as a path relative to the pipeline folder (or the absolute path outside it)."""
    r = os.path.realpath(p)
    return os.path.relpath(r, ROOT_REAL) if r.startswith(ROOT_REAL + os.sep) or r.startswith(
        os.path.dirname(ROOT_REAL) + os.sep) else r


def newest(paths):
    return max((q.stat().st_mtime for q in paths), default=0.0)


def png_inputs():
    return [q for L in in_stack for q in (HERE / L["files"]["png_dir"]).glob("[0-9][0-9][0-9][0-9].png")]


def mov_inputs():
    return [HERE / L["files"]["mov"]["path"] for L in in_stack if (HERE / L["files"]["mov"]["path"]).exists()]


def ref_inputs():
    d = Path(REF_REAL)
    return list(d.glob("[0-9][0-9][0-9][0-9].png")) if d.is_dir() else []


def check_reasons(sc_ref, sc_order, sc_frames, check_mtime, inputs):
    """Why a stack check is not current for this cut ([] = current). inputs: None where the files are not here."""
    why = []
    if sc_ref is None or os.path.realpath(ROOT / sc_ref) != REF_REAL:
        why.append(f"made against {sc_ref}, not this cut's {REFERENCE}")
    if sc_order != STACK_NAMES:
        why.append("made with another stack order (a layer was switched on or off since)")
    if sc_frames != NFRAMES:
        why.append(f"made on {sc_frames} frames, not all {NFRAMES}")
    if inputs is not None and check_mtime is not None and newest(inputs) > check_mtime:
        why.append("its inputs changed after it was made")
    return why


CHECKS = {"stack_check": ("stack_check.json", "the PNG layers stacked", png_inputs),
          "stack_check_mov_rgba64": ("stack_check_mov_rgba64.json", "the .mov clips decoded (rgba64) and stacked", mov_inputs),
          "stack_check_mov_rgba": ("stack_check_mov_rgba.json", "the .mov clips decoded (rgba) and stacked", mov_inputs)}
OLD = json.loads((HERE / "layers.json").read_text()) if (HERE / "layers.json").exists() else {}
have_pngs = all((HERE / L["files"]["png_dir"]).is_dir() for L in in_stack)
checks, check_status = {}, {}
for k, (fname, what, inputs) in CHECKS.items():
    pth = HERE / fname
    if pth.exists():
        sc = json.loads(pth.read_text())
        ref = ref_rel_of(sc.get("reference_resolved") or sc["reference"])
        frames = (sc.get("summary") or {}).get("frames")
        why = check_reasons(ref, sc.get("stack_order_bottom_to_top"), frames, pth.stat().st_mtime,
                            (inputs() + ref_inputs()) if have_pngs else None)
        block = {"what": f"{what} vs this cut's flattened frames ({REFERENCE})", "reference_rel": ref,
                 "stack_order_bottom_to_top": sc.get("stack_order_bottom_to_top"),
                 **{x: sc[x] for x in ("command", "source", "target", "summary") if x in sc}}
    elif k in OLD and OLD[k].get("reference_rel"):         # e.g. the repo copy: no check files, keep the copied block
        block = OLD[k]
        why = check_reasons(block["reference_rel"], block.get("stack_order_bottom_to_top"),
                            (block.get("summary") or {}).get("frames"), None, None)
    else:
        block, why = None, ["not run for this cut yet"]
    if block is not None and not why:
        checks[k] = block
    check_status[k] = "current" if not why else "OUT OF DATE: " + "; ".join(why)

tlc_p = HERE / "timeline" / "_timeline_check.json"
if tlc_p.exists():
    _t = json.loads(tlc_p.read_text())
    _why = []
    if _t.get("layers_signature") != layers_signature(ordered):
        _why.append("made from other layers or spans (" + (f"{len(_t['files'][0].get('track_order_bottom_to_top', []))} tracks"
                    if _t.get("files") else "?") + f"; the stack now has {len(STACK_NAMES)} layers)")
    if not all(f.get("ok") for f in _t.get("files", [])):
        _why.append("its own check did not pass")
    tl_status = "current" if not _why else "OUT OF DATE: " + "; ".join(_why)
else:
    tl_status = "not built yet"

# Smoke cut: is the flattened render's frames3d the stack of today's in-stack 3D layers? (the same test as
# build_deliverables.sh's "fresh" step: the stack order recorded by stack_smoke_3d.py, and no 3D layer PNG newer
# than that record). File times only; no PNG is read.
flat_status = "current"
if CUT == "smoke":
    _rec = ROOT / REF_3D_RECORD
    _order3d = [L["name"] for L in sorted((L for L in ordered if L["in_stack"] and L["kind"] == "3d"),
                                          key=lambda L: L["order"])]
    _why = []
    if not _rec.exists():
        _why.append(f"no {REF_3D_RECORD} (its frames3d was not made by render/stack_smoke_3d.py)")
    else:
        _j = json.loads(_rec.read_text())
        if _j.get("order") != _order3d:
            _why.append(f"stacked with {','.join(_j.get('order') or [])}, the stack now is {','.join(_order3d)}")
        _t = _rec.stat().st_mtime
        _newer = {n: sum(1 for q in (HERE / "png" / n).glob("[0-9][0-9][0-9][0-9].png") if q.stat().st_mtime > _t)
                  for n in _order3d}
        _newer = {n: k for n, k in _newer.items() if k}
        if _newer:
            _why.append("3D layer PNGs newer than its frames3d: " + ", ".join(f"{n} ({k})" for n, k in _newer.items()))
    if _why:
        flat_status = (f"OUT OF DATE: {REFERENCE.rsplit('/', 1)[0]} no longer shows the current 3D layers ("
                       + "; ".join(_why) + "); build_deliverables.sh --restack rebuilds it, then new stills are needed")

out = {
    "about": "Every visual element of the Aero F1 4:5 video as its own layer. Stack the in_stack layers "
             "bottom -> top in 'order' with Normal blending (straight-alpha 'over', 8-bit sRGB) to get the "
             "video. Alternates (in_stack false) are spare versions for editors, not part of the stack.",
    "canvas": [1080, 1350],
    "fps": FPS,
    "frames": NFRAMES,
    "duration_s": NFRAMES / FPS,
    "frame_numbering": "0-based video frame number; frame f starts at f/30 s",
    "format_png": "full-canvas 1080x1350 RGBA PNG, straight alpha, 8-bit sRGB, file name %04d.png = video "
                  "frame number; a layer has files only where it is visible (missing frame = transparent)",
    "format_mov": "one QuickTime .mov per layer: Apple ProRes 4444 with alpha, 30 fps, clip = the layer's span "
                  "(first to last visible frame). Encoded by ffmpeg prores_ks from 10-bit 4:4:4 YUV (yuva444p10le, "
                  "BT.709 matrix, limited range) with 16-bit alpha; ffprobe reports the decode format of ProRes "
                  "4444, yuva444p12le. Tagged BT.709 primaries, transfer and matrix; the QuickTime colour atom has "
                  "no range field, so the range is ProRes' standard limited range. Alpha is straight.",
    "blend": "normal",
    "paths_relative_to": {
        "files.*, text_card": "the folder holding this layers.json",
        "rerender.cwd, reference_frames": "the pipeline root (the folder holding render/, numbers/, edit/, layers/)",
    },
    "render_dir_used": rel_root(d2.get("render_dir")),
    "reference_frames": REFERENCE,
    "reference_frames_note": ("the merged smoke cut's flattened frames (render/final_text: frames3d = the stack of the "
                              "in-stack 3D layers, " + REF_3D_RECORD + "; frames = compose.py with numbers/text.json); "
                              "on the build machine only. layers/stack.py compares with them by default."
                              if CUT == "smoke" else
                              "the frames of the posted video, frozen (video_ref, next to the pipeline folder); on the "
                              "build machine only. layers/stack.py compares with them by default."),
    "download": "aero_f1_layers.zip (made by layers/make_zip.py, checked by layers/verify_zip.py) holds mov/, timeline/, "
                "text_cards/, this file, README_EDITING.md, edit/copy.json, edit/HOW_TO_EDIT_TEXT.md, edit/copy_status.md "
                "and the two MP4s. The PNG sequences (files.png_dir) are not in it; they are in the pipeline folder. "
                "For upload it is split into parts under 500 MB (layers/split_zip.py -> layers/upload_parts/, with "
                "JOIN.txt and SHA256SUMS).",
    "stack_order_bottom_to_top": STACK_NAMES,
    "switched_off": [L["name"] for L in offs],
    "switched_off_note": "layers listed with in_stack false and a 'switched_off' block: their element groups are off in "
                         "edit/copy.json 'groups'. They are not in the stack, the timelines or the zip.",
    "order_note": ORDER_NOTE,
    **({"cut": CUT, "cut_note": "Smoke cut: layer 05 is 05_smoke and the tracer legend (13_tracer_legend) is not drawn "
                    "(edit/copy.json groups.tracer_legend is off, so the layer is listed as switched off). 05_fluid "
                    "stays in png/ for going back (CUT in build_layers_json.py); layer 13 is rendered again when its "
                    "group is switched back on (python3 edit/apply_wording.py). This cut's flattened frames are "
                    + REFERENCE + "; its 3D frames are the stack of the in-stack 3D layers (render/stack_smoke_3d.py, "
                    "record " + REF_3D_RECORD + "). The stack checks below are copied in only while they are current "
                    "for these frames; package_status says what still needs rebuilding. (render/final_smoke/frames3d_stack.json "
                    "is the pre-merge smoke render with layer 06 and the old text: superseded, see SUPERSEDED.md.)"}
       if CUT == "smoke" else {"cut": CUT}),
    "package_status": {
        "clips_to_rebuild": None,                          # filled in below, from the new file
        **({"flattened_render": flat_status} if CUT == "smoke" else {}),
        "timelines": tl_status,
        **check_status,
        "how_to_rebuild": "./build_deliverables.sh in the pipeline folder (after approval): MP4s, clips, layers.json, "
                          "timelines, stack checks, README, zip and upload parts, in that order",
    },
    "wording_file": "edit/copy.json (pipeline root); after editing it run python3 edit/apply_wording.py; "
                    "see edit/HOW_TO_EDIT_TEXT.md",
    "layers": ordered,
    **checks,
}
(HERE / "layers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
cst = clip_status(HERE / "layers.json")                   # against the spans just written
out["package_status"]["clips_to_rebuild"] = cst["to_rebuild"]
(HERE / "layers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
print(f"layers.json: {len(in_stack)} in-stack layers, {len(alts)} alternates, {len(offs)} switched off")
for L in ordered:
    print(f"  {str(L['order']):>4} {L['name']:<26} {L['kind']} in_stack={L['in_stack']} "
          + ("SWITCHED OFF " if L.get("switched_off") else "")
          + (f"{L['span']['frames']} {L['span']['seconds']} " if L["span"] else "") + f"pngs={L['files']['png_count']}")
print("package status: clips to rebuild " + (",".join(cst["to_rebuild"]) or "none")
      + (f"; flattened render {flat_status}" if CUT == "smoke" else "") + f"; timelines {tl_status}; " + "; ".join(f"{k} {v}" for k, v in check_status.items()))
