#!/usr/bin/env python3
"""Merge layers_3d.json and layers_2d.json into layers.json (the one manifest editors and scripts use).

    python3 build_layers_json.py            # writes layers.json next to this file

Paths inside layers.json are RELATIVE: layer paths (png/, mov/, text_cards/) to the folder holding
layers.json, re-render commands to the pipeline root (the folder holding render/, numbers/, layers/).
If mov/_mov_report.json exists (written by make_movs.py) its measured sizes are copied in.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FPS = 30
NFRAMES = 690

d3 = json.loads((HERE / "layers_3d.json").read_text())
d2 = json.loads((HERE / "layers_2d.json").read_text())
mov_report = {}
if (HERE / "mov" / "_mov_report.json").exists():
    mov_report = {m["name"]: m for m in json.loads((HERE / "mov" / "_mov_report.json").read_text())["movs"]}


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
INF = TEXT["inset"]["frames"]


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

layers = []
for L in d3["layers"]:
    name = L["name"]
    runs = [L["span"]]
    page_layer = L["page_layer"]
    pass_name = {"road_full": "road_shadow"}.get(page_layer, page_layer)
    layers.append({
        "order": L["order"],
        "name": name,
        "kind": "3d",
        "in_stack": bool(L["in_stack"]),
        **({"swap_for": "03_car"} if not L["in_stack"] else {}),
        "span": span_block(runs),
        "blend": "normal",
        "alpha": "straight (un-premultiplied)",
        "description": PLAIN_3D[name],
        "technical": L["contents"],
        "method": L["method"],
        "files": files_block(name, runs),
        "rerender": {
            "cwd": "render",
            "command": f"node capture_layers.mjs {pass_name} span",
            "measured_s_per_frame": L.get("seconds_per_frame"),
            "measured_pass_wall_s": L.get("pass_wall_s"),
            "note": "Renders this layer only, in headless Chromium (SwiftShader), into layers/png/"
                    f"{name}/. Needs assets/ (car, tracers, road shadow) and numbers/text.json. Then re-run "
                    "layers/make_movs.py --only " + name + " for the .mov.",
        },
    })

for L in d2["layers"]:
    name = L["name"]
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
    "11_b2_caption": "Beat-2 caption and the real-F1-car comparison line (top band).",
    "12_b2_air_label": "The word label next to the 3D inflow arrow (follows the arrow).",
    "13_tracer_legend": "Tracer colour legend (slow -> fast air): words, end speeds and the gradient bar.",
    "14_b3_equation": "Beat-3 context line and the lattice Boltzmann (BGK) equation.",
    "15_b3_method": "Beat-3 method lines.",
    "16_b4_caption": "Beat-4 caption (grid size, steps, run time).",
    "17_b4_readout": "Beat-4 live force readout (Cd and Cl counting, step counter, note under it).",
    "18_b4_sparkline": "Beat-4 small Cl history graph and its label.",
    "19_b4_progress": "Beat-4 progress bar (no words).",
    "20_re_tag": "Small persistent Reynolds-number tag, beat 3 to beat 6.",
    "21_b5_claims": "Beat-5 title and the two claims (top band).",
    "22_b5_inset_frame_label": "Thin outline around the underside inset and its label (the inset picture itself "
                               "is 3D layer 06_inset_underside).",
    "23_b5_cp_legend": "Beat-5 vertical pressure-colour legend (words only) and its colour bar.",
    "24_b5_bars": "Beat-5 lift-by-part bar chart: title, axis words, row labels, white bars, whole-car value.",
    "25_b6_sphere": "Beat-6 sphere validation card.",
    "26_b7_end_card": "Beat-7 end card (title and subtitle).",
}


def describe_2d(L):
    shown = [words(e) for e in L["element_ids"] if e in ELS and ELS[e].get("text")]
    d = ROLE_2D[L["name"]]
    if shown:
        d += " Shows: " + " | ".join(f"'{w}'" for w in shown) + "."
    return d


for L in layers:
    if L["kind"] == "2d":
        L["description"] = describe_2d(L)

in_stack = sorted([L for L in layers if L["in_stack"]], key=lambda L: L["order"])
alts = [L for L in layers if not L["in_stack"]]
ordered = in_stack + alts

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
        "rerender.cwd": "the pipeline root (the folder holding render/, numbers/, edit/, layers/)",
    },
    "render_dir_used": rel_root(d2.get("render_dir")),
    "reference_frames": "/tmp/claude-0/s/085857966881/scratchpad/video_ref/render/final_v3/frames "
                        "(the frames of the posted video, frozen; on the build machine only)",
    "download": "aero_f1_layers.zip (made by layers/make_zip.py) holds mov/, timeline/, text_cards/, this file, "
                "README_EDITING.md, edit/copy.json, edit/HOW_TO_EDIT_TEXT.md, edit/copy_status.md and the two "
                "MP4s. The PNG sequences (files.png_dir) are not in it; they are in the pipeline folder.",
    "stack_order_bottom_to_top": [L["name"] for L in in_stack],
    "order_note": d3["order_note"],
    "wording_file": "edit/copy.json (pipeline root); after editing it run python3 edit/apply_wording.py; "
                    "see edit/HOW_TO_EDIT_TEXT.md",
    "layers": ordered,
}
OLD = json.loads((HERE / "layers.json").read_text()) if (HERE / "layers.json").exists() else {}
for k in ("stack_check", "stack_check_mov_rgba64", "stack_check_mov_rgba"):   # kept when the check file is not here
    if k in OLD:
        out[k] = OLD[k]
if (HERE / "stack_check.json").exists():
    sc = json.loads((HERE / "stack_check.json").read_text())
    out["stack_check"] = {k: sc[k] for k in ("command", "target", "summary") if k in sc}
    out["stack_check"]["what"] = "the PNG layers stacked vs the posted video's frames"
for dec in ("rgba64", "rgba"):
    pth = HERE / f"stack_check_mov_{dec}.json"
    if pth.exists():
        sc = json.loads(pth.read_text())
        out[f"stack_check_mov_{dec}"] = {"what": f"the .mov clips decoded ({dec}) and stacked vs the posted video's frames",
                                         **{k: sc[k] for k in ("command", "source", "summary") if k in sc}}
(HERE / "layers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
print(f"layers.json: {len(in_stack)} in-stack layers, {len(alts)} alternates")
for L in ordered:
    print(f"  {str(L['order']):>4} {L['name']:<26} {L['kind']} in_stack={L['in_stack']} "
          f"{L['span']['frames']} {L['span']['seconds']} pngs={L['files']['png_count']}")
