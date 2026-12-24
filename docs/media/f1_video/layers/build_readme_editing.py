#!/usr/bin/env python3
"""Write README_EDITING.md from layers.json, mov/_mov_report.json, stack_check.json, timeline/_timeline_check.json
and the source files (line numbers are looked up, not typed).   python3 build_readme_editing.py"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
man = json.loads((HERE / "layers.json").read_text())
movs = {m["name"]: m for m in json.loads((HERE / "mov" / "_mov_report.json").read_text())["movs"]}
sc = (json.loads((HERE / "stack_check.json").read_text()) if (HERE / "stack_check.json").exists()
      else man["stack_check"])["summary"]                                       # the copy in layers.json
tlc = json.loads((HERE / "timeline" / "_timeline_check.json").read_text()) if (HERE / "timeline" / "_timeline_check.json").exists() else None
style = json.loads((ROOT / "numbers" / "style.json").read_text())
text = json.loads((ROOT / "numbers" / "text.json").read_text())
readout = json.loads((ROOT / "numbers" / "readout.json").read_text())
L3 = {L["name"]: L for L in json.loads((HERE / "layers_3d.json").read_text())["layers"]}
S3 = json.loads((HERE / "layers_3d.json").read_text()).get("stack_check", {})
scm = {}
for dec in ("rgba64", "rgba"):
    if (HERE / f"stack_check_mov_{dec}.json").exists():
        scm[dec] = json.loads((HERE / f"stack_check_mov_{dec}.json").read_text())["summary"]
    elif f"stack_check_mov_{dec}" in man:
        scm[dec] = man[f"stack_check_mov_{dec}"]["summary"]


def line(rel, pattern):
    for i, s in enumerate((ROOT / rel).read_text().splitlines(), 1):
        if re.search(pattern, s):
            return f"`{rel}:{i}`"
    raise SystemExit(f"pattern {pattern!r} not found in {rel}")


def mb(b):
    return f"{b / 1e6:,.1f} MB"


def secs(a, b):
    return f"{a:.2f}-{b:.2f}"


hr = next(L for L in man["layers"] if L["name"] == "10_b1_headline")["span"]["visible_runs"]
rows = []
for L in man["layers"]:
    sp = L["span"]
    runs = sp["visible_runs"]
    fr = ", ".join(f"{a}-{b}" for a, b in runs)
    se = ", ".join(secs(a, b) for a, b in sp["visible_runs_seconds"])
    m = movs.get(L["name"])
    rows.append(f"| {L['order'] if L['in_stack'] else '-'} | `{L['name']}` | {fr} | {se} | "
                f"{L['description'].replace('|', '/')} | {mb(m['bytes']) if m else '-'} |")
total_mov = sum(m["bytes"] for m in movs.values())
instack = [L for L in man["layers"] if L["in_stack"]]
pass_rows = "\n".join(
    f"| `{n}` | `node capture_layers.mjs {L3[n]['command'].split('capture_layers.mjs ')[1]}` | {L3[n]['seconds_per_frame']:.2f} s | "
    f"{L3[n]['files']} | {L3[n]['pass_wall_s'] / 60:.1f} min |" for n in L3)
sum_3d_min = sum(L3[n]["pass_wall_s"] for n in L3) / 60
alpha_worst = max(r["alpha_max_abs"] for m in movs.values() for r in m["roundtrip"])
pm_worst = max(r["premul_max"] for m in movs.values() for r in m["roundtrip"])
pm_mean_worst = max(r["premul_mean"] for m in movs.values() for r in m["roundtrip"])
r8 = sc["round8"]
sizes = style["sizes_px"]
enc = {m["name"]: m["encode_s"] for m in movs.values()}
big_enc = max(enc.values())

knobs = {
    "slow_fast": line("render/car.html", r"const SLOW = params.get\('slow'\)"),
    "width": line("render/car.html", r"uWidth: \{ value: Number\(params.get\('tw'\)"),
    "gain": line("render/car.html", r"uGain: \{ value: Number\(params.get\('tgain'\)"),
    "keep": line("render/car.html", r"^const KEEP_DEF"),
    "gaindef": line("render/car.html", r"^const GAIN_DEF"),
    "blend": line("render/car.html", r"params.get\('blend'\) === 'add'"),
    "trail_page": line("render/car.html", r"TR = tj.trail_frames"),
    "trail": line("assets/build_assets.py", r"^TRAIL = "),
    "dev": line("assets/build_assets.py", r"^DEV_EDGES = "),
    "stages": line("assets/build_assets.py", r"^STAGES = "),
    "orbit": line("render/car.html", r"^const ORBIT = "),
    "swing": line("render/car.html", r"^const SWING = "),
    "az0": line("render/car.html", r"^const AZ0 = "),
    "zoom": line("render/car.html", r"^const ZOOM = "),
    "azat": line("render/car.html", r"^function azAt"),
    "cpstops": line("render/car.html", r"^const CP_STOPS = "),
    "livery": line("render/car.html", r"^const LIVERY = "),
    "style_fn": line("numbers/compute_numbers.py", r"^def style_from_galaxy"),
    "style_colors": line("numbers/compute_numbers.py", r'"colors": \{"text": \[255, 255, 255\]'),
    "style_sizes": line("numbers/compute_numbers.py", r'"sizes_px": \{"headline"'),
    "style_write": line("numbers/compute_numbers.py", r'"style.json"\)\.write_text'),
    "compose_style": line("render/compose.py", r'^STROKE = int\(STYLE').rstrip("`") + "-" + line("render/compose.py", r'^BLACK = tuple\(STYLE').split(":")[-1],
    "scene_cols": line("render/compose.py", r'^def scene_colours'),
    "compose_font": line("render/compose.py", r'^FONT = STYLE'),
}

# text sizes per 2D layer, read from the files the renderer uses (not typed)
_spark = re.search(r"lsz2 = (\d+)", (ROOT / "render" / "compose.py").read_text())
SPARK_PX = int(_spark.group(1)) if _spark else None
ELS = {e["id"]: e for e in text["elements"]}
ROL = readout["layout_suggestion"]


def sizes_of(L):
    got = {}
    for i in L.get("element_ids", []):
        ids = [k for k in ELS if k == i or (i.endswith("*") and k.startswith(i[:-1]))]
        for k in ids:
            got.setdefault(ELS[k]["size_px"], []).append(k)
    if L["name"] == "17_b4_readout":
        got.setdefault(ROL["line_text"]["size_px"] if isinstance(ROL["line_text"], dict) else ROL["line_text"], []).append("readout line and step")
        got.setdefault(ROL["note_text"]["size_px"] if isinstance(ROL["note_text"], dict) else ROL["note_text"], []).append("note")
    if L["name"] == "18_b4_sparkline" and SPARK_PX:
        got.setdefault(SPARK_PX, []).append("label")
    return got


def short(ids):
    out = []
    for k in ids:
        k = k.split(".", 1)[1] if k.count(".") and not k.startswith(("readout", "note", "label")) else k
        out.append(k)
    seen = []
    for k in out:
        k2 = "bar labels" if k.startswith("bar_label.") else k
        if k2 not in seen:
            seen.append(k2)
    return ", ".join(seen)


size_rows = []
for L in man["layers"]:
    if L["kind"] != "2d":
        continue
    g = sizes_of(L)
    if g:
        size_rows.append(f"| `{L['name']}` | " + "; ".join(f"{px} px ({short(ids)})" for px, ids in sorted(g.items(), reverse=True)) + " |")
    else:
        size_rows.append(f"| `{L['name']}` | no text |")
track_no = {L["name"]: i + 1 for i, L in enumerate(instack)}
first_text = min((L for L in instack if L["kind"] == "2d"), key=lambda L: L["order"])["name"]
last_text = max((L for L in instack if L["kind"] == "2d"), key=lambda L: L["order"])["name"]
ins = text["inset"]["frames"]
s3 = S3 if S3 else {}

tl_lines = ""
if tlc:
    for f in tlc["files"]:
        tl_lines += (f"- `timeline/{f['file']}`: read back with OTIO's `{f['adapter']}` adapter: {f['video_tracks']} video "
                     f"tracks bottom to top in stacking order, {f['clips']} clips, {f['duration_frames']} frames, "
                     f"every clip's in/out and position as in layers.json, every media path resolves: "
                     f"{'yes' if f['ok'] else 'NO: ' + '; '.join(f['problems'][:3])}."
                     + (" The adapter's reader (otio-fcpx-xml-adapter 1.0.0) returns the lanes sorted as text "
                        "(1, 10, 11, ..., 2), so the tracks were re-sorted by lane number for this check; the file "
                        "itself was also checked directly: lanes 1-22 above the background clip in stacking order."
                        if f.get("note") else "") + "\n")

ti_dir = ROOT / "render" / "text_inputs"
ti_src = json.loads((ti_dir / "source.json").read_text())["render_dir"] if (ti_dir / "source.json").exists() else "-"
ti_kb = round(sum(f.stat().st_size for f in ti_dir.rglob("*") if f.is_file()) / 1e3) if ti_dir.is_dir() else "-"
aw_line = ""
if (HERE / "logs" / "apply_wording_test.json").exists():
    awt = json.loads((HERE / "logs" / "apply_wording_test.json").read_text())
    aw_line = (f" Measured on a copy of the pipeline: an edit of {awt['edit']} re-rendered "
               f"{len(awt['rerendered'])} layers ({', '.join(awt['rerendered'])}) in {awt['seconds_without_mov']:.0f} s "
               f"without the clips; with the clips {awt['seconds_with_mov']:.0f} s.")
abs_line = ""
if (HERE / "logs" / "make_absolute_test.json").exists():
    mat = json.loads((HERE / "logs" / "make_absolute_test.json").read_text())
    abs_line = (f"`timeline/make_absolute.py` was run on an unzipped copy of the download here: "
                + "; ".join(f"`{f['file']}` {f['paths']} paths, all absolute and pointing at existing clips: "
                            f"{'yes' if f['ok'] else 'NO'}" for f in mat["files"])
                + ". The rewritten files were not imported into an editor.\n")

mov_check_line = ""
if "rgba64" in scm:
    m = scm["rgba64"]["round8"]
    mov_check_line = (f"- The same check on the .mov clips themselves (all {m['frames']} frames decoded with ffmpeg at 16 bits and stacked): "
                      f"worst frame mean {max(m['max_mean_per_channel']):.3f} levels, 99.9% within "
                      f"{max(m['max_p999_per_channel'])} levels, failing frames {len(m['frames_failing'])} of {m['frames']}"
                      + (f" (ffmpeg's own 8-bit decode: mean {max(scm['rgba']['round8']['max_mean_per_channel']):.3f}, "
                         f"99.9% within {max(scm['rgba']['round8']['max_p999_per_channel'])}, failing "
                         f"{len(scm['rgba']['round8']['frames_failing'])})" if "rgba" in scm else "") + ".\n")

md = f"""# Aero F1 video: editable layers

The 23 s LinkedIn video (1080 x 1350, 30 fps, 690 frames) split into its visual elements. Each element
is its own layer: the road, the shadow, the car, the arrow, the air (fluid), the underside inset and
every block of text. Stack the layers in order with the Normal blend mode and you get the video back.

- **{len(instack)} layers** make the video, plus **2 alternates** (other car looks) that are not in the stack.
- Every layer is full-frame (1080 x 1350) with a transparent background, so it lines up when placed
  at 0,0 with no scaling. Alpha is **straight** (not premultiplied).
- Checked: the layers stacked in order reproduce every frame of the finished video. Worst frame: mean
  difference {max(r8['max_mean_per_channel']):.3f} of 255 levels; 99.9% of pixels within
  {max(r8['max_p999_per_channel'])} levels; failing frames {len(r8['frames_failing'])} of {r8['frames']}.
  A few hundred pixels per frame on the car's outline differ by more, up to {max(r8['max_abs_per_channel'])} levels at single
  pixels, where streaks pass behind the car's anti-aliased edge (see "Known limits").
{mov_check_line}
## What is in the download

| item | what it is |
|---|---|
| `mov/<NN_name>.mov` | one clip per layer: Apple ProRes 4444 with alpha, 30 fps, BT.709 ({len(movs)} files, {total_mov / 1e9:.2f} GB) |
| `timeline/aero_f1_premiere.xml` | the stacked timeline as Final Cut Pro 7 XML: import into **Premiere Pro** (also DaVinci Resolve) |
| `timeline/aero_f1.fcpxml` | the same timeline as FCPXML: **Final Cut Pro**, **DaVinci Resolve** |
| `timeline/aero_f1.otio` | the same timeline as OpenTimelineIO (for scripts and other tools) |
| `text_cards/<NN_name>.png` | each text layer as one still, fully on and settled, in place on the canvas; `_guide_margins.png` shows the safe margins and bands |
| `timeline/make_absolute.py` | writes copies of the three timeline files with absolute paths to the clips, for apps that do not find them by the relative path (Python 3, no install) |
| `layers.json` | the layer list for scripts: order, span, files, re-render command |
| `edit/copy.json` | every on-screen word, in one file (for re-rendering text, see below) |
| `edit/HOW_TO_EDIT_TEXT.md`, `edit/copy_status.md` | how to change the wording, and what every copy.json entry shows now (layer, frames, size) |
| `aero_f1_4x5.mp4` | the finished video (H.264, as posted) |
| `aero_f1_4x5_no_text.mp4` | the video without any text: the 3D layers only, same encoder settings |

Keep `mov/` and `timeline/` next to each other: the timeline files point at the clips by the relative
path `../mov/<name>.mov`. If an app shows the clips as offline or missing, run
`python3 timeline/make_absolute.py` once (it writes `aero_f1_premiere_absolute.xml`, `aero_f1_absolute.fcpxml`
and `aero_f1_absolute.otio` with full paths) and import those instead, or relink as described below.

## The layers (bottom to top)

Each clip starts at the layer's first frame and ends at its last; place it at the "seconds" start.
Frames run 0-689; seconds are start-end (the end is where the clip stops).

| order | layer | frames | seconds | what it shows | .mov |
|---|---|---|---|---|---|
{chr(10).join(rows)}

- `10_b1_headline` is on screen twice: at the start (frames {hr[0][0]}-{hr[0][1]}) and on the last {hr[1][1] - hr[1][0] + 1} frames, where it
  fades back in so the video loops cleanly. Its clip runs the whole video and is transparent in between;
  the timeline files cut it into two clips on one track. Delete the second clip if the video will not loop.
- The text cards fade in and out over 4 frames and the words rise into place; that animation is inside
  the clips.

## Import

All blend modes are **Normal**. If an app asks how to read the alpha, choose **Straight** (After Effects:
"Straight - Unmatted"; Premiere: Modify > Interpret Footage, straight alpha, if it is not already). Set the sequence/project to
1080 x 1350, square pixels, 30 fps before importing if the app does not do it from the file.

**Premiere Pro.** File > Import > `timeline/aero_f1_premiere.xml`. It makes a sequence named `aero_f1`
with one video track per layer: `01_background_road` on V1 up to `{last_text}` on V{track_no[last_text]}; the text layers
are V{track_no[first_text]}-V{track_no[last_text]} (`{first_text}` is V{track_no[first_text]}). If the clips show as offline, select them,
right-click > Link Media, browse to the `mov` folder and pick the first one; Premiere finds the rest. Or run
`timeline/make_absolute.py` and import `aero_f1_premiere_absolute.xml`.

**DaVinci Resolve.** File > Import > Timeline > `timeline/aero_f1.fcpxml` (or the Premiere XML). Let the
import dialog set the project settings from the timeline, or set 1080 x 1350 at 30 fps in Project Settings
first. If clips are offline, use Relink Media and point it at the `mov` folder.

**Final Cut Pro.** File > Import > XML > `timeline/aero_f1.fcpxml`. The background layer is the primary
storyline and the other layers are connected clips above it, in order. If the clips come in missing, select
them and use File > Relink Files, pointing it at the `mov` folder, or run `timeline/make_absolute.py` first and
import `aero_f1_absolute.fcpxml`.

**After Effects.** No timeline import from these files. Either import the XML into Premiere and copy the
clips into an AE composition, or: New Composition 1080 x 1350, 30 fps, 23 s; import the clips from `mov/`;
drag them in so `01_background_road` is the bottom layer and `26_b7_end_card` the top; move each layer's
in-point to its start frame from the table.

**CapCut desktop.** No XML import. Add the clips one by one as overlay tracks, bottom to top in the table's
order, each at its start time, all at 100% scale and centred. Alpha in ProRes 4444 was not tested in
CapCut here. If a clip shows a black background instead of transparency, use the PNG sequences
(`layers/png/<NN_name>/%04d.png`, file number = video frame): they are not in this download and exist only
in the pipeline folder while it is kept, or can be re-rendered with the commands below.

**Checks done here** (not in the apps themselves, which were not available): each .mov was read back with
ffprobe (codec ProRes 4444, pix_fmt with alpha, {len(movs)} files, frame counts equal to the spans, 30 fps), and
3 frames of every clip were decoded back to RGBA and compared with the source PNGs: alpha exact
(max error {alpha_worst}), colour over black within {pm_worst:.0f} levels (mean at most {pm_mean_worst:.3f}).
{tl_lines}{abs_line}
## Common changes in the editor

- **Move or restyle a text block.** Select its clip (Premiere tracks V{track_no[first_text]}-V{track_no[last_text]}, named after the layer)
  and use Position/Scale; every text layer is full-frame, so the anchor is the canvas centre. To retime a
  card, slide its clip (its 4-frame fades come with it).
- **Recolour text.** The letters are white with a {style['stroke']['text_px']} px black outline baked into the same layer. A Fill or
  Tint effect recolours the outline too (the text loses its outline); to change only the white letters, use a
  colour-replace effect (Premiere: Change to Color, white to the new colour; After Effects: Change to Color or
  a Luma Key on a duplicate), or change the colour in code (below).
- **Type new words in the editor.** Hide the layer and use the text tool: Inter Bold, white, a {style['stroke']['text_px']} px black
  outline, at the sizes below (read from `numbers/text.json`, `numbers/readout.json` and `render/compose.py`).
  The text card of the layer shows where it sat. For an exact match, change the words in `edit/copy.json`
  instead (next section).

| layer | text sizes |
|---|---|
{chr(10).join(size_rows)}

- **Recolour, dim or hide the fluid.** Everything is on `05_fluid`: hide it to remove the air streaks, lower
  its opacity to dim them, or add Hue/Saturation, Tint or a colour-change effect to recolour them. It sits
  above the car because streaks passing in front of the car are drawn over it; streaks behind the car are
  already cut out. The colour legend for the streaks is the separate text layer `13_tracer_legend`: give it
  the same colour change, or hide it, so the legend still matches.
- **Swap the car look.** Hide `03_car` and put `mov/alt_car_gloss.mov` (glossy all the time) or
  `mov/alt_car_cp.mov` (pressure colours all the time) on its track, starting at 0. The alternates are not in
  the timeline files. The pressure legend (`23_b5_cp_legend`) and the underside inset (`06_inset_underside`,
  always pressure colours) belong to the pressure part; hide them too if you drop it.
- **Remove the arrow.** Hide `04_arrow` and its word label `12_b2_air_label`.
- **Remove or soften the shadow.** Hide or lower the opacity of `02_road_shadow`.
- **Change the background.** `01_background_road` is opaque (background colour and road together). Put a
  colour correction on it, or replace it; the car, shadow and fluid layers are transparent around the car.
  The underside inset `06_inset_underside` is opaque inside its panel on every frame, also while it fades in
  (frames {ins['fade_in'][0]}-{ins['fade_in'][1]}) and out ({ins['fade_out'][0]}-{ins['fade_out'][1]}): the fade is a colour change from the
  original background colour. Over a new background, fade the inset clip with its Opacity instead (and
  recolour its panel if needed).

## Change things in code instead

The pipeline folder (the folder holding `render/`, `numbers/`, `edit/`, `assets/` and `layers/`; the durable
copy is `docs/media/f1_video/` in the Aero repo) is not in this download. Commands below start in that folder.
The 2D layers follow `render/text_inputs/` (arrow and inset positions per frame, the car mask on the Air-label
frames, the legend colours; {ti_kb} kB), made from the 3D render `{ti_src}` by
`render/make_text_inputs.py`; so text re-renders need neither the 3D frames nor Chromium.

### Wording (no 3D re-render)

1. Edit `edit/copy.json`. Never type a number: write `{{key}}` and it is filled from `numbers/numbers.json`
   (for example `{{re}}`, `{{cl}}`). Words inside numbers (units such as "million", "km/h", the words
   "lift"/"downforce") are entries `unit.*` and `word.*`.
2. `python3 edit/apply_wording.py`: fills the templates (`compute_numbers.py --wording-only`, which keeps every
   number and style.json), checks the layout and stops with the FAIL lines if a box leaves its band or overlaps
   another, then finds the layers whose content changed and re-renders only those PNG sequences, their text
   cards, their .mov clips, `layers.json` and this README. `--dry-run` shows what would change; `--no-mov`
   skips the clips.{aw_line} The largest text clip (headline) took {enc['10_b1_headline']:.0f} s to encode.
3. `edit/copy_status.md` then lists what every entry shows (layer, frames, size). The timeline files stay valid:
   wording does not change the spans (apply_wording.py warns if one did).
4. Optional: `(cd layers && python3 make_zip.py)` for a new download, and `python3 stack.py` to re-check the
   stack (it compares with the posted video, so changed words show up as differences on their frames).

### Text colours and sizes

- `compose.py` reads the text colour, stroke colour and width, and the margin from `numbers/style.json`
  ({knobs['compose_style']}, font {knobs['compose_font']}); `compute_numbers.py` lays the text out with the
  sizes in the same file. Edit style.json and run `python3 edit/apply_wording.py`: it keeps style.json
  (wording-only mode), re-measures the boxes and re-renders the layers that changed. A full
  `compute_numbers.py` run (without `--wording-only`) rebuilds style.json from the galaxy style
  ({knobs['style_write']}); for a change that survives that, edit `style_from_galaxy` ({knobs['style_fn']}),
  colours at {knobs['style_colors']}, sizes at {knobs['style_sizes']}.
- Car pressure colours (car and inset): {knobs['cpstops']} (`CP_STOPS`); car paint {knobs['livery']} (`?livery=`).
  These are 3D: re-render `03_car`, the alternates and `06_inset_underside`. The pressure legend
  (`23_b5_cp_legend`) takes its colours from `scene_info.json` ({knobs['scene_cols']}), so it also needs a new
  `capture.mjs` render folder made with the changed page, then `(cd render && python3 make_text_inputs.py <new render>)`
  and the legend re-rendered from `text_inputs`.

### Fluid look (3D: re-render `05_fluid`)

Most knobs are URL parameters of `render/car.html`, passed with `--query`:

| what | where | URL parameter |
|---|---|---|
| slow / fast streak colours (default ff8a4c / 5fd8ff) | {knobs['slow_fast']} | `slow=RRGGBB&fast=RRGGBB` |
| streak width in px (default 1.4) | {knobs['width']} | `tw=` |
| overall brightness (default 0.55) | {knobs['gain']} | `tgain=` |
| share of paths drawn per group | {knobs['keep']} (`KEEP_DEF`) | `keep=a,b,...` |
| brightness per group | {knobs['gaindef']} (`GAIN_DEF`) | - |
| additive instead of "over" blending | {knobs['blend']} | `blend=add` |
| trail length (40 frames) | {knobs['trail']} (`TRAIL`), read by the page at {knobs['trail_page']} | - (baked into the assets) |
| which air is visible (disturbance rule) | {knobs['dev']} (`DEV_EDGES`, env `AERO_DEV_EDGES`) | - (baked into the assets) |

- Re-render the layer: `(cd render && node capture_layers.mjs fluid span --query 'tw=2&slow=ff6a3c')`,
  about {L3['05_fluid']['seconds_per_frame']:.2f} s per frame ({L3['05_fluid']['pass_wall_s'] / 60:.0f} min for 690 frames measured),
  then `(cd layers && python3 make_movs.py --only 05_fluid)` ({enc['05_fluid']:.0f} s measured).
- Trail length and the visibility rule are in the assets: `(cd assets && python3 build_assets.py tracers scene)`
  (stages at {knobs['stages']}; needs the run's `mean_fields.npz`), then `(cd numbers && python3 compute_numbers.py)`
  (the tracer legend's end speeds come from `assets/tracers.json`), then re-render `05_fluid`, `13_tracer_legend`
  and a new `<render>` folder (next point).
- The tracer legend (`13_tracer_legend`) takes its colours from `scene_info.json`. After changing
  `slow`/`fast`, make a new render folder with the same query, `(cd render && node capture.mjs <new render> all
  --query 'slow=...&fast=...')` (about 11 min), `python3 make_text_inputs.py <new render>`, and re-render layer 13
  with `python3 compose.py text_inputs all --layers ../layers/png --only 13_tracer_legend`.

### Camera (3D: re-render everything)

- Path: {knobs['orbit']} `ORBIT`, default `swing` (a pendulum swing that is at rest on the hero view at the
  start and end); `?orbit=full` makes a full 360 degree orbit. Swing amplitude {knobs['swing']} (`?swing=`,
  degrees), start azimuth and elevation {knobs['az0']} (`?az0=`, `?el0=`), zoom {knobs['zoom']} (`?zoom=`),
  the azimuth formula {knobs['azat']}.
- A camera change moves the car, shadow, fluid, arrow and inset, and the text that follows them (the Air
  label and the inset outline). Re-render with the same `--query` on every command:
  `node capture.mjs <new render> all --query 'orbit=full'` (frames3d, masks, meta; about 11 min), then each
  3D layer `node capture_layers.mjs <pass> span --query 'orbit=full'` (table below; all 8 passes took
  {sum_3d_min:.0f} min), then `python3 make_text_inputs.py <new render>` and
  `python3 compose.py text_inputs all --layers ../layers/png` (245 s),
  `python3 compose.py <new render> all --layout-only` and `python3 check_layout.py <new render>` (must print
  PASS), then `(cd layers && python3 make_movs.py)`. `render_layers_3d.sh` does not pass `--query`; run the
  passes by hand for a camera change.
- The review chose the swing because the full orbit makes the flow run right to left for part of the
  video, while text is on screen, and changes every approved framing.

### Re-render one layer

| layer | command (in `render/`) | s per frame | frames | pass time |
|---|---|---|---|---|
{pass_rows}

Measured on 4 shared CPU cores (SwiftShader, one Chromium page per pass; page load of about 13 s not
included). 2D layers: `python3 compose.py text_inputs all --layers ../layers/png --only <NN_name>`, 9-11 s each.
After any re-render: `(cd layers && python3 make_movs.py --only <NN_name>)` for its .mov (largest: {big_enc:.0f} s),
`python3 build_layers_json.py` and `python3 build_readme_editing.py` (file sizes and counts), and if a span
changed `<python with opentimelineio> make_timeline.py` for the timeline files; then `python3 stack.py` to
re-check the stack ({sc['wall_s']:.0f} s with {sc['workers']} workers), `python3 stack.py --source mov` to check
the clips themselves, and `python3 make_zip.py` for a new download.

## Known limits

- Where an air streak passes behind the car's anti-aliased outline, the GPU mixes both inside one pixel.
  Two separate layers cannot hold that, so a few hundred outline pixels per frame come out slightly darker
  when stacked (single pixels up to {s3.get('car_edge_with_fluid_max', max(r8['max_abs_per_channel']))} levels; without a streak there the outline is within
  {s3.get('car_edge_no_fluid_max', '-')} levels). It was left as is: baking the error into the car or fluid layer would draw a visible
  outline when either is moved or hidden on its own, and the flattened `aero_f1_4x5.mp4` is the exact frame.
- Away from the car's outline, {s3.get('off_car_edge_px_gt4_total', '-')} pixels in all {s3.get('frames', '-')} frames together differ by more than 4 levels
  (at most {s3.get('off_car_edge_max_abs', '-')} levels). The fluid layer is accumulated in 16-bit float, so its faint streak tails
  keep their own colour; the video itself was drawn in 8 bits.
- Frame 341: the readout's one-frame size pulse reaches 5 px under the start of the sparkline. Stacked it
  is exact; if you move the sparkline layer, those readout pixels show.
- The .mov clips are BT.709 (as editors expect for HD video). The two MP4s use the original encode
  settings (`render/encode.sh`), which write no colour tags.
"""
(HERE / "README_EDITING.md").write_text(md)
print("README_EDITING.md", len(md.splitlines()), "lines")
