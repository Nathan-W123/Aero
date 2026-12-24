# Aero F1 video: editable layers

The 23 s LinkedIn video (1080 x 1350, 30 fps, 690 frames) split into its visual elements. Each element
is its own layer: the road, the shadow, the car, the arrow, the air (fluid), the underside inset and
every block of text. Stack the layers in order with the Normal blend mode and you get the video back.

- **23 layers** make the video, plus **2 alternates** (other car looks) that are not in the stack.
- Every layer is full-frame (1080 x 1350) with a transparent background, so it lines up when placed
  at 0,0 with no scaling. Alpha is **straight** (not premultiplied).
- Checked: the layers stacked in order reproduce every frame of the finished video. Worst frame: mean
  difference 0.059 of 255 levels; 99.9% of pixels within
  2 levels; failing frames 0 of 690.
  A few hundred pixels per frame on the car's outline differ by more, up to 49 levels at single
  pixels, where streaks pass behind the car's anti-aliased edge (see "Known limits").
- The same check on the .mov clips themselves (all 690 frames decoded with ffmpeg at 16 bits and stacked): worst frame mean 0.154 levels, 99.9% within 2 levels, failing frames 0 of 690 (ffmpeg's own 8-bit decode: mean 0.115, 99.9% within 2, failing 0).

## What is in the download

| item | what it is |
|---|---|
| `mov/<NN_name>.mov` | one clip per layer: Apple ProRes 4444 with alpha, 30 fps, BT.709 (25 files, 1.81 GB) |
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
| 1 | `01_background_road` | 0-689 | 0.00-23.00 | The dark background and the rolling road (belt with its lit pool, seams and grain). Opaque. No car, no shadow. | 258.3 MB |
| 2 | `02_road_shadow` | 0-689 | 0.00-23.00 | The car's soft contact shadow on the road, as black with transparency. Lower its opacity to lighten the shadow, hide it to remove it. | 157.3 MB |
| 3 | `03_car` | 0-689 | 0.00-23.00 | The car exactly as in the video: glossy black, turning into the pressure colours (blue = suction, orange/yellow = pressure) over frames 408-420 and back over 540-552. | 161.4 MB |
| 4 | `04_arrow` | 86-175 | 2.87-5.87 | The white 3D inflow arrow above the nose in beat 2 (its word label is the separate text layer 12_b2_air_label). | 3.2 MB |
| 5 | `05_fluid` | 0-689 | 0.00-23.00 | The flow tracers (the moving air streaks), already cut out where the car hides them. Sits ABOVE the car layer because the streaks in front of the car are drawn over it. | 674.3 MB |
| 6 | `06_inset_underside` | 416-483 | 13.87-16.13 | The beat-5 view from below: the 726 x 210 px panel at x 64, y 1004 with the car seen from underneath in pressure colours, including the panel's dark background. Opaque inside the panel on every frame, also while it fades in (frames 416-419) and out (480-483): the fade is baked in as a colour change from the background colour of layer 01, so it only looks right over that background. If you change or recolour the background, fade this clip with its Opacity instead. | 8.3 MB |
| 10 | `10_b1_headline` | 0-85, 686-689 | 0.00-2.87, 22.87-23.00 | Opening headline (top band). Also on the last 4 frames, where it fades back in for the loop. Shows: 'I built a wind tunnel / from scratch and put / an F1 car in it.'. | 25.2 MB |
| 11 | `11_b2_caption` | 86-175 | 2.87-5.87 | Beat-2 caption and the real-F1-car comparison line (top band). Shows: 'Air and road at the same speed / Re 2,750 on the car’s 5.5 m length' / 'A real F1 car at 200–300 km/h in 20 °C air: / Re 20–30 million'. | 14.8 MB |
| 12 | `12_b2_air_label` | 86-175 | 2.87-5.87 | The word label next to the 3D inflow arrow (follows the arrow). Shows: 'Air'. | 2.4 MB |
| 13 | `13_tracer_legend` | 86-265 | 2.87-8.87 | Tracer colour legend (slow -> fast air): words, end speeds and the gradient bar. Shows: 'slower ← free stream → faster' / '0.15×' / '1.2×'. | 11.8 MB |
| 14 | `14_b3_equation` | 176-265 | 5.87-8.87 | Beat-3 context line and the lattice Boltzmann (BGK) equation. Shows: 'Every cell, every step (BGK form, 19 velocities cᵢ):' / 'fᵢ(x + cᵢΔt, t + Δt) / = fᵢ(x, t) − (1/τ) [fᵢ(x, t) − fᵢ^{eq}(x, t)]'. | 13.5 MB |
| 15 | `15_b3_method` | 176-265 | 5.87-8.87 | Beat-3 method lines. Shows: 'No Navier–Stokes solver. / Just particle distributions streaming / and colliding on a lattice.'. | 11.5 MB |
| 16 | `16_b4_caption` | 266-415 | 8.87-13.87 | Beat-4 caption (grid size, steps, run time). Shows: '3.9 million cells · 12,000 steps / 86 minutes on 4 CPU cores'. | 14.5 MB |
| 17 | `17_b4_readout` | 266-415 | 8.87-13.87 | Beat-4 live force readout (Cd and Cl counting, step counter, note under it). | 15.5 MB |
| 18 | `18_b4_sparkline` | 266-415 | 8.87-13.87 | Beat-4 small Cl history graph and its label. | 5.5 MB |
| 19 | `19_b4_progress` | 266-415 | 8.87-13.87 | Beat-4 progress bar (no words). | 3.9 MB |
| 20 | `20_re_tag` | 176-615 | 5.87-20.53 | Small persistent Reynolds-number tag, beat 3 to beat 6. Shows: 'Re 2,750'. | 14.6 MB |
| 21 | `21_b5_claims` | 416-547 | 13.87-18.27 | Beat-5 title and the two claims (top band). Shows: 'Pressure on the car vs the air around it' / 'No ground-effect suction.' / 'The wings make no net downforce.'. | 20.5 MB |
| 22 | `22_b5_inset_frame_label` | 416-483 | 13.87-16.13 | Thin outline around the underside inset and its label (the inset picture itself is 3D layer 06_inset_underside). Shows: 'From below'. | 3.0 MB |
| 23 | `23_b5_cp_legend` | 416-547 | 13.87-18.27 | Beat-5 vertical pressure-colour legend (words only) and its colour bar. Shows: 'pressure' / 'suction'. | 5.9 MB |
| 24 | `24_b5_bars` | 484-551 | 16.13-18.40 | Beat-5 lift-by-part bar chart: title, axis words, row labels, white bars, whole-car value. Shows: 'Lift by part' / '← downforce' / 'lift →' / 'Whole car' / 'Floor + diffuser' / 'Wings' / 'Wheels + suspension' / 'Body' / '+0.39 (lift)'. | 9.4 MB |
| 25 | `25_b6_sphere` | 548-615 | 18.27-20.53 | Beat-6 sphere validation card. Shows: 'Sphere check, local 2× refinement: / grid error 6.4% → 0.3%, at 5.3× the cost'. | 8.2 MB |
| 26 | `26_b7_end_card` | 616-685 | 20.53-22.87 | Beat-7 end card (title and subtitle). Shows: 'Aero' / 'a wind tunnel written from scratch'. | 5.2 MB |
| - | `alt_car_gloss` | 0-689 | 0.00-23.00 | ALTERNATE, not in the stack: the car glossy black on every frame. Put it in place of 03_car to drop the pressure-colour reveal. | 151.0 MB |
| - | `alt_car_cp` | 0-689 | 0.00-23.00 | ALTERNATE, not in the stack: the car in pressure colours on every frame. Put it in place of 03_car to show pressure all the time, or cross-fade 03_car into it at another time. | 209.2 MB |

- `10_b1_headline` is on screen twice: at the start (frames 0-85) and on the last 4 frames, where it
  fades back in so the video loops cleanly. Its clip runs the whole video and is transparent in between;
  the timeline files cut it into two clips on one track. Delete the second clip if the video will not loop.
- The text cards fade in and out over 4 frames and the words rise into place; that animation is inside
  the clips.

## Import

All blend modes are **Normal**. If an app asks how to read the alpha, choose **Straight** (After Effects:
"Straight - Unmatted"; Premiere: Modify > Interpret Footage, straight alpha, if it is not already). Set the sequence/project to
1080 x 1350, square pixels, 30 fps before importing if the app does not do it from the file.

**Premiere Pro.** File > Import > `timeline/aero_f1_premiere.xml`. It makes a sequence named `aero_f1`
with one video track per layer: `01_background_road` on V1 up to `26_b7_end_card` on V23; the text layers
are V7-V23 (`10_b1_headline` is V7). If the clips show as offline, select them,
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
ffprobe (codec ProRes 4444, pix_fmt with alpha, 25 files, frame counts equal to the spans, 30 fps), and
3 frames of every clip were decoded back to RGBA and compared with the source PNGs: alpha exact
(max error 0), colour over black within 3 levels (mean at most 0.047).
- `timeline/aero_f1.otio`: read back with OTIO's `otio_json` adapter: 23 video tracks bottom to top in stacking order, 24 clips, 690 frames, every clip's in/out and position as in layers.json, every media path resolves: yes.
- `timeline/aero_f1_premiere.xml`: read back with OTIO's `fcp_xml` adapter: 23 video tracks bottom to top in stacking order, 24 clips, 690 frames, every clip's in/out and position as in layers.json, every media path resolves: yes.
- `timeline/aero_f1.fcpxml`: read back with OTIO's `fcpx_xml` adapter: 23 video tracks bottom to top in stacking order, 24 clips, 690 frames, every clip's in/out and position as in layers.json, every media path resolves: yes. The adapter's reader (otio-fcpx-xml-adapter 1.0.0) returns the lanes sorted as text (1, 10, 11, ..., 2), so the tracks were re-sorted by lane number for this check; the file itself was also checked directly: lanes 1-22 above the background clip in stacking order.
`timeline/make_absolute.py` was run on an unzipped copy of the download here: `aero_f1_premiere_absolute.xml` 23 paths, all absolute and pointing at existing clips: yes; `aero_f1_absolute.fcpxml` 23 paths, all absolute and pointing at existing clips: yes; `aero_f1_absolute.otio` 24 paths, all absolute and pointing at existing clips: yes. The rewritten files were not imported into an editor.

## Common changes in the editor

- **Move or restyle a text block.** Select its clip (Premiere tracks V7-V23, named after the layer)
  and use Position/Scale; every text layer is full-frame, so the anchor is the canvas centre. To retime a
  card, slide its clip (its 4-frame fades come with it).
- **Recolour text.** The letters are white with a 3 px black outline baked into the same layer. A Fill or
  Tint effect recolours the outline too (the text loses its outline); to change only the white letters, use a
  colour-replace effect (Premiere: Change to Color, white to the new colour; After Effects: Change to Color or
  a Luma Key on a duplicate), or change the colour in code (below).
- **Type new words in the editor.** Hide the layer and use the text tool: Inter Bold, white, a 3 px black
  outline, at the sizes below (read from `numbers/text.json`, `numbers/readout.json` and `render/compose.py`).
  The text card of the layer shows where it sat. For an exact match, change the words in `edit/copy.json`
  instead (next section).

| layer | text sizes |
|---|---|
| `10_b1_headline` | 66 px (headline) |
| `11_b2_caption` | 44 px (caption); 38 px (compare) |
| `12_b2_air_label` | 44 px (air_label) |
| `13_tracer_legend` | 32 px (tracers); 28 px (tracers.lo, tracers.hi) |
| `14_b3_equation` | 50 px (equation); 38 px (context) |
| `15_b3_method` | 44 px (method) |
| `16_b4_caption` | 44 px (caption) |
| `17_b4_readout` | 48 px (readout line and step); 38 px (note) |
| `18_b4_sparkline` | 32 px (label) |
| `19_b4_progress` | no text |
| `20_re_tag` | 38 px (re) |
| `21_b5_claims` | 58 px (claim1); 44 px (title, claim2) |
| `22_b5_inset_frame_label` | 38 px (inset_label) |
| `23_b5_cp_legend` | 38 px (cp_legend.high, cp_legend.low) |
| `24_b5_bars` | 38 px (bars_title, bar labels, bar_value.whole_car); 32 px (bars_axis.down, bars_axis.lift) |
| `25_b6_sphere` | 44 px (check) |
| `26_b7_end_card` | 58 px (end_title); 44 px (end_sub) |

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
  (frames 416-419) and out (480-483): the fade is a colour change from the
  original background colour. Over a new background, fade the inset clip with its Opacity instead (and
  recolour its panel if needed).

## Change things in code instead

The pipeline folder (the folder holding `render/`, `numbers/`, `edit/`, `assets/` and `layers/`; the durable
copy is `docs/media/f1_video/` in the Aero repo) is not in this download. Commands below start in that folder.
The 2D layers follow `render/text_inputs/` (arrow and inset positions per frame, the car mask on the Air-label
frames, the legend colours; 444 kB), made from the 3D render `/tmp/claude-0/s/085857966881/scratchpad/video_ref/render/final_v3` by
`render/make_text_inputs.py`; so text re-renders need neither the 3D frames nor Chromium.

### Wording (no 3D re-render)

1. Edit `edit/copy.json`. Never type a number: write `{key}` and it is filled from `numbers/numbers.json`
   (for example `{re}`, `{cl}`). Words inside numbers (units such as "million", "km/h", the words
   "lift"/"downforce") are entries `unit.*` and `word.*`.
2. `python3 edit/apply_wording.py`: fills the templates (`compute_numbers.py --wording-only`, which keeps every
   number and style.json), checks the layout and stops with the FAIL lines if a box leaves its band or overlaps
   another, then finds the layers whose content changed and re-renders only those PNG sequences, their text
   cards, their .mov clips, `layers.json` and this README. `--dry-run` shows what would change; `--no-mov`
   skips the clips. Measured on a copy of the pipeline: an edit of the headline ('from scratch' -> 'from nothing'), word.lift ('lift' -> 'up'), b4.sparkline_label ('Cl' -> 'Cl history') and voxel.title re-rendered 4 layers (10_b1_headline, 17_b4_readout, 18_b4_sparkline, 24_b5_bars) in 52 s without the clips; with the clips 111 s. The largest text clip (headline) took 30 s to encode.
3. `edit/copy_status.md` then lists what every entry shows (layer, frames, size). The timeline files stay valid:
   wording does not change the spans (apply_wording.py warns if one did).
4. Optional: `(cd layers && python3 make_zip.py)` for a new download, and `python3 stack.py` to re-check the
   stack (it compares with the posted video, so changed words show up as differences on their frames).

### Text colours and sizes

- `compose.py` reads the text colour, stroke colour and width, and the margin from `numbers/style.json`
  (`render/compose.py:59-63`, font `render/compose.py:56`); `compute_numbers.py` lays the text out with the
  sizes in the same file. Edit style.json and run `python3 edit/apply_wording.py`: it keeps style.json
  (wording-only mode), re-measures the boxes and re-renders the layers that changed. A full
  `compute_numbers.py` run (without `--wording-only`) rebuilds style.json from the galaxy style
  (`numbers/compute_numbers.py:1618`); for a change that survives that, edit `style_from_galaxy` (`numbers/compute_numbers.py:756`),
  colours at `numbers/compute_numbers.py:809`, sizes at `numbers/compute_numbers.py:813`.
- Car pressure colours (car and inset): `render/car.html:185` (`CP_STOPS`); car paint `render/car.html:174` (`?livery=`).
  These are 3D: re-render `03_car`, the alternates and `06_inset_underside`. The pressure legend
  (`23_b5_cp_legend`) takes its colours from `scene_info.json` (`render/compose.py:302`), so it also needs a new
  `capture.mjs` render folder made with the changed page, then `(cd render && python3 make_text_inputs.py <new render>)`
  and the legend re-rendered from `text_inputs`.

### Fluid look (3D: re-render `05_fluid`)

Most knobs are URL parameters of `render/car.html`, passed with `--query`:

| what | where | URL parameter |
|---|---|---|
| slow / fast streak colours (default ff8a4c / 5fd8ff) | `render/car.html:385` | `slow=RRGGBB&fast=RRGGBB` |
| streak width in px (default 1.4) | `render/car.html:390` | `tw=` |
| overall brightness (default 0.55) | `render/car.html:391` | `tgain=` |
| share of paths drawn per group | `render/car.html:341` (`KEEP_DEF`) | `keep=a,b,...` |
| brightness per group | `render/car.html:344` (`GAIN_DEF`) | - |
| additive instead of "over" blending | `render/car.html:448` | `blend=add` |
| trail length (40 frames) | `assets/build_assets.py:75` (`TRAIL`), read by the page at `render/car.html:318` | - (baked into the assets) |
| which air is visible (disturbance rule) | `assets/build_assets.py:81` (`DEV_EDGES`, env `AERO_DEV_EDGES`) | - (baked into the assets) |

- Re-render the layer: `(cd render && node capture_layers.mjs fluid span --query 'tw=2&slow=ff6a3c')`,
  about 1.16 s per frame (13 min for 690 frames measured),
  then `(cd layers && python3 make_movs.py --only 05_fluid)` (34 s measured).
- Trail length and the visibility rule are in the assets: `(cd assets && python3 build_assets.py tracers scene)`
  (stages at `assets/build_assets.py:1485`; needs the run's `mean_fields.npz`), then `(cd numbers && python3 compute_numbers.py)`
  (the tracer legend's end speeds come from `assets/tracers.json`), then re-render `05_fluid`, `13_tracer_legend`
  and a new `<render>` folder (next point).
- The tracer legend (`13_tracer_legend`) takes its colours from `scene_info.json`. After changing
  `slow`/`fast`, make a new render folder with the same query, `(cd render && node capture.mjs <new render> all
  --query 'slow=...&fast=...')` (about 11 min), `python3 make_text_inputs.py <new render>`, and re-render layer 13
  with `python3 compose.py text_inputs all --layers ../layers/png --only 13_tracer_legend`.

### Camera (3D: re-render everything)

- Path: `render/car.html:497` `ORBIT`, default `swing` (a pendulum swing that is at rest on the hero view at the
  start and end); `?orbit=full` makes a full 360 degree orbit. Swing amplitude `render/car.html:496` (`?swing=`,
  degrees), start azimuth and elevation `render/car.html:478` (`?az0=`, `?el0=`), zoom `render/car.html:566` (`?zoom=`),
  the azimuth formula `render/car.html:500`.
- A camera change moves the car, shadow, fluid, arrow and inset, and the text that follows them (the Air
  label and the inset outline). Re-render with the same `--query` on every command:
  `node capture.mjs <new render> all --query 'orbit=full'` (frames3d, masks, meta; about 11 min), then each
  3D layer `node capture_layers.mjs <pass> span --query 'orbit=full'` (table below; all 8 passes took
  44 min), then `python3 make_text_inputs.py <new render>` and
  `python3 compose.py text_inputs all --layers ../layers/png` (245 s),
  `python3 compose.py <new render> all --layout-only` and `python3 check_layout.py <new render>` (must print
  PASS), then `(cd layers && python3 make_movs.py)`. `render_layers_3d.sh` does not pass `--query`; run the
  passes by hand for a camera change.
- The review chose the swing because the full orbit makes the flow run right to left for part of the
  video, while text is on screen, and changes every approved framing.

### Re-render one layer

| layer | command (in `render/`) | s per frame | frames | pass time |
|---|---|---|---|---|
| `01_background_road` | `node capture_layers.mjs background_road span` | 0.25 s | 690 | 2.9 min |
| `02_road_shadow` | `node capture_layers.mjs road_shadow span` | 0.49 s | 690 | 5.7 min |
| `03_car` | `node capture_layers.mjs car span` | 0.59 s | 690 | 6.8 min |
| `04_arrow` | `node capture_layers.mjs arrow span` | 0.58 s | 90 | 0.9 min |
| `05_fluid` | `node capture_layers.mjs fluid span` | 1.16 s | 690 | 13.4 min |
| `06_inset_underside` | `node capture_layers.mjs inset span` | 0.46 s | 68 | 0.5 min |
| `alt_car_gloss` | `node capture_layers.mjs car_gloss span` | 0.64 s | 690 | 7.4 min |
| `alt_car_cp` | `node capture_layers.mjs car_cp span` | 0.60 s | 690 | 6.9 min |

Measured on 4 shared CPU cores (SwiftShader, one Chromium page per pass; page load of about 13 s not
included). 2D layers: `python3 compose.py text_inputs all --layers ../layers/png --only <NN_name>`, 9-11 s each.
After any re-render: `(cd layers && python3 make_movs.py --only <NN_name>)` for its .mov (largest: 36 s),
`python3 build_layers_json.py` and `python3 build_readme_editing.py` (file sizes and counts), and if a span
changed `<python with opentimelineio> make_timeline.py` for the timeline files; then `python3 stack.py` to
re-check the stack (276 s with 3 workers), `python3 stack.py --source mov` to check
the clips themselves, and `python3 make_zip.py` for a new download.

## Known limits

- Where an air streak passes behind the car's anti-aliased outline, the GPU mixes both inside one pixel.
  Two separate layers cannot hold that, so a few hundred outline pixels per frame come out slightly darker
  when stacked (single pixels up to 49 levels; without a streak there the outline is within
  2 levels). It was left as is: baking the error into the car or fluid layer would draw a visible
  outline when either is moved or hidden on its own, and the flattened `aero_f1_4x5.mp4` is the exact frame.
- Away from the car's outline, 40 pixels in all 690 frames together differ by more than 4 levels
  (at most 7 levels). The fluid layer is accumulated in 16-bit float, so its faint streak tails
  keep their own colour; the video itself was drawn in 8 bits.
- Frame 341: the readout's one-frame size pulse reaches 5 px under the start of the sparkline. Stacked it
  is exact; if you move the sparkline layer, those readout pixels show.
- The .mov clips are BT.709 (as editors expect for HD video). The two MP4s use the original encode
  settings (`render/encode.sh`), which write no colour tags.
