# How to change the wording of the Aero F1 video

Paths are relative to the pipeline folder: the folder that holds `edit/`, `numbers/`, `render/` and
`layers/` (in the Aero repo: `docs/media/f1_video/`).

## 1. Edit one file: `edit/copy.json`

Every on-screen string is an entry in `edit/copy.json`. This covers the video and the voxel still.

- Change `"text"` for a one-line entry.
- Change `"lines"` for a multi-line entry. Each list item is one line on screen.
- Leave the other fields alone. `where`, `layer`, `uses` and `used_by` are comments: they say where the
  string appears, which layer it is in and which values it uses.
- `edit/copy_status.md` is regenerated on every run and shows what each entry puts on screen now: the
  filled text, its layer, its frames and its size.

Rules:

- **Never type a number.** Write a placeholder instead: `{key}` is replaced by the display string of
  that key in `numbers/numbers.json`. For example `{re}` becomes `2,750` and `{cl}` becomes `+0.39`.
  - Any numbers.json key works.
  - `{key.display_lo}` and the other `display_*` fields work too.
  - A few entries also get local values. Each entry's `uses` lists them, for example `{step}` and `{cd}`
    in the B4 readout.
  - An unknown placeholder stops `compute_numbers.py` with an error. Nothing is filled in silently.
- Words that sit inside a computed value are entries too: `unit.million`, `unit.km_h`, `unit.m`, `unit.mm`
  (the units after numbers) and `word.lift` / `word.downforce` (the word after the lift coefficient,
  chosen by its sign). Change them there, not in numbers.json.
- `x^{sup}` is superscript markup, not a placeholder. It appears only in the B3 equation.
- Positions, sizes, colours and timing are not in copy.json. Boxes are re-measured from the new text,
  so a longer line moves whatever is laid out below it in the same card.

Example: to change the first headline line, edit `"lines"` of `b1.headline`:

```json
"b1.headline": {"lines": ["I built a wind tunnel", "from scratch and put", "an F1 car in it."], ...}
```

## 1b. Switch whole elements on or off: `groups` in `edit/copy.json`

The `groups` section at the top of `edit/copy.json` has one switch per element group (a card, a line, a
graphic or a legend). Set `"enabled"` to `true` or `false` and apply it with the same one command (section 2).
Nothing is deleted: a group that is off keeps its entries in `entries`, and their placeholders are still
checked; it just draws nothing. `what` says what each group is, `layer` where it draws. The "now" column
below is the final cut (the simplified script with B5 option A, fix4); `edit/copy_status.md` ("Groups now") always shows the live state.

| group | now | layer | what it is |
|---|---|---|---|
| `b1.headline` | on | 10_b1_headline | opening headline |
| `b2.caption` | on | 11_b2_caption | B2 caption: the rolling road ("Air and road at the same speed") |
| `b2.compare` | on | 11_b2_caption | the small Re line under the caption (38 px, the Re tag's size): the run's Re and a real F1 car's. Off: B2 shows no Re (the Re tag starts at B3) |
| `b2.air_label` | on | 12_b2_air_label | the word "Air" at the 3D arrow (the arrow is 3D layer 04 and stays) |
| `tracer_legend` | off | 13_tracer_legend | the tracer speed legend and its gradient bar. Off in the smoke cut (white smoke has no speed colours); this switch is the only one (`compute_numbers.py` `TRACER_LEGEND` just reads it). On only with the tracer layer `05_fluid` (`CUT = "tracer"` in `layers/build_layers_json.py`) |
| `b3.context` | off | 14_b3_equation | the line above the equation ("Every cell, every step (BGK form, ...)") |
| `b3.equation` | on | 14_b3_equation | the lattice Boltzmann equation |
| `b3.method` | on | 15_b3_method | B3 method line (bottom) |
| `b4.caption` | on | 16_b4_caption | B4 caption: cells, run time, cores |
| `b4.readout` | on | 17_b4_readout | the counting "mean Cd · Cl" line and the step counter |
| `b4.readout.note` | off | 17_b4_readout | the small note above the readout ("replaying ...", "mean of steps ...") |
| `b4.sparkline` | off | 18_b4_sparkline | the Cl history graph and its label |
| `b4.progress` | off | 19_b4_progress | the progress bar under the step counter |
| `persist.re` | on | 20_re_tag | the small Re tag, bottom right, B3 to B6 |
| `b5.title` | off | 21_b5_claims | the B5 title above the claim (the claim then steps down in size, see below) |
| `b5.claim1` | off | 21_b5_claims | the B5 claim (no ground-effect suction under the floor); on in the earlier cut, off since the user chose B5 option A (fix4) |
| `b5.claim2` | on | 21_b5_claims | the second claim (the wings make no net downforce). With `b5.claim1` off (the final cut, option A) it leads: 50 px on one line. With both on, the claim above steps down in size, see below |
| `b5.cp_key` | on | 21_b5_claims | the colour key under the claim: a cool chip "suction", a warm chip "pressure" |
| `b5.inset` | off | 22_b5_inset_frame_label and 3D 06_inset_underside | the view from below: 3D inset, outline, "From below" label |
| `b5.cp_legend` | off | 23_b5_cp_legend | the vertical pressure-colour bar (bottom right) |
| `b5.bars` | off | 24_b5_bars | the lift-by-part bar chart |
| `b6.check` | on | 25_b6_sphere | B6 sphere check line |
| `b6.grid` | off | 25_b6_sphere | B6 alternative to `b6.check` (fix3b, review TB-6): "Coarser grid: Cd {size30.cd_vs_size40}, still {size30.cl_word}" (now "Cd +2%, still lift"): the same car on the Size-30 grid. It is gated by `claim.lift_sign_both_grids` (the line is not laid out unless the mean Cl has the same sign on both grids). Use it as a pair: `b6.check` false and `b6.grid` true; stills in `stills_b6_options/` |
| `b7.end_card` | on | 26_b7_end_card | end card |

What switching does:

- `numbers/compute_numbers.py` copies the switches into `numbers/text.json` (`groups`) and leaves the
  elements of a group that is off out of `text.json`. What sat under it in the same card moves up (the
  equation without `b3.context`, the claim without `b5.title`, the colour key under whatever is on). The
  layout checks run on what is left.
- `render/compose.py` reads `text.json` `groups` and draws no graphic of a group that is off (tracer bar,
  readout note, sparkline, progress bar, bars, pressure bar, inset outline). A layer on which every group is
  off is *switched off*: its PNGs and its text card are removed, `layers/layers_2d.json` marks it, and
  `layers/build_layers_json.py` keeps it in `layers.json` with `"in_stack": false` and a `switched_off`
  block, so it is left out of the stack, the timelines (`make_timeline.py`), the clips (`make_movs.py`) and
  the zip (`make_zip.py`). With the switches above: 13, 18, 19, 22, 23 and 24.
- `b5.inset` is also a 3D layer. While it is off, `text.json` `inset.frames` is a window that is never on
  screen (`[-1, -1]`), so a new `capture.mjs` render draws no inset (car.html reads that window), and
  `layers.json` takes `06_inset_underside` out of the stack. An existing `frames3d/` still has the inset
  in it: stack it again without layer 06 (section 4; switching it back on: "b5.inset on" there).
  `inset.frames_if_enabled` keeps its window when on.
- The B5 top band holds a stack (title, claim, second claim, colour key, whichever are on). The claim is
  58 px with its copy.json line breaks; if the stack would end below the top band, `compute_numbers.py`
  steps the claim down (58, 50, 48, 44 px; at each size it tries the line breaks, then the claim on one line
  if that fits) and takes the first size that fits. "Fits" means the stack ends 12 px above the band edge
  (y 318) at rest, because the settle starts each word 12 px low and `render/check_layout.py` checks every
  frame. If no size fits, it tries the sizes again with the colour key 8 px (not 18) under the text above
  it. So `b5.title` alone gives a 44 px claim on two lines, `b5.claim2` alone a 50 px claim, both with the
  key a 44 px one-line claim with the key 8 px under the second claim, both without the key a 48 px claim,
  `b5.title` without the key 58 px. With `b5.claim1` off and `b5.claim2` on, the second claim leads: it takes
  the claim's place and sizes (a size at which a line is wider than the margins is skipped), so "The wings
  make no net downforce." alone is 50 px on one line. All 16 on/off combinations of `b5.title`, `b5.claim1`,
  `b5.claim2` and `b5.cp_key` fit (re-checked with the lead rule).
- A claim is drawn only while the test it rests on is true: `b5.claim1` needs numbers.json
  `claim.no_ground_effect_suction` (display `supported`, or `NOT SUPPORTED`), `b5.claim2` needs
  `claim.wings_no_net_downforce` (`yes` / `NO`). If its group is on and its test is false, `compute_numbers.py`
  leaves the claim out of `text.json` and fails the run ("... is NOT laid out"); switch the group off or
  change the claim. The element's `note` in `text.json` says when this happened.
- The B4 Cl graph (`b4.sparkline`) starts at x 700 as posted, or 50 px right of the widest readout line if
  that reaches further (the line now starts with "mean"), so it can come back without touching the line.
- `render/check_layout.py` fails if any box of a group that is off is drawn on any frame, or if a group
  that is on draws nothing.
- `render/check_layout.py` also checks the 3D underside panel in the pixels of `<render>/frames3d/` (check 9,
  `inset_3d`): with `b5.inset` off no frame may show it, with it on every full-opacity inset frame must. A
  `frames3d/` that still holds layer 06 fails here, whatever `text.json` or `meta/` say. Run it alone with
  `python3 render/check_layout.py --inset-only <render dir>` (about 6 s for 690 frames).
- Some words serve two groups: `b5.cp_legend.low` / `.high` are the words of both the vertical bar
  (`b5.cp_legend`) and the new key (`b5.cp_key`). `edit/copy_status.md` marks an entry "switched off"
  only when every group that shows it is off.
- Every group that is off can be switched back on with that one edit: each of the 11 alone, the posted B5
  (title, both claims, inset, vertical bar, bars, key off) and all of them together pass the layout checks
  (`compute_numbers.py`; and `check_layout.py` on all 690 frames for `b5.title`, `b5.claim2`, `b4.sparkline`,
  `b5.inset`, `b5.title` + `b5.claim2`, the posted B5 and all of them together). It comes back in its posted place, except the B5 claim's size (above) and the Cl graph's
  left edge (above). Some are better with a second edit for the content, not the layout: with
  `b4.readout.note` on, "mean" on the readout line says the same as the note.
- The video as posted is still reproduced: every old group on, `b5.cp_key` off, the posted wording and the
  posted `numbers/style.json` (without `sizes_px.caption_this_video`, the 47 px size of the four short
  captions, and without the two animation keys below) give the posted `text.json` elements, `readout.json`,
  `equation.png` and frames byte for byte. The posted frame plan had B5 on 420-543 and B6 on 552-611; B6 now
  starts 8 frames earlier (B5 420-535, B6 544-611) so its hold is 2.27 s, not exactly 2.00 s.
- Two animation keys in `numbers/style.json` are this video's own (`compose.py` falls back to the posted
  motion without them): `animation.settle.max_spread_frames_this_video` (14: on a card of more than 8 words
  the words rise with a 14/(n-1)-frame stagger instead of 2 frames, so the last one starts 14 frames after
  the first and the card is settled 28 frames in) and `animation.lock_pulse.ramp_in_frames_this_video` (3: the
  B4 readout's lock pulse grows over 3 frames instead of jumping to +14% in one).

## 2. Apply it: one command

```bash
python3 edit/apply_wording.py            # --dry-run: only show what would change; --no-mov: skip the clips;
                                         # --zip: also rebuild layers/aero_f1_layers.zip
```

It runs, in order:

1. `numbers/compute_numbers.py --wording-only`: fills the templates with the saved values (it keeps every
   number in numbers.json and keeps style.json), re-measures the text boxes and checks the layout. A FAIL
   line means a box now leaves its margin or band, or overlaps another box. Then nothing is re-rendered
   and nothing in `numbers/` is changed (the failed outputs are in `numbers/check/failed/`); shorten the
   text or break it into more lines and run it again.
2. Finds the text layers whose content changed (the text.json elements and sections of each layer,
   readout.json, equation.png, the groups switched on or off, and the text cards rendered again and
   compared). A layer that is now switched off loses its PNGs and card and gets no clip; an old clip in
   `layers/mov/` is left on disk but is no longer in layers.json's stack, the timelines or the zip.
3. `render/compose.py text_inputs all --layers ../layers/png --only <changed>`: the PNG sequences of those
   layers only, then the text cards. About 9-11 s per layer (measured).
4. `layers/make_movs.py --only <changed>`: their ProRes 4444 clips (needs ffmpeg).
5. `layers/build_layers_json.py` and `layers/build_readme_editing.py`.
6. The voxel still, if a `voxel.*` entry changed and `render/vox/voxel_raw.png` exists (build machine only).
7. With `--zip`, `layers/make_zip.py`. It refuses clips that are out of date (`layers/clip_status.py`), and the
   zip also holds the two MP4s, which come from the flattened render (section 4), not from this command: for a
   complete download use `./build_deliverables.sh` after the flattened render is updated.

What the commands need: Python 3.9+ with numpy, Pillow (with libraqm) and PyYAML; the Inter Bold font
(Debian/Ubuntu package `fonts-inter`, or the file `numbers/fonts/Inter-Bold.otf`); ffmpeg for the clips; the
run data that `compute_numbers.py` reads, `car2/runs/s40_re2750/summary.json` and `history.npz` (in the repo
copy `car2/` is inside the pipeline folder; on the build machine it is one level up). No 3D render, no
Chromium.

`render/text_inputs/` is what the text layers follow from the 3D render: the arrow and inset positions per
frame (`meta/`), the car mask on the Air-label frames (`masks/`) and the legend colours (`scene_info.json`).
It was made with `(cd render && python3 make_text_inputs.py <render dir>)` from the `meta/`, `masks/` and
`scene_info.json` of `render/final_smoke` (the 3D capture whose `meta/` and `masks/` `render/final_text` links to),
and remade on 2026-12-25 after the fix4 arrow change rewrote that `meta/` (`render/text_inputs/source.json`). Make it
again only after a 3D change that moves the arrow, the inset or the car, or changes the legend colours.

## 3. The same by hand

```bash
(cd numbers && python3 compute_numbers.py --wording-only)                                # 2 s
(cd render && python3 compose.py text_inputs all --layers ../layers/png --only 10_b1_headline)
(cd render && python3 compose.py text_inputs --cards ../layers/text_cards)               # 3 s
(cd layers && python3 make_movs.py --only 10_b1_headline)
(cd layers && python3 build_layers_json.py && python3 build_readme_editing.py)
(cd layers && python3 make_zip.py)                                                       # the download
# voxel still only (entries voxel.*), on the build machine: relabel the existing raw render (1 s)
(cd render && python3 compose_voxel.py vox/voxel_raw.png vox/voxel_raw.json ../stills/voxel_overlay.png)
```

Every text layer at once: drop `--only` (measured 245 s). Do not use `make_stills.py` for the voxel still:
it also replaces every still in `stills/` with frames from a render folder.

## 4. Optional: a flattened video with the new wording

`apply_wording.py` changes the text layers, not the flattened video. The flattened video is a render folder
under `render/`: `frames3d/` (the 3D picture without text), `frames/` (`compose.py` puts the text on
`frames3d/`), and `meta/`, `masks/`, `scene_info.json` (arrow and inset positions, car masks and legend colours,
which `compose.py` and `check_layout.py` read). Only the build machine has these folders (they are not in the
repo copy).

In the smoke cut the merged render is **`render/final_text`**:

- `frames3d/` is the stack of the in-stack 3D layers `01`-`05` (`05_smoke`; no `06` while `b5.inset` is off),
  made by `render/stack_smoke_3d.py`, record `render/final_text/frames3d_stack.json`. It is a real folder.
- `meta/`, `masks/` and `scene_info.json` are symlinks to `render/final_smoke/` (read only; the 3D render they
  come from has the same camera).
- `layers/layers.json` `reference_frames` points at `render/final_text/frames`: `layers/stack.py` compares the
  layer stack with it, and `build_deliverables.sh` encodes the MP4s from this folder.

Never write into `video_ref` (the frozen posted tracer video next to the pipeline folder), and never stack
into a `frames3d` that is a symlink: `stack_smoke_3d.py` and `stack.py --write-3d` refuse both (and a folder
that holds symlinks), so link only `meta`, `masks` and `scene_info.json`.

**Update the merged render after a wording edit** (3D unchanged, about 2 min plus the check):

```bash
cd render
python3 compose.py final_text all                # frames/ (measured 126 s)
python3 compose.py final_text all --layout-only  # layout.json, about 16 s
python3 check_layout.py final_text               # must print PASS (1-6 min)
```

**Or keep the approved frames and make your own render folder** (the 3D frames are re-stacked from the layer
PNGs, about a minute: 64 s measured):

```bash
R=render/final_text_edit
mkdir -p $R
for d in meta masks scene_info.json; do ln -sfn "$PWD/render/final_smoke/$d" "$R/$d"; done   # inputs only
cd render
python3 stack_smoke_3d.py final_text_edit all        # frames3d/ (default order: layers.json's in-stack 3D layers)
python3 check_layout.py --inset-only final_text_edit # PASS: no underside panel while b5.inset is off
python3 compose.py final_text_edit all
python3 compose.py final_text_edit all --layout-only
python3 check_layout.py final_text_edit              # must print PASS
./encode.sh final_text_edit final_text_edit/aero_f1_4x5.mp4     # a quick look; the deliverables: below
```

`cp -r render/final_text/frames3d $R/` instead of `stack_smoke_3d.py` also works while no 3D layer changed.
The deliverables (both MP4s, the clips, layers.json, timelines, stack checks, README, zip and upload parts)
come from one command, run after approval: `./build_deliverables.sh` (pipeline folder; `--render final_text_edit`
to build from your own folder, `--dry-run` to see every step and check its inputs first).

**`b5.inset` on** (the view from below comes back; it is 3D layer `06_inset_underside` plus text layer
`22_b5_inset_frame_label`):

```bash
# 1. edit/copy.json: groups.b5.inset.enabled = true, then
python3 edit/apply_wording.py            # re-renders 22, puts 06 back in layers.json's stack; WARNING: timelines/zip
# 2. 3D frames with layer 06. Smoke cut: the default order of stack_smoke_3d.py is layers.json's in-stack 3D layers,
#    which now include 06 (its PNGs, 416-483, are kept while it is off)
(cd render && python3 stack_smoke_3d.py final_text all)            # or your own folder; about a minute
#    tracer cut (CUT = "tracer" in layers/build_layers_json.py), into a real folder of your own:
#    (cd layers && python3 stack.py --write-3d ../render/final_text_edit/frames3d) || true
#    (it prints FAIL against the reference frames, which have text, and exits 1; the inset check is what counts)
(cd render && python3 check_layout.py --inset-only final_text)     # PASS: the panel is on every full-opacity inset frame
# 3. compose and check (as above), then ./build_deliverables.sh: a layer came back, so the timelines and the zip change
```

Switching it off again is the same with `enabled = false`: the default order then leaves `06` out.

Whether a `frames3d/` shows the underside panel is read from its pixels, so the check also catches a folder
stacked with a stale order or a `capture.mjs` render made while `text.json` still had the old inset window:

```bash
python3 render/check_layout.py --inset-only render/<render>   # about 6 s for 690 frames
```

The frozen `video_ref/render/final_v3/frames3d` (tracer cut) and `render/final_smoke/frames3d` (the pre-merge smoke
render) both show the panel on frames 416-483, and both have other picture differences from the merged cut
(tracer streaks; the old text in `frames/`): do not use them for this cut. A `capture.mjs` render made after
`compute_numbers.py` wrote the switched-off `inset.frames` has no panel (PASS).

## 5. Which layer each entry changes

`layers/layers.json` (`copy_json_entries`) and `edit/copy_status.md` give the same list from the files.
"(off)" and "(switched off)" follow the `groups` switches of section 1b. Layer 19 (the progress bar) has no words. Inside a layer, graphics can follow the words: the tracer gradient
in 13 is as wide as the `legend.tracers` line, and the "+0.39 (lift)" value in 24 is right-aligned to the
label column. The `unit.*` and `word.*` entries change every layer that shows the value they sit in.

| layer | copy.json entries |
|---|---|
| 10_b1_headline | `b1.headline` |
| 11_b2_caption | `b2.caption`, `b2.compare`; `unit.million`, `unit.km_h`, `unit.m` |
| 12_b2_air_label | `b2.air_label` |
| 13_tracer_legend (switched off) | `legend.tracers`, `legend.tracers.lo`, `legend.tracers.hi` |
| 14_b3_equation | `b3.context` (off), `b3.equation` (re-rendered into `numbers/equation.png`) |
| 15_b3_method | `b3.method` |
| 16_b4_caption | `b4.caption`; `unit.million` |
| 17_b4_readout | `b4.readout.cd`, `.cl`, `.cl_final`, `.hidden`, `.line`, `.step`, `.note_counting` (off), `.note_final` (off); `word.lift`, `word.downforce` |
| 18_b4_sparkline (switched off) | `b4.sparkline_label` (read by compose.py directly) |
| 19_b4_progress (switched off) | none |
| 20_re_tag | `persist.re` |
| 21_b5_claims | `b5.title` (off), `b5.claim1` (off), `b5.claim2`; the colour key: `b5.cp_legend.low`, `b5.cp_legend.high` |
| 22_b5_inset_frame_label (switched off) | `b5.inset_label` |
| 23_b5_cp_legend (switched off) | `b5.cp_legend.high`, `b5.cp_legend.low` |
| 24_b5_bars (switched off) | `b5.bars_title`, `b5.bars_axis.down`, `b5.bars_axis.lift`, `b5.bar_label.*`, `b5.bar_value.whole_car`; `word.lift`, `word.downforce` |
| 25_b6_sphere | `b6.check`, `b6.grid` |
| 26_b7_end_card | `b7.end_title`, `b7.end_sub` |
| (voxel still only) | `voxel.*`, `unit.mm` |

The bar labels also appear in `numbers.json` (`bar.*.label`). The headline also appears in
`text.json` `headline_verbatim` and `headlines.md`, and the claims in `numbers.md`. Step 1 updates them all.

## 6. What the layer files are

- One folder per layer: `layers/png/<NN_name>/%04d.png`.
  - Each file is a full-canvas 1080x1350 RGBA PNG with straight alpha.
  - A file's number is the video frame it belongs to.
  - There is a file only for the frames where that layer shows something.
- `layers/layers.json` lists every layer (3D and text): order, span in frames and seconds, files, the
  copy.json entries of each text layer and the command that re-renders it. `layers/layers_2d.json` is the
  text renderer's own list (with its verification).
- Stack the layers in NN order with Normal blending. The headline has two runs: 0-85, and 686-689. The
  second run is its fade-in before the loop restarts; ignore it if the video does not loop.
- `layers/text_cards/<NN_name>.png` shows each layer's last fully-on frame, at full opacity and fully
  settled, in place on the full canvas. Use it as a reference, or as a still when you retime a card in
  the editor.
- `layers/text_cards/_guide_margins.png` shows the safe margins, the top, car and bottom bands, and the
  camera's car box.
- To type new text in the editor instead of re-rendering, hide that layer and match the style: Inter Bold,
  white, black outline (`numbers/style.json`), at the size `edit/copy_status.md` lists for the entry.
