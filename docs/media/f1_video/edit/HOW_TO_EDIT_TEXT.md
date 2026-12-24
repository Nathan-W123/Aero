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
   readout.json, equation.png, and the text cards rendered again and compared).
3. `render/compose.py text_inputs all --layers ../layers/png --only <changed>`: the PNG sequences of those
   layers only, then the text cards. About 9-11 s per layer (measured).
4. `layers/make_movs.py --only <changed>`: their ProRes 4444 clips (needs ffmpeg).
5. `layers/build_layers_json.py` and `layers/build_readme_editing.py`.
6. The voxel still, if a `voxel.*` entry changed and `render/vox/voxel_raw.png` exists (build machine only).
7. With `--zip`, `layers/make_zip.py`.

What the commands need: Python 3.9+ with numpy, Pillow (with libraqm) and PyYAML; the Inter Bold font
(Debian/Ubuntu package `fonts-inter`, or the file `numbers/fonts/Inter-Bold.otf`); ffmpeg for the clips; the
run data that `compute_numbers.py` reads, `car2/runs/s40_re2750/summary.json` and `history.npz` (in the repo
copy `car2/` is inside the pipeline folder; on the build machine it is one level up). No 3D render, no
Chromium.

`render/text_inputs/` is what the text layers follow from the 3D render: the arrow and inset positions per
frame (`meta/`), the car mask on the Air-label frames (`masks/`) and the legend colours (`scene_info.json`).
It was made from the frozen 3D render with `(cd render && python3 make_text_inputs.py <render dir>)`. Make it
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

This needs the 3D frames (`frames3d/`) of a `capture.mjs` render, which only the build machine has (the
frozen render `video_ref/render/final_v3` next to the pipeline folder). Never write into `video_ref`; make
your own render folder that links its 3D outputs:

```bash
REF=../video_ref/render/final_v3          # relative to the pipeline folder on the build machine
R=render/final_text_edit
mkdir -p $R && for d in frames3d meta masks scene_info.json; do ln -sfn "$(cd $REF && pwd)/$d" $R/$d; done
cd render
python3 compose.py final_text_edit all                # frames/, about 2 min (measured 126 s)
python3 compose.py final_text_edit all --layout-only  # about 16 s
python3 check_layout.py final_text_edit               # must print PASS (measured 1-6 min)
./encode.sh final_text_edit final_text_edit/aero_f1_4x5.mp4
```

## 5. Which layer each entry changes

`layers/layers.json` (`copy_json_entries`) and `edit/copy_status.md` give the same list from the files.
Layer 19 (the progress bar) has no words. Inside a layer, graphics can follow the words: the tracer gradient
in 13 is as wide as the `legend.tracers` line, and the "+0.39 (lift)" value in 24 is right-aligned to the
label column. The `unit.*` and `word.*` entries change every layer that shows the value they sit in.

| layer | copy.json entries |
|---|---|
| 10_b1_headline | `b1.headline` |
| 11_b2_caption | `b2.caption`, `b2.compare`; `unit.million`, `unit.km_h`, `unit.m` |
| 12_b2_air_label | `b2.air_label` |
| 13_tracer_legend | `legend.tracers`, `legend.tracers.lo`, `legend.tracers.hi` |
| 14_b3_equation | `b3.context`, `b3.equation` (re-rendered into `numbers/equation.png`) |
| 15_b3_method | `b3.method` |
| 16_b4_caption | `b4.caption`; `unit.million` |
| 17_b4_readout | `b4.readout.cd`, `.cl`, `.cl_final`, `.hidden`, `.line`, `.step`, `.note_counting`, `.note_final`; `word.lift`, `word.downforce` |
| 18_b4_sparkline | `b4.sparkline_label` (read by compose.py directly) |
| 19_b4_progress | none |
| 20_re_tag | `persist.re` |
| 21_b5_claims | `b5.title`, `b5.claim1`, `b5.claim2` |
| 22_b5_inset_frame_label | `b5.inset_label` |
| 23_b5_cp_legend | `b5.cp_legend.high`, `b5.cp_legend.low` |
| 24_b5_bars | `b5.bars_title`, `b5.bars_axis.down`, `b5.bars_axis.lift`, `b5.bar_label.*`, `b5.bar_value.whole_car`; `word.lift`, `word.downforce` |
| 25_b6_sphere | `b6.check` |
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
