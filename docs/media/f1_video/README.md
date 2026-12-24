# F1 car video: pipeline source

Source for the 23 s LinkedIn video of the F1 car in Aero's wind tunnel (4:5, 1080 x 1350, 30 fps,
690 frames), and for its editable layers. The car is the run of `car2/car_run.py` on the rolling road
(Size 40 grid, plus a Size 30 check). The 3D picture (car, pressure colours, flow tracers, road, shadow)
is drawn by `render/car.html` (three.js 0.169) in headless Chromium. The text and graphics are drawn by
`render/compose.py` (PIL). Every number on screen is computed by `numbers/compute_numbers.py` from the
run's own files; every word is in `edit/copy.json`.

This folder holds the source and the small inputs. The large data and every rendered output are not
here; how to make them again is below. The layered export (one ProRes 4444 clip per element, timeline
files for Premiere, Resolve and Final Cut) is described in `layers/README_EDITING.md`.

**Changing the wording works from this folder alone** (no CFD data, no 3D render, no Chromium): edit
`edit/copy.json`, then run `python3 edit/apply_wording.py`. It refills the templates with the committed
numbers (`numbers/compute_numbers.py --wording-only`, which needs only `numbers/numbers.json` and
`car2/runs/s40_re2750/summary.json` + `history.npz`), checks the layout, and re-renders the text layers that
changed from `render/text_inputs/` (what the text follows from the 3D render). On a fresh clone that gives
the numbers outputs and the changed text layers as PNG sequences in `layers/png/`; the .mov clips, layers.json
and the README for editors are updated only where `layers/png/` and `layers/mov/` have all been made (below).
See `edit/HOW_TO_EDIT_TEXT.md`.

## Folder layout

The layout is the one the scripts expect: the pipeline folder (this one) holds `assets/`, `numbers/`,
`edit/`, `render/`, `layers/`, and also the run data `car2/` and `validate_refinement.*`.

| path | what it is |
|---|---|
| `car2/car_run.py` | the CFD run: car on the rolling road, Bouzidi walls, rotating wheels, regularized + LES, per-part forces |
| `car2/runs/s40_re2750/` | the video's run (Size 40): `summary.json`, `history.npz` (force history), `geometry.npz`, `run.log` |
| `car2/runs/s30_re2750/` | the Size 30 check of the same case: same four files |
| `car2/runs/s40_re5500/summary.json`, `car2/runs/s40_re11000/run.log`, `car2/runs/LADDER_DONE` | records of the rejected higher-Re runs (numbers.md reports them) |
| `validate_refinement.json`, `.log` | the sphere refinement check (beat 6) |
| `assets/build_assets.py` | builds the scene from the run: car mesh, normals, AO, part labels, surface Cp, tracer paths, road shadow, voxel still points |
| `assets/README.md` | what each asset file holds (written by build_assets.py) |
| `assets/*.json` | the small asset descriptions (`car_meta`, `checks`, `tracers`, `scene`, `road_shadow`); the binary assets are not here |
| `numbers/compute_numbers.py` | every on-screen number and string, the layout boxes and the frame plan |
| `numbers/numbers.json`, `text.json`, `readout.json`, `style.json`, `equation.png`, `numbers.md`, `headlines.md` | its outputs, as used for the posted video |
| `edit/copy.json` | every on-screen word (templates; `{key}` is filled from numbers.json) |
| `edit/copytext.py`, `edit/HOW_TO_EDIT_TEXT.md`, `edit/verify_layers_2d.py` | template filler, the guide to changing wording, the 2D layer check |
| `edit/apply_wording.py`, `edit/copy_status.md` | one command after a wording edit; what every entry shows now (generated) |
| `render/car.html` | the three.js page: `window.renderFrame(f, opts)`, `?layer=` modes for the 3D layers |
| `render/capture.mjs` | Chromium capture: `frames3d/`, `masks/`, `meta/`, `scene_info.json` |
| `render/capture_layers.mjs`, `layer_matte.py`, `render_layers_3d.sh` | the 3D layers (straight-alpha PNG sequences) |
| `render/compose.py` | text and graphics over frames3d (`frames/`), or as separate layers (`--layers`), or text cards (`--cards`) |
| `render/text_inputs/`, `render/make_text_inputs.py` | what the text layers follow from the 3D render (arrow and inset positions, the car mask on the Air-label frames, legend colours), cut from the capture folder |
| `render/check_layout.py` | margin, band, overlap and hold checks of the composed frames (must print PASS) |
| `render/encode.sh` | H.264 encode (libx264 slow, CRF 17, High, yuv420p, faststart) |
| `render/make_stills.py`, `compose_voxel.py`, `voxshot.mjs` | approval stills, review frames and the voxel still |
| `render/stack_3d.py`, `write_layers_3d_json.py` | the 3D layer check and `layers/layers_3d.json` |
| `render/package.json`, `package-lock.json` | three.js 0.169 (`npm install` in `render/`) |
| `layers/layers.json` | the manifest of all layers: order, spans, files, re-render commands, checks |
| `layers/README_EDITING.md` | for editors: what each layer is, how to import, what to change where |
| `layers/stack.py` | stacks the layers and compares every frame with the finished video |
| `layers/make_movs.py`, `make_timeline.py`, `timeline/make_absolute.py` | the ProRes 4444 clips, the Premiere / FCPXML / OTIO timelines, and absolute-path copies of them |
| `layers/make_zip.py` | the download for editors, `layers/aero_f1_layers.zip` |
| `layers/build_layers_json.py`, `build_readme_editing.py`, `layers_3d.json`, `layers_2d.json`, `logs/` | how layers.json and README_EDITING.md are made, and their inputs |

## What is not in the repo

| missing | size | how to make it |
|---|---|---|
| `car2/runs/s40_re2750/mean_fields.npz` | 61 MB | the Size 40 run, below (wall time 86 min on 4 cores, from its summary.json) |
| `car2/runs/s30_re2750/mean_fields.npz` | 26 MB | the Size 30 run, below (35 min) |
| `car2/runs/*/ckpt.npz` | 242-572 MB each | written by the runs; not needed by the video |
| `assets/*.f32`, `*.u32`, `*.u8`, `*.i32`, `road_shadow.png` | about 46 MB | `(cd assets && python3 build_assets.py)` |
| `numbers/fonts/Inter-Bold.otf`, `numbers/check/` | | written by compute_numbers.py (the font is copied from the system) |
| `render/node_modules/` | 30 MB | `(cd render && npm install)` |
| `render/<render>/frames3d, masks, meta, frames`, MP4s | about 1.1 GB | capture.mjs, compose.py, encode.sh, below |
| `layers/png/`, `layers/mov/`, `layers/timeline/*.xml, *.fcpxml, *.otio`, `layers/text_cards/`, the zip | about 1 GB, 1.9 GB | the layer commands, below |
| `render/vox/voxel_raw.png` | 1.2 MB | `voxshot.mjs` (run by `make_stills.py --voxel`) |

Not in this repo at all, read from outside:

- `numbers/compute_numbers.py:60` reads the text style (sizes, stroke, timing) from the galaxy video's source,
  `/home/user/nathan-w123/galaxy-collision-sim/render` (the `galaxy-collision-sim` repository). Without it
  a full compute_numbers.py run stops; the committed `numbers/style.json` is its last output, and
  `--wording-only` (used by `edit/apply_wording.py`) reads that file instead.
- The font is `/usr/share/fonts/opentype/inter/Inter-Bold.otf` (Debian/Ubuntu package `fonts-inter`),
  `numbers/compute_numbers.py:61` and `style.json` `font.file` (compose.py reads that path); both fall back to
  `numbers/fonts/Inter-Bold.otf` if the system file is missing.
- Node with Playwright and its Chromium (`require('playwright')`, falling back to
  `/opt/node22/lib/node_modules/playwright` in `render/capture.mjs`, `capture_layers.mjs`, `voxshot.mjs`).
- The car geometry `samples/stl/make_tunnel_car.py` and `tunnel_car.stl`, and the `aero` package: found in
  this repository by walking up from the scripts (see "Paths").

## Regenerate everything

Run from this folder. Times are the measured ones (4 shared CPU cores).

```bash
# 1. the runs (needs the aero package of this repo; numba)  -- 86 min and 35 min
(cd car2 && python3 car_run.py --size 40 --re 2750 --u0 0.1 --steps 12000 --out runs/s40_re2750_new)
(cd car2 && python3 car_run.py --size 30 --re 2750 --u0 0.1 --steps 9000  --out runs/s30_re2750_new)
#    car_run.py appends to an existing run.log and writes its other files over the old ones, so use a new folder,
#    then move mean_fields.npz (or the whole folder) into runs/s40_re2750 and runs/s30_re2750.
#    A re-run was not checked for bit-identical results; the committed summary.json / history.npz
#    are the ones the video used.

# 2. assets from the Size 40 run (mean_fields.npz, geometry.npz, summary.json) -- full build not timed here;
#    the stages cp, shadow_compose, tracers and scene took about 20 s
(cd assets && python3 build_assets.py)            # or name stages: mesh ao cp shadow tracers voxels scene

# 3. numbers, wording, layout (about 2-6 s); prints "layout checks N/N ok"
(cd numbers && python3 compute_numbers.py)

# 4. the 3D frames, the text, the check, the video
(cd render && npm install)
(cd render && node capture.mjs out all)           # frames3d, masks, meta: about 11 min
(cd render && python3 compose.py out all)         # frames/: about 2 min
(cd render && python3 compose.py out all --layout-only && python3 check_layout.py out)   # must print PASS
(cd render && ./encode.sh out out/aero_f1_4x5.mp4)                                      # about 30 s

# 5. the editable layers (see layers/README_EDITING.md)
(cd render && ./render_layers_3d.sh)              # 3D layers + 2 alternates: 43 min for all 8 passes
(cd render && python3 write_layers_3d_json.py)    # layers/layers_3d.json
(cd render && python3 make_text_inputs.py out)    # render/text_inputs: what the text layers follow
(cd render && python3 compose.py text_inputs all --layers ../layers/png)   # 17 text layers: 245 s
(cd render && python3 compose.py text_inputs --cards ../layers/text_cards) # 3 s
(cd layers && python3 build_layers_json.py)
(cd layers && python3 stack.py --ref ../render/out/frames)          # stack check: 220 s, 3 workers
(cd layers && python3 make_movs.py)                                 # 25 ProRes 4444 clips: 340 s, 1.9 GB
python3 -m venv otio && otio/bin/pip install opentimelineio otio-fcp-adapter otio-fcpx-xml-adapter
(cd layers && ../otio/bin/python make_timeline.py)                  # timeline/: .otio, Premiere XML, FCPXML
(cd layers && python3 build_readme_editing.py)
(cd layers && python3 make_zip.py)                                  # the download for editors
```

`render/out` stands for any capture folder name. The 2D layers follow the 3D render they are made from
(arrow and inset positions from `meta/`, car masks, colours from `scene_info.json`), so make both from the
same render.

## Paths

- The capture scripts serve this folder over HTTP; `render/car.html` loads `../assets/` (or `?assets=`),
  `../numbers/text.json`, and three.js from `render/node_modules/`.
- `compose.py` reads `../numbers/*`, `../edit/copy.json` and the render folder it is given.
- `numbers/compute_numbers.py` and `assets/build_assets.py` look for the run data (`car2/`,
  `validate_refinement.*`) in the pipeline folder; if there is no `car2/` there they use its parent (the
  layout the video was made in, `<scratchpad>/video` next to `<scratchpad>/car2`). They find
  `samples/stl/` by walking up to this repository, falling back to `/home/user/Aero`.
  `car2/car_run.py` finds the `aero` package the same way. `compute_numbers.py` is the same file in both
  layouts. In `build_assets.py` (lines 44-47) and `car_run.py` (lines 33, 39, 40) seven path lines were
  changed from absolute paths for this copy, without changing the line count.
- Tested in a copy of this folder (with the galaxy style path pointed at a missing folder):
  `python3 edit/apply_wording.py` with no wording change left every committed file byte-identical; with the
  headline and `word.lift` changed it re-rendered exactly the three affected text layers (10, 17, 24), byte-identical
  to the same edit made in the build folder, and skipped the clips and layers.json as described above.
  The committed numbers outputs are the ones `--wording-only` writes: text.json, readout.json, equation.png and
  headlines.md are byte-identical to the posted video's; numbers.json and numbers.md differ from the build's
  only in three `source` fields (`assets/...` instead of `video/assets/...`), style.json only in `font.copy`
  (now a relative path). Earlier, with the missing data linked in, capture.mjs rendered frames 150 and 450
  with frames3d, masks and meta identical to the video's. build_assets.py and car_run.py were not run (only
  their path lines were evaluated).
- Absolute paths left in place: `numbers/compute_numbers.py:60` (galaxy style source) and `:61` (font);
  the Playwright fallback in the three `.mjs` capture scripts; the stack check's default reference in
  `layers/stack.py` and `render/stack_3d.py` (pass `--ref`) and the reference named in
  `render/write_layers_3d_json.py` and `layers/build_layers_json.py`; records of the original build in
  `layers/*.json`, `layers/README_EDITING.md`, `layers/logs/`, `assets/` and `render/text_inputs/source.json`,
  which name the session folder the video was made in
  (`/tmp/claude-0/s/085857966881/scratchpad/video`); read those as this folder.
