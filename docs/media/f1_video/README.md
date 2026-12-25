# F1 car video: pipeline source

Source for the 23 s LinkedIn video of the F1 car in Aero's wind tunnel (4:5, 1080 x 1350, 30 fps,
690 frames), and for its editable layers. The car is the run of `car2/car_run.py` on the rolling road
(Size 40 grid, plus a Size 30 check). The 3D picture is drawn by `render/car.html` (three.js 0.169) in
headless Chromium, as five layers: the road, its shadow, the car with its pressure colours, the 'Air' arrow
(frames 86-175) and the smoke. The smoke is layer `05_smoke`: white dye carried by the solver's own unsteady
flow, the velocity snapshots of `car2/runs/s40_re2750_unsteady` (the video's run continued from its final
state by `car2/smoke_run.py`), turned into dye particles by `smoke/final/gen_smoke.py` and drawn by
`render/car.html?layer=smoke`. The video's 3D frames are the stack of those layers (`render/stack_smoke_3d.py`);
the text and graphics are drawn over them by `render/compose.py` (PIL). Every number on screen is computed by
`numbers/compute_numbers.py` from the run's own files; every word is in `edit/copy.json`.

What the video says, as the numbers files give it (`numbers/numbers.md`, `numbers/headlines.md`): at Re 2,750
(a real F1 car at speed: 20-30 million) the car makes lift, Cd 1.95 and Cl +0.39, in a confined tunnel; the
wings make no net downforce (at this Re, on both grids); and the sphere check shows that local refinement
matches refining everywhere to 0.3%. These are not a real F1 car's figures, and the video does not say they are.

This folder holds the source and the small inputs. The large data and every rendered output are not
here; how to make them again is below. `build_deliverables.sh` builds, in order and checking each step, the two
MP4s and the layered export (18 ProRes 4444 clips, timeline files for Premiere, Resolve and Final Cut with 16
tracks, a zip and its upload parts); the export is described in `layers/README_EDITING.md`.

**Changing the wording works from this folder alone** (no CFD data, no 3D render, no Chromium): edit
`edit/copy.json`, then run `python3 edit/apply_wording.py`. It refills the templates with the committed
numbers (`numbers/compute_numbers.py --wording-only`, which needs only `numbers/numbers.json` and
`car2/runs/s40_re2750/summary.json` + `history.npz`; it also re-reads the two rejected runs' `history.npz` for
two entries that are not on screen), checks the layout, and re-renders the text layers that changed from
`render/text_inputs/` (what the text follows from the 3D render). On a fresh clone that gives the numbers
outputs and the changed text layers as PNG sequences in `layers/png/`; the .mov clips, layers.json and the
README for editors are updated only where `layers/png/` and `layers/mov/` have all been made (below).
See `edit/HOW_TO_EDIT_TEXT.md`.

## Folder layout

The layout is the one the scripts expect: the pipeline folder (this one) holds `assets/`, `numbers/`,
`edit/`, `render/`, `layers/`, `smoke/`, and also the run data `car2/` and `validate_refinement*`.

| path | what it is |
|---|---|
| `car2/car_run.py` | the CFD run: car on the rolling road, Bouzidi walls, rotating wheels, regularized + LES, per-part forces |
| `car2/smoke_run.py` | the smoke run: the Size 40 run continued from its final state (step 12,000) with the same solver, writing one cropped velocity snapshot per video frame (12 lattice steps) |
| `car2/runs/s40_re2750/` | the video's run (Size 40): `summary.json`, `history.npz` (force history), `geometry.npz`, `run.log` |
| `car2/runs/s30_re2750/` | the Size 30 check of the same case: same four files |
| `car2/runs/s40_re2750_unsteady/` | the smoke run's record: `manifest.json` (snapshot files, crop, time mapping; gen_smoke.py reads it), `run_info.json`, `run.log`, `progress.json`, `dye_check.json`, `rms_windows.json`. The snapshots are not here |
| `car2/runs/s40_re5500/summary.json`, `history.npz`, `car2/runs/s40_re11000/run.log`, `history.npz`, `car2/runs/LADDER_DONE` | records of the rejected higher-Re runs (numbers.md reports them; the two force histories give the wing Cl in the B5 caveat, not on screen) |
| `validate_refinement.json`, `.log` | the sphere refinement check (beat 6) |
| `validate_refinement_head.json`, `.log`, `validate_refinement_head_source.json` | the same check re-run on the Aero commit the car run used (numbers.json `sphere.head_rerun`, not on screen) |
| `assets/build_assets.py` | builds the scene from the run: car mesh, normals, AO, part labels, surface Cp, tracer paths, road shadow, voxel still points |
| `assets/README.md` | what each asset file holds (written by build_assets.py) |
| `assets/*.json` | the small asset descriptions (`car_meta`, `checks`, `tracers`, `scene`, `road_shadow`); the binary assets are not here |
| `numbers/compute_numbers.py` | every on-screen number and string, the layout boxes and the frame plan |
| `numbers/numbers.json`, `text.json`, `readout.json`, `style.json`, `equation.png`, `numbers.md`, `headlines.md` | its outputs, as used for the final video |
| `edit/copy.json` | every on-screen word (templates; `{key}` is filled from numbers.json) and the element groups that are switched on or off |
| `edit/copytext.py`, `edit/HOW_TO_EDIT_TEXT.md`, `edit/verify_layers_2d.py` | template filler, the guide to changing wording, the 2D layer check |
| `edit/apply_wording.py`, `edit/copy_status.md` | one command after a wording edit (`--check`, `--dry-run`); what every entry shows now (generated) |
| `smoke/final/gen_smoke.py` | the smoke: dye filaments advected (RK4) through the snapshots, written to `smoke/final/data/` (one file per video frame) |
| `render/car.html` | the three.js page: `window.renderFrame(f, opts)`, `?layer=` modes for the 3D layers (`?layer=smoke` reads `../smoke/final/data/`) |
| `render/capture.mjs` | Chromium capture: `frames3d/`, `masks/`, `meta/`, `scene_info.json` (the smoke cut uses its masks, meta and scene_info; its frames3d is replaced by the layer stack) |
| `render/capture_layers.mjs`, `layer_matte.py`, `render_layers_3d.sh` | the 3D layers (straight-alpha PNG sequences); `render_layers_3d.sh` runs the tracer cut's passes |
| `render/stack_smoke_3d.py` | `frames3d/` of a render folder = the stack of the in-stack 3D layers (default order from layers.json), so the video and its layers agree by construction |
| `render/out_guard.py` | refuses an output folder that is or goes through a symlink, or lies in a frozen folder (`video_ref`, the posted runs) |
| `render/compose.py` | text and graphics over frames3d (`frames/`), or as separate layers (`--layers`), or text cards (`--cards`) |
| `render/text_inputs/`, `render/make_text_inputs.py` | what the text layers follow from the 3D render (arrow and inset positions, the car mask on the Air-label frames, legend colours), cut from the capture folder |
| `render/check_layout.py` | car, margin, band, overlap, hold, start, switched-off, drawn, 3D-inset and Air-label-to-arrow checks of the composed frames (must print PASS) |
| `render/encode.sh` | H.264 encode (libx264 slow, CRF 17, High, yuv420p, BT.709 limited range and tagged so, faststart) |
| `render/make_stills.py`, `compose_voxel.py`, `voxshot.mjs` | approval stills, review frames and the voxel still |
| `render/stack_3d.py`, `write_layers_3d_json.py` | the tracer cut's 3D layer check and `layers/layers_3d.json` |
| `render/package.json`, `package-lock.json` | three.js 0.169 (`npm install` in `render/`) |
| `build_deliverables.sh` | the ordered build of every deliverable from an approved render folder (`-h` lists the steps, `--dry-run` checks the inputs and prints every command) |
| `layers/layers.json` | the manifest of all layers: order, spans, files, re-render commands, checks, package status |
| `layers/README_EDITING.md` | for editors: what each layer is, how to import, what to change where |
| `layers/stack.py` | stacks the layers and compares every frame with the finished video (`--ref` defaults to layers.json `reference_frames`) |
| `layers/make_movs.py`, `clip_status.py` | the ProRes 4444 clips; which clips are missing or older than their PNGs |
| `layers/make_timeline.py`, `timeline/make_absolute.py`, `test_make_absolute.py` | the Premiere / FCPXML / OTIO timelines, absolute-path copies of them, and the test of those |
| `layers/make_zip.py`, `verify_zip.py`, `split_zip.py` | the download for editors (`layers/aero_f1_layers.zip`), its check against layers.json and the files, and upload parts under 500 MB with a verified rejoin |
| `layers/build_layers_json.py`, `build_readme_editing.py`, `layers_3d.json`, `layers_2d.json`, `logs/` | how layers.json and README_EDITING.md are made, and their inputs (`logs/pass_smoke.json` is the record of the smoke layer's pass) |

## What is not in the repo

| missing | size | how to make it |
|---|---|---|
| `car2/runs/s40_re2750/mean_fields.npz` | 61 MB | the Size 40 run, below (wall time 86 min on 4 cores, from its summary.json) |
| `car2/runs/s30_re2750/mean_fields.npz` | 26 MB | the Size 30 run, below (35 min) |
| `car2/runs/*/ckpt.npz` | 242-572 MB each | written by the runs. `s40_re2750/ckpt.npz` (step 12,000) is where the smoke run starts: give smoke_run.py a copy |
| `car2/runs/s40_re2750_unsteady/snaps/` | 8.5 GB (1,236 files) | `car2/smoke_run.py`, below (113 min on 4 threads) |
| `car2/runs/s40_re2750_unsteady/ckpt_cont.npz`, `sums_crop.npz`, `history.npz` | 572 MB, 56 MB, 2.4 MB | written by smoke_run.py; not needed by the video |
| `car2/runs/s40_re2750_unsteady/input/` | 572 MB | the copy of `s40_re2750/ckpt.npz` the smoke run started from |
| `car2/runs/s40_re2750_unsteady/stats_crop.npz`, `solid_crop.npy`, `verify.json`, `test_240/` | 49 MB, 1.2 MB, 12 KB, 203 MB | checks of the smoke run made in the build session by scripts that are not in the repo (they also wrote `manifest.json`, `dye_check.json` and `rms_windows.json`); not needed by the video |
| `smoke/final/data/` | 569 MB (693 files) | `(cd smoke/final && python3 gen_smoke.py)`, below |
| `assets/*.f32`, `*.u32`, `*.u8`, `*.i32`, `road_shadow.png` | about 46 MB | `(cd assets && python3 build_assets.py)` |
| `numbers/fonts/Inter-Bold.otf`, `numbers/check/` | | written by compute_numbers.py (the font is copied from the system) |
| `render/node_modules/` | 30 MB | `(cd render && npm install)` |
| `render/<render>/frames3d, masks, meta, frames`, MP4s | about 0.7 GB per render folder | capture.mjs, stack_smoke_3d.py, compose.py, below |
| `layers/png/`, `layers/mov/`, `layers/timeline/*.xml, *.fcpxml, *.otio`, `layers/text_cards/`, the zip, `layers/upload_parts/` | about 1.1 GB, 2.1 GB, 1.5 GB, 1.5 GB | the layer commands and `build_deliverables.sh`, below |
| `render/vox/voxel_raw.png` | 1.2 MB | `voxshot.mjs` (run by `make_stills.py --voxel`) |

Not in this repo at all, read from outside:

- `numbers/compute_numbers.py:67` reads the text style (sizes, stroke, timing) from the galaxy video's source,
  `/home/user/nathan-w123/galaxy-collision-sim/render` (the `galaxy-collision-sim` repository). Without it
  a full compute_numbers.py run stops; the committed `numbers/style.json` is its last output, and
  `--wording-only` (used by `edit/apply_wording.py`) reads that file instead.
- The font is `/usr/share/fonts/opentype/inter/Inter-Bold.otf` (Debian/Ubuntu package `fonts-inter`),
  `numbers/compute_numbers.py:68` and `style.json` `font.file` (compose.py reads that path); both fall back to
  `numbers/fonts/Inter-Bold.otf` if the system file is missing.
- Node with Playwright and its Chromium (`require('playwright')`, falling back to
  `/opt/node22/lib/node_modules/playwright` in `render/capture.mjs`, `capture_layers.mjs`, `voxshot.mjs`).
- ffmpeg and ffprobe (`render/encode.sh`, `layers/make_movs.py`, the checks in `build_deliverables.sh`).
- A Python with `opentimelineio`, `otio-fcp-adapter` and `otio-fcpx-xml-adapter` for the timelines:
  `build_deliverables.sh` uses `$OTIO_PY`, by default `../_pkg_work/otio_venv/bin/python` (the build
  session's venv next to the pipeline folder), so set `OTIO_PY=<that python>` here.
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

# 1b. the smoke run: the Size 40 run continued from step 12,000, one snapshot per video frame -- 113 min
mkdir -p car2/runs/s40_re2750_unsteady_new/input
cp car2/runs/s40_re2750/ckpt.npz car2/runs/s40_re2750_unsteady_new/input/ckpt_step12000_copy.npz   # smoke_run.py refuses the original
(cd car2 && NUMBA_NUM_THREADS=4 python3 smoke_run.py --src-ckpt runs/s40_re2750_unsteady_new/input/ckpt_step12000_copy.npz \
    --out runs/s40_re2750_unsteady_new --n-snaps 1235 --crop 16,112,0,48,40,304)
#    then move its snaps/ into runs/s40_re2750_unsteady/: the committed manifest.json describes them (1,236 files,
#    video frame f = snapshot 500 + f), and gen_smoke.py reads snaps/ next to the manifest when the path the
#    manifest names (the build session's) does not exist. Not checked for bit-identical snapshots.

# 2. assets from the Size 40 run (mean_fields.npz, geometry.npz, summary.json) -- full build not timed here;
#    the stages cp, shadow_compose, tracers and scene took about 20 s
(cd assets && python3 build_assets.py)            # or name stages: mesh ao cp shadow tracers voxels scene

# 3. numbers, wording, layout (about 2-6 s); prints "layout checks N/N ok"
(cd numbers && python3 compute_numbers.py)
#    a full run needs the galaxy style source (above); numbers.json sphere.run_date is the file time of
#    validate_refinement.json, which a clone does not keep (not on screen)

# 4. the smoke particles from the snapshots (205 s)
(cd smoke/final && python3 gen_smoke.py)          # smoke/final/data/: one file per frame, meta.json, nozzles.json, gen_log.json

# 5. the 3D layers (see layers/README_EDITING.md) and the text layers
(cd render && npm install)
(cd render && node capture.mjs out all)           # masks/, meta/, scene_info.json (and a frames3d/ that step 6 replaces): 92 s for the last one
(cd render && for p in background_road road_shadow car arrow; do node capture_layers.mjs $p span; done)   # layers 01-04: 16 min
(cd render && node capture_layers.mjs smoke all)  # 05_smoke: 30 min
(cd render && for p in inset car_gloss car_cp; do node capture_layers.mjs $p span; done)   # 06 (switched off) and the 2 alternates: 15 min
(cd render && python3 make_text_inputs.py out)    # render/text_inputs: what the text layers follow
(cd render && python3 compose.py text_inputs all --layers ../layers/png)   # the text layers
(cd render && python3 compose.py text_inputs --cards ../layers/text_cards)

# 6. the video and the package
(cd render && python3 stack_smoke_3d.py out all)  # frames3d/ = the stack of the in-stack 3D layers: about 70 s
(cd render && python3 check_layout.py --inset-only out)   # PASS: no underside panel while b5.inset is off
(cd render && python3 compose.py out all)         # frames/: 67-126 s measured
(cd render && python3 compose.py out all --layout-only && python3 check_layout.py out)   # must print PASS
OTIO_PY=<python with opentimelineio> ./build_deliverables.sh --render out
#    about 22 min: layers.json, both MP4s (encode.sh), 18 clips, the timelines (16 tracks), the stack checks of
#    the PNGs and the clips, README_EDITING.md, the zip and its upload parts; it stops at the first failing step
```

`render/out` stands for any capture folder name. The 2D layers follow the 3D render they are made from
(arrow and inset positions from `meta/`, car masks, colours from `scene_info.json`), so make both from the
same render. The final video was built from `render/final_text`, whose `meta`, `masks` and `scene_info.json`
come from the capture folder `render/final_smoke` (`edit/HOW_TO_EDIT_TEXT.md` section 4).

## Paths

- The capture scripts serve this folder over HTTP; `render/car.html` loads `../assets/` (or `?assets=`),
  `../numbers/text.json`, `../smoke/final/data/` (`?layer=smoke`), and three.js from `render/node_modules/`.
- `compose.py` reads `../numbers/*`, `../edit/copy.json` and the render folder it is given.
- `numbers/compute_numbers.py`, `assets/build_assets.py` and `smoke/final/gen_smoke.py` look for the run data
  (`car2/`, `validate_refinement*`) in the pipeline folder; if there is no `car2/` there they use its parent
  (the layout the video was made in, `<scratchpad>/video` next to `<scratchpad>/car2`). They find
  `samples/stl/` by walking up to this repository, falling back to `/home/user/Aero`.
  `car2/car_run.py` and `car2/smoke_run.py` find the `aero` package the same way. `compute_numbers.py` is the
  same file in both layouts. In `build_assets.py` (lines 44-47), `car_run.py` (lines 33, 39, 40),
  `gen_smoke.py` (lines 55, 58) and `smoke_run.py` (lines 42, 46-48) the path lines were changed from absolute
  paths for this copy, without changing the line count; `smoke_run.py`'s frozen folders (it never writes into
  them) are `runs/s40_re2750` and `runs/s30_re2750` next to it. `gen_smoke.py` line 306 also reads the
  snapshots from `snaps/` next to `manifest.json` when the path the manifest names does not exist.
- Tested in a git worktree of the previous commit with this folder copied over (with the galaxy style path
  missing): `python3 numbers/compute_numbers.py --wording-only` rewrote equation.png, numbers.json, numbers.md,
  headlines.md, readout.json, text.json and edit/copy_status.md byte-identical to the committed files (style.json
  is read, not written) and added only `numbers/check/text_preview.png`; `python3 edit/apply_wording.py
  --dry-run` reported "No text layer changed". The path lines of gen_smoke.py and smoke_run.py were evaluated in
  both layouts (the build session's gave the same files as before), and `--help` of both ran in this folder,
  reading only. Not run from this copy: the CFD runs, gen_smoke.py, build_assets.py, Chromium and
  build_deliverables.sh.
- Absolute paths left in place: `numbers/compute_numbers.py:67` (galaxy style source) and `:68` (font);
  the Playwright fallback in the three `.mjs` capture scripts; the tracer cut's stack check default reference in
  `render/stack_3d.py` (pass `--ref`) and the reference named in `render/write_layers_3d_json.py`;
  `render/out_guard.py:22` (the build session's scratch folder: it only adds frozen folders, which do not exist
  elsewhere); records of the original build in `layers/*.json`, `layers/logs/`, `assets/`, `numbers/numbers.json`,
  `numbers/style.json`, `render/text_inputs/source.json` and `car2/runs/s40_re2750_unsteady/`, which name the
  session folder the video was made in (`/tmp/claude-0/s/085857966881/scratchpad/video`, its parent for
  `car2/`); read those as this folder.
