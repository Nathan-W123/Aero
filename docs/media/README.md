# Media

Screenshots, animations and graphs of Aero made for the portfolio site
(nathan-w123/Website, `public/projects/aero/`), at commit `b04d414` of this
branch. Runs were made in the browser UI (`python3 webui.py`) on 4 CPU cores,
captured with headless Chromium on a virtual clock so animations are smooth.

| File | What it is | How it was made |
|---|---|---|
| `aircraft_wake_orbit.{mp4,webm,webp}` | `samples/stl/tunnel_plane.stl` in a 144×72×96 tunnel, Wake view (\|u − U∞\|) replayed as a time-lapse while the camera orbits (ping-pong loop) | 3D, mesh, orientation "as in the file", Size 48, regularized, D3Q19, Re 100, 4,000 steps |
| `webui_aircraft_3d.png` | The full UI on that run | Same run, 2× pixel density |
| `webui_cylinder_smoke.{mp4,webm}` | The full UI on a 2D cylinder, smoke advected through the solved field | 2D cylinder r 20, 400×200, Re 100, BGK, 24,000 steps: Cd 1.6552 ± 0.0103 |
| `webui_cylinder_re100.png` | The same run, still | |
| `cylinder_smoke_orbit.mp4` | The viewport alone on that case, smoke while the camera orbits (ping-pong loop) | Re-run at `017cd7f`, same settings, 1.5× pixel density |
| `sphere_drag_confinement_refinement.png` | Sphere drag above Schiller–Naumann vs blockage (Re 20, Re 100), and local refinement cost vs Cd | Numbers from commits 54b92ba, 89dec89, 7b17774, b04d414 |
| `cpu_throughput.png` | MLUPS before / after the tiled, fused kernels | Numbers from commit fa7c70f |
| `f1_car_lift.mp4` | The LinkedIn video: `samples/stl/tunnel_car.stl` on the rolling road, 23.5 s, scaled to 720 × 900 (the recorder writes 1080 × 1350) | `python3 tools/record_video.py docs/media/f1_car_story.py`: 3D, 384 × 80 × 128, Re 1,000, regularized + LES, 5,000 steps in 49 min: Cd 1.70 ± 0.01, Cl +0.57 ± 0.06 (it lifts) |

## How the LinkedIn videos are made

The social videos (4:5, 1080 × 1350, 30 fps, H.264) are recorded from Aero's
own browser 3D viewer by `tools/record_video.py`. Every frame of flow is a
screenshot of the real tool after a real run. Nothing is rendered separately
for the video.

```
python3 tools/record_video.py -o demo.mp4              # built-in demo: the default sphere, 8 s
python3 tools/record_video.py story.py -o car.mp4      # a storyboard: STORYBOARD in a .py, or a .json
python3 tools/record_video.py story.py --case case.json -o car.mp4   # the same storyboard, another case
python3 tools/record_video.py story.py --stills        # first, middle and last frame of each beat; no video
python3 tools/record_video.py story.py -o car.mp4 --resume       # finish a capture that stopped part way
python3 tools/record_video.py story.py -o car.mp4 --encode-only  # encode the frames on disk again; no run
```

It writes the video, its frames (`car_frames/`), a contact sheet with one
frame a second (`car_contact.png`, for review), the run's numbers
(`car_run.json`: the case, the coefficients with their 95% uncertainty, the
setup), the run's last field as the viewer received it (`car_field.bin`, to
check what a caption says about the flow) and the web UI's log. It needs the project's dependencies (NumPy,
Matplotlib, Numba), Playwright with a Chromium (`playwright install chromium`,
or one under `PLAYWRIGHT_BROWSERS_PATH`), ffmpeg, and the Inter, Inter Display
and JetBrains Mono fonts installed system-wide. The overlays name these fonts.

What the script does, in order:

1. It starts `webui.py` on a free port and opens it in headless Chromium,
   with WebGL2 in software (SwiftShader, so no GPU is needed) and a
   1080 × 1350 window at device scale 1.
2. It fills in the property grid from the storyboard's `case` (by element id:
   `mode`, `shape`, `re`, `nx`, `steps`, `refine`, `mesh_size` …), uploads the
   STL if there is one, presses Run and waits. Progress is printed and nothing
   times out, so an hour-long 3D run is fine. Overlay fields and their
   formats are checked before the run starts, so a typo fails in seconds
   rather than after the hour. Once the run is done, every field must have a
   value before the capture starts, so a missing number stops the recording
   instead of showing a dash in the video.
3. It hides the whole UI except the 3D view, stretches the view to the window
   and pins its render scale at 1 (and checks the view draws at
   1080 × 1350). The view otherwise drops its resolution when frames run
   slow, which they always do in software.
4. It plays the storyboard on Playwright's virtual clock (`page.clock`). The
   clock is installed before the page loads and paused once the page is up.
   Each frame moves it on by exactly 1/30 s and runs exactly one animation
   frame at that time. Software WebGL takes seconds to draw a frame, but
   the smoke still moves 1/30 s per frame, so the motion in the video is
   even and plays at the viewer's own speed. The wake and vorticity replays
   are set frame by frame from the storyboard, so they never loop back to
   the start on their own. Before frame 1 the smoke runs on for `preroll`
   seconds (10 by default) at a tenth of the size, so the first frame
   already shows the flow formed, and two looks at the picture a second
   apart check that the smoke is drawn and moving.
5. It screenshots every frame to PNG and encodes them with ffmpeg: libx264,
   yuv420p, CRF 18, preset slow, BT.709, `+faststart`. A frame may take as
   long as it needs: there is no screenshot timeout. A lost WebGL context or
   an error on the page stops the recording rather than filling it with
   blank frames.

**If a capture stops** (a crash, Ctrl-C, or `kill` of the recorder's PID,
which stops the web UI and its run too), the frames already written are
kept. Each is written whole or not at all. `--resume` runs the case again,
checks that the run gives the same field (by its SHA-256) and the same
overlay numbers as the frames on disk, steps quickly through those frames at
a tenth of the size and captures only the missing ones. This works because
the solver is deterministic: two runs of the demo gave bit-identical fields
and coefficients. The page's random numbers are seeded and frame times count
from a fixed origin, so the resumed frames match the ones a single
uninterrupted capture would have drawn. In a test, the demo was stopped with
SIGTERM at frame 45 and finished with `--resume`. All 240 frames were
pixel-identical to an uninterrupted capture, and the MP4 was byte-identical.
`--encode-only` encodes the frames on disk again, after checking that none
are missing. Every invocation except `--encode-only` runs the case again
(jobs live only in the web UI it starts), so **quote the numbers in the
caption from the recording's own `car_run.json`**, not from a pilot run.

Cost on this machine (4 CPU cores, no GPU): about 2.9 s per frame of 3D view
at 1080 × 1350 for the 96 × 48 × 48 sphere, and 0.15 s per frame of a card
that covers it. The 8 s demo took 10 minutes, plus 20 s for its run. At the
car tunnel's size (384 × 80 × 128, the sample car on the rolling road,
camera at zoom 2.2), a frame of 3D view took 3.7 s. 20 s of video is 600
frames, so about 40 minutes on top of the run. The F1 video, with its
closer shots, took 6.3 s per frame of 3D view: 52 minutes to capture its
705 frames after a 49-minute run. Budget an hour or more: the cost
changes with the framing (a ray marches in half-cell steps through the
whole tunnel), with the smoke, and with whatever else is using the cores.
`--stills` captures three frames per beat at full size and steps the rest
at a tenth of the size, in about 0.1–0.4 s per frame. Use it to check
framing and text before a full render. At the end the recorder prints its
seconds per frame, split into frames of 3D view and frames of a card.

**Storyboards.** A storyboard is a list of beats. Each beat has a
`duration`; a `view` (`smoke`, `wake`, `vorticity`, or `null` for a
full-frame card; left out, the view goes on from the beat before); a camera,
fixed or `from`/`to` and eased (`{yaw, pitch, zoom, target}`, where `target`
is the point looked at as fractions of the tunnel's x, y, z); and an
`overlay` in HTML.

- **Replay.** For wake and vorticity, `replay` says which of the run's
  saved fields each frame shows, as fractions of the way through them:
  `[from, to]` plays that stretch over the beat, `start` or a single
  fraction plays on at the viewer's own rate (8 fields a second) and holds
  the last one, and `last` (the default) holds the final field. Fraction 0
  is step 0, before the flow has started, which is an empty wake. The
  recorder prints how many fields the run saved, and says when a beat would
  open on the empty tunnel or hold the last field for long. The server keeps
  at most 48 MB of fields, so a big tunnel saves fewer of them (about 36 at
  384 × 80 × 128), and `[from, to]` spreads them over the beat.
- **Overlay classes.** The recorder's stylesheet gives the overlays their
  classes: `top` / `bottom` / `middle` blocks, a soft white `panel` behind
  dark text, `kicker`, `headline` (78 px), `caption` (42 px), and number
  `chip`s (`label` over `value`). Cards use `card`, `brand`, `tagline`,
  `repo` and `chart`.
- **Bar chart.** `bar_chart()` draws a small inline-SVG bar chart for a
  validation card, measuring its text in the real fonts. Text too long to
  fit is an error, not clipped. In a JSON storyboard, give it as a value:
  `"values": {"chart": {"bar_chart": {"rows": [["Near the body", 6, "5–7×", true], …]}}}`
  and put `{{chart}}` in the card.
- **Numbers from the run.** `{{cd:.3f}}`, `{{cd_sem95:.3f}}`,
  `{{downforce:.3f}}` and `{{downforce_sem95:.3f}}` (that is −C<sub>l</sub>,
  with y up), `{{re}}`, `{{grid}}` and `{{repo}}` put in numbers from the
  run, so the chips always match the run in the video. Set `repo` in
  `values` if the checkout's origin is a proxy or a mirror. The recorder
  refuses to guess it from an IP address.
- **Fades.** A beat's overlay fades over 0.3 s at its boundaries. It does
  not fade into the first frame, out of the last, or between beats whose
  overlays are identical. `overlays` (a list of `{from, to, overlay}` in
  seconds of the video) are timed independently of beats. Use them for a
  chip that stays on screen while the view changes, or a line that comes in
  part way through a beat. The 3D view itself cuts at beat boundaries.

The full format is in the script's docstring.

**What is on screen.** Smoke is dye carried through the run's *final*
velocity field on the GPU and coloured by |u − U∞|. For a steady flow that is
the flow itself. For an unsteady flow it is one snapshot of the field, not its
history. Near the body the dye moves slowly, so the wake behind a car and
the gap under it fill later than the free stream, which crosses the tunnel
in 4 s. Give a car a longer `preroll` than the default (pre-roll frames are
cheap). Wake and vorticity replay the fields the run saved as it went, one
per chunk, as a time-lapse that crossfades between them. Bodies are drawn
from the voxel mask the solver uses, so curved surfaces look stepped at the
grid's resolution (the sphere's surface looks like a golf ball). Expect an
expert audience to notice. The numbers are the run's means over the second
half of the run, ± 95% statistical uncertainty.

**The rules the posts follow** (they worked for the tower and galaxy
re-posts):

- 4:5 or square, 15–25 s.
- The first frame already shows the body with the flow formed, with a
  headline over it.
- Something new every 2–3 s: a beat is 2–3 s.
- The video ends on a card with the Aero name and the repo.
- The caption describes what the video shows. Version 2's caption described
  a sphere while the video showed a cylinder.
- The numbers in the caption are the ones in the video, from its
  `_run.json`.
