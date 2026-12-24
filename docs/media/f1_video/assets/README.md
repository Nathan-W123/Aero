# Scene assets for the Aero F1 video

Built by `build_assets.py` in this directory (re-runnable: `python3 build_assets.py`,
or one stage: `mesh ao cp shadow tracers voxels scene`; about 2.5 min on one core).
Every number below is read from `checks.json`, which the script writes; `DONE` is
touched only when the gate in the `scene` stage passes (gate: OK).

Inputs (read only): the Size-40 run `/tmp/claude-0/s/085857966881/scratchpad/car2/runs/s40_re2750` (`mean_fields.npz`,
`geometry.npz`, `summary.json`), the driver `/tmp/claude-0/s/085857966881/scratchpad/car2/car_run.py` (`PARTS`,
`FLOOR_LOFT`, `build_geometry`), the car SDF `/home/user/Aero/samples/stl/make_tunnel_car.py`
and, for one check only, `/home/user/Aero/samples/stl/tunnel_car.stl`.

## Conventions

- Metres, STL axes: x downstream (car nose at x = 0), y up (road at y = 0), z across. Little-endian.
- Solver placement: grid = s * mm + off with s = 0.020000001 cells/mm,
  off = [70.414056, 0.0, 64.000027]; lattice node index i sits at grid i + 0.5, so
  node = 1000 s m + off - 0.5. One cell = 0.050000 m.
- Car bbox [-0.0, 0.0, -1.0] .. [5.5, 0.9564, 1.0] m.
- One time mapping for everything that moves: S = 360 lattice steps per video second
  (12 steps per frame at 30 fps). The free stream (u0 = 0.1) and the rolling
  road move at 1.8000 m per video second = 0.0600 m per frame; the car
  length (5.5 m) takes 3.06 s. Wheels (if rotated): 5.000 rad per
  video second about the axles x = 1.05 / 4.65 m, y = 0.36 m.

## Files

| file | contents |
|---|---|
| `car_meta.json` | vertex_count 418,940, index_count 2,513,724 (837,908 triangles), bbox, parts, cp_range_suggested [-0.75, 0.75] (also cp_range_tight [-0.6, 0.15], per-part Cp and AO percentiles) |
| `car_pos.f32` | float32 (V, 3) vertex positions, m |
| `car_nrm.f32` | float32 (V, 3) unit normals from the SDF gradient |
| `car_idx.u32` | uint32 (T, 3) triangles, counter-clockwise seen from outside (three.js front faces) |
| `car_part.u8` | uint8 (V) index into `parts` = ['front_wing', 'rear_wing', 'suspension', 'wheels', 'floor+diffuser', 'body'] (3 = wheels: matte tyres) |
| `car_ao.f32` | float32 (V) baked ambient occlusion, 1 = open, 0 = fully occluded |
| `car_cp.f32` | float32 (V) time-averaged surface pressure coefficient, relative to the inlet plane (the solver's force reference) |
| `car_cp_local.f32` | extension: float32 (V) display Cp relative to the local far-field static pressure Cp_ff(x), tyre-road wedge faded to 0 (see below); range [-0.4, 0.4] |
| `road_shadow.png` | 8-bit grey 1024 x 448, 1 = unshadowed; mapping in `road_shadow.json` (and `scene.json`) |
| `road_shadow.json` | x0 -0.5, x1 6.1, z0 -1.45, z1 1.45 m, y_road 0; pixel (row r, col c) is centred at x = x0 + (c + 0.5)(x1 - x0)/width, z = z0 + (r + 0.5)(z1 - z0)/height; with TextureLoader (flipY) u = (x - x0)/(x1 - x0), v = 1 - (z - z0)/(z1 - z0) |
| `road_shadow.f32` | extension: the same image as float32 (height, width), undithered |
| `tracer_pos.f32` | float32 (P, N, 3) = (4234, 230, 3) path samples, m, one per video frame |
| `tracer_speed.f32` | float32 (P, N) \|u\|/U_inf of the mean field at each sample |
| `tracer_alpha.f32` | float32 (P, N) 0..1, every fade and kill included |
| `tracer_phase.i32` | int32 (P, K) = (4234, 3) integer frame phases |
| `tracers.json` | P, N, K, fps, steps_per_second S, trail_frames T = 40, u_inf_m_per_video_s, cell_m, rules, suggested speed colours |
| `voxels_surface.f32` | float32 (9,216, 3) centres of the run's solid cells that touch fluid, m (cube edge = one cell) |
| `wall_points.f32` | float32 (58,144, 3) Bouzidi wall points (fluid node + q e_i), m |
| `scene.json` | y_road_m, car_bbox, domain_bbox_m, cell_m, S, u_inf_m_per_video_s, transform, wheels, shadow mapping |
| `checks.json` | every self-check below, as measured |
| `DONE` | empty; written last, only if the gate passes |

Playback rule (tracers): at video frame f, particle (p, k) is at sample a = (f + phase[p, k]) mod N of
path p; its trail covers samples max(0, a - T) .. a. 690 % 230 == 0, so frame 690 is frame 0
(3 loops of every path per video). Draw each trail sample with its own `tracer_alpha` (times any
taper you like): alpha is 0 at sample 0 and from sample N - 1 - T on, so a trail that wraps is already
invisible; after a kill alpha is 0 and the position is frozen at the last good sample, so a killed
trail drains into that point within T frames. Colour by `tracer_speed` on a diverging map, neutral at
1.0 (free stream); suggested ends slow 0.15 / fast 1.2 (diverging, neutral at the free stream (1.0); slow end = 5th percentile of visible samples, fast end = 99th, rounded outward to 0.05 (the field is mostly slower than U_inf behind the car)). Legend: "slower <- free stream -> faster".

## How each asset is made, and its checks

### Car mesh (`mesh`)
- Marching cubes (scikit-image) on the generator's `car_sdf` sampled every 9 mm
  (625 x 118 x 236), samples offset off the round numbers and mirrored
  about z = 0 exactly as `make_tunnel_car.py` does (the STL used 22.5 mm). Contact-patch vertices
  below 1 mm are put on the road (y = 0), as in the STL.
- Welded (vertices within 1 um merged: 10; degenerate triangles dropped: 20).
  Result: 418,940 vertices, 837,908 triangles (limit 1.5M). Closed and manifold: boundary
  edges 0, non-manifold edges 0, directed-edge duplicates 0
  (consistent winding), 1 connected component, Euler characteristic -14 (genus
  8: suspension, halo and wing loops). Volume 2.451 m^3, area
  27.93 m^2, outward (positive signed volume).
- Normals: central differences of `car_sdf` with a 2.5 mm step, normalised;
  |grad| median 1.000 (the blended SDF is not an exact distance everywhere, so
  only the direction is used); 2 vertices fall back to the area-weighted face normal
  (|grad| < 0.2 or pointing against it); dot with face normals p1 0.976, median
  0.99999.
- Distance to the SDF zero level: |car_sdf| at the vertices mean 0.031 mm,
  p99 0.28 mm, max 4.88 mm (rear-flap leading edge).
- Agreement with `tunnel_car.stl` (150k area-weighted samples each way, exact point-triangle distance):
  STL to new median 0.11 mm, p99 2.85, p99.9 5.27,
  max 10.63 mm; new to STL median 0.11, p99 2.97,
  p99.9 5.76, max 11.26 mm. The STL's own distance from the analytic
  surface reaches 9.78 mm (p99 3.12), at sharp
  creases its 22.5 mm sampling rounds off (sharp creases the 22.5 mm STL rounds off: floor leading edge (x = 1.55 m, STL up to 9.7 mm inside the analytic surface), airbox front (x = 2.95 m), front upper arm root; compare abs_car_sdf_at_stl_samples (the STL's own error) with sdf_at_vertices_mm (this mesh's)). So the max differences are the
  STL's error, not this mesh's. Pass rule: max < the STL spacing 22.5 mm (True) and
  p99.9 < this mesh's 9 mm spacing (True); 0.023% of samples are
  more than 9 mm apart.

### Parts (`car_part.u8`)
The rule `build_geometry` uses for the solver's labels: the first part in `PARTS` order whose SDF is
negative, else the part with the smallest SDF; evaluated 4 mm inside the surface along
the normal (on the surface itself every part SDF is near zero). 1,894 probe points
lie in none of the parts (blend fillets) and take the nearest part. Vertex counts:
front_wing 35,340, rear_wing 33,736, suspension 21,670, wheels 90,534, floor+diffuser 95,082, body 142,578.

### Ambient occlusion (`car_ao.f32`)
SDF AO: normal + 6 directions on a 45-deg cone, distances (0.015, 0.035, 0.07, 0.14, 0.28) m; occlusion = clamp((d cos - sdf)/(d cos)); sdf = min(car_sdf, y - y_road); AO = clamp(1 - 1.25 * weighted mean occlusion), one neighbour-smoothing pass. AO p1 0.00, p5 0.36, median 0.80, p95 1.00;
floor underside median 0.67, upward faces median 0.92; per part median
front_wing 0.79, rear_wing 0.89, suspension 0.78, wheels 0.93, floor+diffuser 0.67, body 0.82. AO < 0.05 on 5,766 vertices:
5,120 on the tyre contact patches (wheel vertices below 60 mm, facing the road) and
646 elsewhere (body 646; within
[[2.715, 0.512, -0.176], [2.99, 0.629, 0.176]] m: the floor of the cockpit opening around the helmet's base).

### Surface pressure (`car_cp.f32`)
rho_inf = 1.0008426 (mean rho over the fluid nodes of plane x index 1 of mean_fields.npz). Cp = ((rho - rho_inf)/3) / (0.5 * 1 * u0^2), u0 = 0.1. Sampled trilinear over fluid nodes only (renormalised), (1.0, 1.5, 2.0, 3.0) cells out along the normal (first that has fluid):
{'1.0': 416222, '1.5': 468, '2.0': 54, '3.0': 236} vertices at each distance; 1,960 vertices with no fluid node in
any of those cells take the nearest fluid node: wheels 1880 within [0.987, 0.0, -0.949] .. [4.722, 0.005, 0.949] m; body 80 within [2.913, 0.601, -0.041] .. [2.936, 0.641, 0.041] m
(the tyre bottoms against the road, and the cockpit opening, which the 50 mm grid fills in). NaN: 0.

| part | vertices | p1 | p5 | median | p95 | p99 | min .. max |
|---|---|---|---|---|---|---|---|
| front_wing | 35,340 | -0.26 | -0.21 | -0.01 | 0.69 | 0.85 | -0.28 .. 1.08 |
| rear_wing | 33,736 | -0.40 | -0.39 | -0.31 | -0.21 | -0.16 | -0.43 .. -0.03 |
| suspension | 21,670 | -0.71 | -0.63 | -0.34 | 0.29 | 0.50 | -0.84 .. 0.61 |
| wheels | 90,534 | -15.36 | -0.97 | -0.41 | 1.22 | 15.94 | -16.57 .. 17.44 |
| floor+diffuser | 95,082 | -0.46 | -0.38 | -0.23 | -0.14 | -0.03 | -0.51 .. 0.14 |
| body | 142,578 | -0.47 | -0.37 | -0.26 | -0.02 | 0.16 | -0.65 .. 0.66 |

The tyre contact patches (wheel vertices below 60 mm, 10,258 vertices) reach
Cp -16.6 .. 17.4: the wedge where the rolling tyre meets the moving
road, three cells of fluid at most. Outside them Cp p1 / p99 = -0.747 / 0.642,
so the suggested display range is [-0.75, 0.75] (rounded outward to 0.25; 3.6%
of all vertices fall outside it and should clamp); a tighter option is [-0.6, 0.15] (5th-95th percentile outside the contact patches, rounded outward to 0.05).
Floor underside median Cp -0.231, exposed floor top side -0.261, body upward faces
-0.250: most of the car sits in suction, so the Cp map will not show the floor as
much bluer than the body. By area: the floor's underside is 4.12 m^2 at mean Cp -0.242, its
exposed top 2.07 m^2 at -0.259 (the rest of its top is covered by the body).

Cross-check of this Cp against the solver's forces: integrating -Cp n dA over each part's faces
(pressure only, no shear; A_ref = 1.450 m^2, the solver's frontal area) gives

| part | Cl from surface Cp | Cl from surface Cp, no contact patches | solver Cl (summary.json) |
|---|---|---|---|
| front_wing | +0.049 | +0.049 | +0.048 |
| rear_wing | -0.015 | -0.015 | -0.026 |
| suspension | -0.023 | -0.023 | -0.037 |
| wheels | +0.728 | +0.154 | +0.308 |
| floor+diffuser | -0.312 | -0.312 | -0.296 |
| body | +0.370 | +0.370 | +0.389 |

so the per-vertex Cp carries the solver's lift split wherever the wall is not the tyre-road wedge
(the wheels' value hangs on the contact-patch extremes, which the solver also feels).

### Display pressure (`car_cp_local.f32`, extension added by the review fixes)
The tunnel is confined (4 m slip ceiling, 6.4 m periodic span, 5.7% blockage) and the static pressure falls along x,
so the air around the car sits below the inlet plane: Cp_ff(x) = -3.5 m: -0.012, 0 m: -0.066, 1 m: -0.104, 2.75 m: -0.166, 4.5 m: -0.198, 5.5 m: -0.200, 8 m: -0.161, 15.6 m: -0.088
((Cp - Cp_ff(x)) * w_tyre; Cp_ff(x) = mean Cp over fluid nodes with |z| > 2.6 m and 2.75 < y < 3.75 m at each x index, linear in x). Inlet-referenced Cp therefore paints almost the whole car the same suction colour.
`car_cp_local.f32` = (Cp - Cp_ff(x)) * w_tyre, with 1 off the tyres; on the tyres smoothstep(0.09, 0.16, y) (the tyre-road wedge fades to 0)
(22,300 tyre vertices faded). Suggested symmetric range [-0.4, 0.4]
(symmetric, max |5th, 95th percentile| of the vertices with w_tyre = 1, rounded up to 0.1). Medians: floor underside -0.069, exposed floor top
-0.079, body upward faces -0.070: the underside is in no more
suction than the top of the car (no ground-effect suction at this resolution and Re). Use it for colour only; forces stay
the solver's (summary.json), and numbers/compute_numbers.py re-references the per-part split the same way.

### Road contact shadow (`road_shadow.png`)
Over x -0.5 .. 6.1 m, z -1.45 .. 1.45 m (6.45 x 6.47 mm texels).
A soft shadow sphere-traced through `car_sdf` toward a mostly overhead light (direction to the light
[-0.195, 0.974, 0.117], penumbra k = 6.0, then blurred 3.0 texels)
and hemisphere AO from the car (17 directions x 5 distances): shade = (1 - 0.6 (1 - shadow)) (1 - 1.0 occlusion),
Gaussian blur 1.2 texels, faded to exactly 1 over the outer 6% (x) / 10% (z) of the texture,
dithered to 8 bits. Measured: min 0.017 (contact patches), under the floor median 0.22,
under the front wing median 0.25, border min 1.0000.

### Tracers
- Field: the run's time-averaged velocity (steps 6000-12000), u = 0 in the solid nodes, trilinear in
  the node grid (z periodic). RK4, 6 substeps per frame (2 lattice steps each).
- Seeds: a rake at x = -0.750 m (0.75 m ahead of the nose), mirrored in z:
  base 1600, low_underfloor 640, front_wing_tips 600, centre_top 400, wheel_wakes 500, rear_wing_tips_backtraced 494 (P = 4234; K = 3 particles per path,
  12,702 in all). The rear-wing-tip group is back-traced: 330 targets per side
  just ahead of the endplates (x = 4.8 m, y [0.5, 1.05] m, |z| [0.34, 0.62] m) are
  integrated backwards (RK4, same field) to the rake; 247 per side arrive (the rest reach the car
  or stall) and land at y 0.16-0.49 m, well below the wing: the air rises over the car.
- Coverage (paths with visible samples in each region; median speed there):
  - under_floor (x 2.1-3.9, y<0.15, |z|<0.7): 218 paths, 11,318 visible samples, speed 0.53 U_inf
  - diffuser_exit (x 4.6-5.3, y<0.45, |z|<0.45): 194 paths, 3,156 visible samples, speed 0.62 U_inf
  - front_wing_tips (x 0-1, ||z|-0.86|<0.12, y<0.5): 448 paths, 3,848 visible samples, speed 0.63 U_inf
  - rear_wing_tips (x 4.9-6.5, ||z|-0.42|<0.12, 0.5<y<1.1): 164 paths, 2,242 visible samples, speed 0.52 U_inf
  - front_wheel_wakes (x 1.5-3, 0.65<|z|<1.05, y<0.75): 644 paths, 19,040 visible samples, speed 0.41 U_inf
- Alpha: smoothstep(0.18, 0.45, |u - U_inf x|/U_inf), 9-frame moving average along the path; smoothstep over the first 8 frames x fade-out over 15 frames ending 40 frames before the path's end (sample N-1-T), so a wrapping trail is invisible; alpha 0 from the first sample within 0.5 cell (25 mm) of the car surface (exact generator SDF, every RK4 substep) or outside x<11.0 m, 0.004<y<3.5 m, |z|<2.9 m; faded over 10 frames before; killed paths keep their last good position from there on.
- Kills: 792 paths reach the car, 1592 leave the useful domain (exit side, within one frame's travel of the limit: {'x_max': 1592, 'y_min': 0, 'y_max': 0, 'z': 0}), 1850 live the full N.
- Nothing outruns the flow: per-frame displacement / (frame length x the largest field speed at the
  two samples and the midpoint) max 1.0108, p99 0.9999 (above 1 by the curvature of the
  speed along the step, at most 1.1%); largest displacement 72.4 mm per frame against
  a field maximum of 73.7 mm per frame (free stream 60.0).
  No visible sample stands still (0 frozen visible samples); alpha changes by at most
  0.161 per frame.
- Never inside the car: 375,273 visible samples (alpha > 0.01), 0 with SDF < 0;
  min SDF at visible samples 25.0 mm, at the 1/4, 1/2, 3/4 points of visible trail segments
  24.0 mm, at any stored sample 25.0 mm (the kill test runs at every
  substep; the closest substep was 19.3 mm, that path is killed there).
- Visible: 38.5% of samples; heads visible per frame 37.9% ..
  39.0% (the phases spread every path's particles evenly, so frame 0 is fully developed).
  Disturbance along the paths: median 0.25; at the rake
  median 0.083, max 0.105 (the bluff car slows the air
  that far ahead, so the ramp starts at 0.18).
- Loop: 690 % N == 0 True; phase rule at f = 0 equals f = 690 True; max alpha at the
  wrap samples (a = 0 and a >= N - 1 - T) 0.0.

### Voxel overlay
`build_geometry(40)` from the driver reproduces the run's solid mask (True, 19,122
solid cells); 9,216 of them touch fluid (6-neighbours; z periodic; the road is not fluid). Wall points:
`aero.lbm.boundary3d.build_surface_links_3d(solid, phi)`, the call the solver makes, with
`Solver3D.link_wall_points`' formula: 58,144 links, the run's n_links 58,144 (True).
|car_sdf| at the wall points median 0.13 mm, p99 8.84,
max 24.1 mm (q interpolates phi linearly along each link).

### File consistency
Sizes match the counts: True; indices < V: True; normals unit to
6.0e-08; AO, alpha in 0..1, phases in 0..N-1, every float finite: True.

| file | bytes |
|---|---|
| `README.md` | 16,494 |
| `build_assets.py` | 86,705 |
| `car_ao.f32` | 1,675,760 |
| `car_cp.f32` | 1,675,760 |
| `car_cp_local.f32` | 1,675,760 |
| `car_idx.u32` | 10,054,896 |
| `car_meta.json` | 5,044 |
| `car_nrm.f32` | 5,027,280 |
| `car_part.u8` | 418,940 |
| `car_pos.f32` | 5,027,280 |
| `checks.json` | 37,484 |
| `road_shadow.f32` | 1,835,008 |
| `road_shadow.json` | 714 |
| `road_shadow.png` | 148,751 |
| `scene.json` | 2,434 |
| `tracer_alpha.f32` | 3,895,280 |
| `tracer_phase.i32` | 50,808 |
| `tracer_pos.f32` | 11,685,840 |
| `tracer_speed.f32` | 3,895,280 |
| `tracers.json` | 2,511 |
| `voxels_surface.f32` | 110,592 |
| `wall_points.f32` | 697,728 |

## Open issues / notes for the renderer
- Cp: colour by `car_cp_local.f32` (local far-field reference, contact wedge faded); `car_cp.f32` keeps the
  inlet-referenced values. The contact-patch extremes are solver values in a 1-3 cell wedge, not a story.
- The per-part Cl split in summary.json is referenced to the inlet plane; most of the floor's -0.30 and the
  body's +0.39 is the tunnel's low ambient pressure acting on the floor's net downward-facing area and the
  body's net upward-facing area (see numbers/numbers.md). Total Cl is unaffected (closed surface) up to the
  tyre contact patches' share.
- Tracer paths caught in mean-flow recirculation (e.g. behind the front wheels) drift from a converged path by
  up to 3 cells over their life with the fixed RK4 step (2 lattice steps); invisible at this scale, not fixed.
- Tracers come from the time-averaged field: they show the mean flow (wake, wheel wakes, wing-tip
  swirl), not instantaneous turbulence.
- Trails use straight segments between per-frame samples; their 1/4, 1/2, 3/4 points were checked
  against the car SDF, but a renderer that splines them should keep the spline within the polyline hull.
