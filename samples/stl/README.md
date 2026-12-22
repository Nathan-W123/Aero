# Sample STL meshes

Public-domain test geometry for 3D mesh runs (`--shape mesh`).

| File | Source | Description |
|------|--------|-------------|
| `unit_sphere.stl` | [trimesh](https://github.com/mikedh/trimesh) | Unit sphere (~1 cell diameter), good for Cd benchmarks |
| `unit_cube.stl` | trimesh | 1×1×1 cube |
| `cylinder.stl` | trimesh | Radius 1, height 8 |
| `cube_20mm.stl` | trimesh | 20 mm cube (arbitrary units) |
| `sphere.stl` | [stl-creator](https://github.com/elerac/stl-creator) | ASCII sphere, radius 0.5 |
| `simple_plane.stl` | [simple-plane](https://github.com/RLuckom/simple-plane) | Small toy-style airplane (OpenSCAD) |
| `tunnel_plane.stl` | `make_tunnel_plane.py` (this repo) | Simple aircraft made for the tunnel: one closed surface, thick wings and tail (NACA 0018 / 0020) that survive a coarse grid. Axes are the tunnel's (x downstream, y up, z across): use orientation **as in the file** |
| `tunnel_car.stl` | `make_tunnel_car.py` (this repo) | F1-style open-wheel car made for the tunnel (5.5 m long, 2 m wide over the tyres, mm): one closed surface, every wing element, endplate, arm and the halo at least 100 mm thick, inverted cambered wings, tyres with flat contact patches on y = 0. Axes are the tunnel's (x downstream, y up, z across): use orientation **as in the file** |

Use `--mesh-orient auto` (default) to PCA-align the mesh: stream +x, wingspan +y, thickness +z.

## CLI examples

```bash
# Voxel bounce-back (default)
python3 cli3d.py --shape mesh --stl-path samples/stl/unit_sphere.stl \
  --re 20 --nx 64 --ny 32 --nz 32 --stl-fit 0.25 --steps 500

# Guo IBM boundary
python3 cli3d.py --shape mesh --stl-path samples/stl/unit_sphere.stl \
  --mesh-bc ibm --re 20 --nx 64 --ny 32 --nz 32 --stl-fit 0.25 --steps 500

# Cylinder mesh
python3 cli3d.py --shape mesh --stl-path samples/stl/cylinder.stl \
  --re 100 --nx 80 --ny 40 --nz 40 --stl-fit 0.3 --steps 1000

# Simple airplane
python3 cli3d.py --shape mesh --stl-path samples/stl/simple_plane.stl \
  --re 100 --nx 96 --ny 48 --nz 48 --stl-fit 0.35 --steps 1000
```

## Web UI

1. `python3 webui.py`, open http://localhost:8017
2. Mode **3D**, shape **mesh**, then **Choose…** next to *STL file* -- or drop
   the file anywhere on the page
3. Set **Size** (cells across) and check the preview: parts thinner than a cell
   at that size fall between the cell centres (`simple_plane.stl`'s wings fill
   in only from ~80 cells across)

`tunnel_plane.stl`: orientation **as in the file**, Size 48 in a 144 x 72 x 96
tunnel (wing root two cells thick, 1.8% blockage by area), or Size 64 in
192 x 96 x 128 for a smoother aircraft.

`tunnel_car.stl`: orientation **as in the file**, Size 40 (its 2 m width over
the tyres across 40 cells, 50 mm a cell) and Wall **road** in a 384 x 80 x 128
tunnel: the car stands on the rolling road, its tyres touching it along a line
of cells, and blocks 5.7% of the cross-section by area.  It is built for that
size: its thinnest parts and the rear wing's slot are two cells across, and
the floor is three cells off the road.

At that size the highest Reynolds number that runs stably is about 1,000 on
the car's width (u0 0.1, regularized collisions with LES, τ = 0.512): at
Re 2,000 (τ = 0.506) a variant with a taller rear wing diverged.  There the car makes **lift**, not downforce: Cl = +0.57 ± 0.06 and
Cd = 1.70 ± 0.01 after 5,000 steps (about 50 minutes on 4 cores), the means
over the second half; the drag was still settling, about 2% lower at the end
of that half than at its start.  The slow air behind the car is over a metre
deep and the air reaching the rear wing moves at a quarter of the free
stream, so the wings barely work.  A real car runs near Re 10 million.
`docs/media/f1_car_story.py` records this case as a video.

## GUI

1. Mode **3D**, shape **mesh**
2. Click **Browse** next to **stl_path** and pick a file from this folder
3. Set **mesh_bc** to `voxel` or `ibm`

Use a grid large enough to keep blockage below ~20% (`--stl-fit` controls obstacle size relative to the domain).
