#!/usr/bin/env python3
"""
Scene assets for the Aero F1 LinkedIn video (renderer input).

Re-runnable:  python3 build_assets.py [stage ...]
  stages: mesh ao cp shadow tracers voxels scene   (default: all, in order)
  Each stage writes its outputs to this directory and its measured self-checks
  into checks.json (merged, so stages can be re-run one at a time).  The last
  stage ("scene") writes scene.json and README-facts, and touches DONE once
  every check passes.

Inputs (read only):
  run      /tmp/claude-0/s/085857966881/scratchpad/car2/runs/s40_re2750/{mean_fields,geometry}.npz, summary.json
  driver   /tmp/claude-0/s/085857966881/scratchpad/car2/car_run.py   (PARTS, FLOOR_LOFT, build_geometry)
  car SDF  /home/user/Aero/samples/stl/make_tunnel_car.py   (car_sdf and part SDFs, metres)
  STL      /home/user/Aero/samples/stl/tunnel_car.stl       (agreement check only)

Conventions: metres in STL axes (x downstream, y up, z span), little-endian.
Solver placement: grid = s*mm + off; lattice node index i sits at grid i + 0.5,
so node = s*1000*m + off - 0.5 and m = (node + 0.5 - off) / (1000 s).
The road (moving wall) is grid y = 0, i.e. y = 0 m.

Single-threaded on purpose (a grid-convergence run shares the 4 cores).
"""
from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
import time
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(OUT, "_work")
RUN = os.path.join((_ROOT := os.path.dirname(OUT) if os.path.isdir(os.path.join(os.path.dirname(OUT), "car2")) else os.path.dirname(os.path.dirname(OUT))), "car2", "runs", "s40_re2750")   # data root: repo layout = pipeline folder, scratch layout = <scratchpad>
CAR_RUN = os.path.join(_ROOT, "car2", "car_run.py")
GEN = os.path.join((_REPO := next((p for p in (os.path.abspath(os.path.join(OUT, *[".."] * k)) for k in range(1, 8)) if os.path.isfile(os.path.join(p, "samples", "stl", "make_tunnel_car.py"))), "/home/user/Aero")), "samples", "stl", "make_tunnel_car.py")   # the Aero repo above this folder, else the original clone
STL = os.path.join(_REPO, "samples", "stl", "tunnel_car.stl")

# ---------------------------------------------------------------- parameters
MESH_H = 0.009            # marching-cubes spacing, m (STL used 22.5 mm)
NORMAL_EPS = 0.0025       # central-difference step for SDF-gradient normals, m
PART_PROBE = 0.004        # part label is evaluated this far inside the surface, m
AO_DIST = (0.015, 0.035, 0.07, 0.14, 0.28)   # AO sample distances, m
AO_DIST_W = (1.0, 1.0, 0.9, 0.8, 0.7)
AO_TILT_DEG = 45.0        # 6 directions on a 45 deg cone around the normal, + the normal
AO_STRENGTH = 1.25
CP_OUT_CELLS = (1.0, 1.5, 2.0, 3.0)  # Cp sample distance along the normal, cells
# local far-field reference for the display Cp (fix PHYS-2): the tunnel's static pressure at the same x,
# averaged over the fluid farthest from the car (|z| > 2.6 m next to the periodic sides, 2.75 < y < 3.75 m
# under the slip ceiling).  The confined tunnel (5.7% blockage, axial pressure drop) leaves the air around
# the car 0.07-0.20 q below the inlet plane, so inlet-referenced Cp paints the whole car one colour.
CP_FF_ZABS_MIN, CP_FF_Y = 2.6, (2.75, 3.75)
CP_TYRE_FADE = (0.09, 0.16)  # display Cp on the tyres fades to 0 below these heights (m): the tyre-road wedge
SHADOW_BOX = (-0.50, 6.10, -1.45, 1.45)   # x0, x1, z0, z1 (m)
SHADOW_RES = (1024, 448)  # width (x), height (z) texels
SHADOW_LIGHT = (-0.20, 1.0, 0.12)   # direction TO the light (mostly overhead)
SHADOW_K = 6.0            # penumbra softness (Quilez soft shadow)
SHADOW_SH_BLUR = 3.0      # extra blur of the directional term, texels (softer penumbra)
SHADOW_MIX = (0.60, 1.0)  # shade = (1 - a (1 - soft shadow)) * (1 - b * AO occlusion)  [fix V8: 0.40 -> 0.60]
FPS = 30
S_STEPS = 360             # lattice steps per video second (one mapping for everything)
SUBSTEPS = 6              # RK4 substeps per video frame (2 lattice steps each)
N_SAMPLES = 230           # samples per path; 690 % 230 == 0 -> 3 loops per video
K_PHASES = 3
TRAIL = 40                # trail length, frames  [fix V6: 20 -> 40, longer coherent trails]
RAKE_AHEAD = 0.75         # rake this far upstream of the nose, m
KILL_CELLS = 0.5          # kill a path within this many cells of the car surface
KILL_FADE = 10            # frames of fade before a kill
FADE_IN = 8               # frames of fade-in after release
FADE_OUT = 15             # frames of fade-out, ending TRAIL frames before the path ends
DEV_EDGES = tuple(float(v) for v in os.environ.get("AERO_DEV_EDGES", "0.18,0.45").split(","))  # smoothstep on |u - U_inf x| / U_inf
DEV_SMOOTH = 9            # moving average (frames) of the disturbance weight along a path
DOMAIN_KEEP = dict(x_max=11.0, y_min=0.004, y_max=3.5, z_abs_max=2.9)
VIDEO_FRAMES = 690
SEED = 20261224


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MTC = None


def gen():
    global _MTC
    if _MTC is None:
        _MTC = load_module("mtc", GEN)
    return _MTC


def car_run():
    return load_module("car_run", CAR_RUN)


def car_sdf(P, chunk=400_000):
    """Exact generator SDF (m, negative inside) at points P (n, 3), chunked."""
    mtc = gen()
    P = np.asarray(P, dtype=np.float64)
    out = np.empty(len(P))
    for i in range(0, len(P), chunk):
        p = P[i:i + chunk]
        out[i:i + chunk] = mtc.car_sdf(p[:, 0], p[:, 1], p[:, 2])
    return out


def placement():
    g = np.load(os.path.join(RUN, "geometry.npz"))
    return float(g["scale"]), np.asarray(g["off"], dtype=np.float64)


def m_to_node(P, s, off):
    return np.asarray(P) * (1000.0 * s) + off - 0.5


def node_to_m(Q, s, off):
    return (np.asarray(Q, dtype=np.float64) + 0.5 - off) / (1000.0 * s)


def save_f32(name, a):
    np.ascontiguousarray(a, dtype="<f4").tofile(os.path.join(OUT, name))


def save_u32(name, a):
    np.ascontiguousarray(a, dtype="<u4").tofile(os.path.join(OUT, name))


def save_i32(name, a):
    np.ascontiguousarray(a, dtype="<i4").tofile(os.path.join(OUT, name))


def save_u8(name, a):
    np.ascontiguousarray(a, dtype="u1").tofile(os.path.join(OUT, name))


def load_f32(name, shape=None):
    a = np.fromfile(os.path.join(OUT, name), dtype="<f4")
    return a.reshape(shape) if shape else a


def checks_update(section, data):
    path = os.path.join(OUT, "checks.json")
    cur = json.load(open(path)) if os.path.exists(path) else {}
    cur[section] = data
    json.dump(cur, open(path, "w"), indent=1)


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def pct(a, qs=(0, 1, 5, 25, 50, 75, 95, 99, 100)):
    a = np.asarray(a)
    return {f"p{q}": float(np.percentile(a, q)) for q in qs} if a.size else {}


# ---------------------------------------------------------------- geometry helpers
def closest_point_on_triangles(p, a, b, c):
    """Closest point to p on triangle (a, b, c), row-wise (Ericson, RTCD 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    res = np.empty_like(p)
    done = np.zeros(len(p), bool)

    def put(mask, val):
        nonlocal done
        mask = mask & ~done
        res[mask] = val[mask]
        done |= mask

    with np.errstate(divide="ignore", invalid="ignore"):
        put((d1 <= 0) & (d2 <= 0), a)
        bp = p - b
        d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
        put((d3 >= 0) & (d4 <= d3), b)
        vc = d1 * d4 - d3 * d2
        v = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + v[:, None] * ab)
        cp = p - c
        d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
        put((d6 >= 0) & (d5 <= d6), c)
        vb = d5 * d2 - d1 * d6
        w = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + w[:, None] * ac)
        va = d3 * d6 - d5 * d4
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + w[:, None] * (c - b))
        den = 1.0 / (va + vb + vc)
        v, w = vb * den, vc * den
        put(np.ones(len(p), bool), a + ab * v[:, None] + ac * w[:, None])
    return res


def point_mesh_distance(points, tris, k=12, chunk=50_000):
    """Distance from points to a triangle soup (T, 3, 3) via the k nearest centroids."""
    from scipy.spatial import cKDTree
    cen = tris.mean(axis=1)
    tree = cKDTree(cen)
    out = np.empty(len(points))
    for i in range(0, len(points), chunk):
        p = points[i:i + chunk]
        _, idx = tree.query(p, k=k)
        best = np.full(len(p), np.inf)
        for j in range(k):
            t = tris[idx[:, j]]
            q = closest_point_on_triangles(p, t[:, 0], t[:, 1], t[:, 2])
            best = np.minimum(best, np.linalg.norm(q - p, axis=1))
        out[i:i + chunk] = best
    return out


def sample_on_triangles(tris, n, rng):
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    idx = rng.choice(len(tris), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s1 = np.sqrt(r1)
    u, v, w = 1 - s1, s1 * (1 - r2), s1 * r2
    t = tris[idx]
    return u[:, None] * t[:, 0] + v[:, None] * t[:, 1] + w[:, None] * t[:, 2]


def load_stl(path):
    with open(path, "rb") as fh:
        fh.read(80)
        n = struct.unpack("<I", fh.read(4))[0]
        rec = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        data = np.frombuffer(fh.read(n * rec.itemsize), dtype=rec)
    return data["v"].astype(np.float64)


def tangent_basis(n):
    a = np.where(np.abs(n[:, 0:1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n, t1)
    return t1, t2


# ---------------------------------------------------------------- stage: mesh
def stage_mesh():
    from skimage.measure import marching_cubes
    mtc = gen()
    cr = car_run()
    H = MESH_H
    # off the round numbers the parts are laid out on (exact zeros make degenerate
    # triangles), and half a step either side of z = 0 so the two sides mirror
    xs = np.arange(-0.06, 5.56, H) + 0.37 * H
    ys = np.arange(-0.04, 1.02, H) + 0.37 * H
    n_half = int(np.ceil(1.06 / H))
    zs = (np.arange(-n_half, n_half) + 0.5) * H
    log(f"mesh: SDF grid {len(xs)}x{len(ys)}x{len(zs)} = {len(xs)*len(ys)*len(zs)/1e6:.1f}M samples at {H*1000:.0f} mm")
    t0 = time.time()
    field = np.empty((len(xs), len(ys), len(zs)), np.float32)
    YY, ZZ = np.meshgrid(ys, zs, indexing="ij")
    for i, x in enumerate(xs):
        field[i] = mtc.car_sdf(np.full_like(YY, x), YY, ZZ)
    log(f"mesh: SDF sampled in {time.time()-t0:.0f}s")
    os.makedirs(WORK, exist_ok=True)
    verts, faces, _, _ = marching_cubes(field, level=0.0, spacing=(H, H, H), gradient_direction="ascent")
    del field
    verts = verts.astype(np.float64) + np.array([xs[0], ys[0], zs[0]])
    verts[verts[:, 1] < 1e-3, 1] = 0.0        # contact patches flat on the road, as the STL
    faces = faces.astype(np.int64)
    log(f"mesh: marching cubes {len(verts)} verts {len(faces)} tris")

    # weld: merge coincident vertices (1e-6 m), drop degenerate and unreferenced
    key = np.round(verts / 1e-6).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    n_merged = len(verts) - len(first)
    verts = verts[first]
    faces = inv[faces]
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    degen = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2]) | (area2 < 1e-14)
    faces = faces[~degen]
    used = np.zeros(len(verts), bool)
    used[faces.ravel()] = True
    remap = np.cumsum(used) - 1
    verts = verts[used]
    faces = remap[faces]
    # outward: positive signed volume
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
    if vol < 0:
        faces = faces[:, ::-1]
        vol = -vol
    # topology: every undirected edge in exactly 2 faces, every directed edge once
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    V = len(verts)
    und = np.sort(e, axis=1)
    _, cnt = np.unique(und[:, 0] * V + und[:, 1], return_counts=True)
    _, dcnt = np.unique(e[:, 0] * V + e[:, 1], return_counts=True)
    n_boundary, n_nonmanifold = int((cnt == 1).sum()), int((cnt > 2).sum())
    n_dir_dup = int((dcnt > 1).sum())
    # connected components (union-find over edges)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(V, V))
    n_comp, comp = connected_components(adj, directed=False)
    comp_sizes = np.bincount(comp)
    n_edges = len(cnt)
    euler = V - n_edges + len(faces)
    log(f"mesh: welded {V} verts {len(faces)} tris (merged {n_merged}, dropped {int(degen.sum())} degenerate); "
        f"boundary edges {n_boundary}, non-manifold {n_nonmanifold}, components {n_comp}, Euler {euler}")

    # face normals (area-weighted) for the fallback/consistency test
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    vn_face = np.zeros_like(verts)
    for j in range(3):
        np.add.at(vn_face, faces[:, j], fn)
    vn_face /= np.maximum(np.linalg.norm(vn_face, axis=1, keepdims=True), 1e-30)

    # smooth normals from the SDF gradient (central differences)
    t0 = time.time()
    eps = NORMAL_EPS
    g = np.zeros_like(verts)
    for ax in range(3):
        d = np.zeros(3)
        d[ax] = eps
        g[:, ax] = (car_sdf(verts + d) - car_sdf(verts - d)) / (2 * eps)
    gmag = np.linalg.norm(g, axis=1)
    nrm = g / np.maximum(gmag[:, None], 1e-30)
    dot = np.einsum("ij,ij->i", nrm, vn_face)
    bad = (gmag < 0.2) | (dot < 0.0)
    nrm[bad] = vn_face[bad]
    log(f"mesh: SDF-gradient normals in {time.time()-t0:.0f}s; |grad| p1 {np.percentile(gmag,1):.3f} "
        f"median {np.median(gmag):.3f}; fallback to face normals {int(bad.sum())}")

    # part index per vertex: the build_geometry rule (first part whose SDF < 0 in
    # PARTS order, else the nearest part) at a point PART_PROBE inside the surface
    P = verts - nrm * PART_PROBE
    X, Y, Z = P[:, 0], P[:, 1], P[:, 2]
    parts = {"front_wing": mtc.front_wing(X, Y, Z), "rear_wing": mtc.rear_wing(X, Y, Z),
             "suspension": mtc.suspension(X, Y, Z), "wheels": mtc.wheels(X, Y, Z),
             "floor+diffuser": mtc.loft(X, Y, Z, *cr.FLOOR_LOFT), "body": mtc.body(X, Y, Z)}
    D = np.stack([parts[n] for n in cr.PARTS])
    inside = D < 0
    lab = np.argmax(inside, axis=0)
    none = ~inside.any(0)
    lab[none] = np.argmin(D[:, none], axis=0)
    lab = lab.astype(np.uint8)
    sdf_probe = car_sdf(P[::7])

    # SDF at the vertices: how far the marching-cubes surface is from the zero level
    sdf_v = car_sdf(verts)

    # agreement with tunnel_car.stl: two-sided sampled surface distance
    t0 = time.time()
    stl = load_stl(STL) / 1000.0
    rng = np.random.default_rng(SEED)
    tris = verts[faces]
    p_stl = sample_on_triangles(stl, 150_000, rng)
    p_new = sample_on_triangles(tris, 150_000, rng)
    d_stl_to_new = point_mesh_distance(p_stl, tris)
    d_new_to_stl = point_mesh_distance(p_new, stl)
    sdf_stl_pts = car_sdf(p_stl)
    log(f"mesh: STL distance check in {time.time()-t0:.0f}s: STL->new max {d_stl_to_new.max()*1000:.2f} mm, "
        f"new->STL max {d_new_to_stl.max()*1000:.2f} mm")

    save_f32("car_pos.f32", verts)
    save_f32("car_nrm.f32", nrm)
    save_u32("car_idx.u32", faces)
    save_u8("car_part.u8", lab)
    np.savez(os.path.join(WORK, "mesh.npz"), verts=verts, faces=faces, nrm=nrm, lab=lab)
    area = 0.5 * np.linalg.norm(fn, axis=1)
    edge_len = np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1)
    checks_update("mesh", dict(
        spacing_m=H, sdf_grid=[len(xs), len(ys), len(zs)],
        vertex_count=int(V), triangle_count=int(len(faces)), index_count=int(faces.size),
        merged_vertices=int(n_merged), degenerate_dropped=int(degen.sum()),
        boundary_edges=n_boundary, nonmanifold_edges=n_nonmanifold, directed_edge_duplicates=n_dir_dup,
        components=int(n_comp), component_sizes_top=sorted(comp_sizes.tolist(), reverse=True)[:5],
        euler_characteristic=int(euler), volume_m3=float(vol), area_m2=float(area.sum()),
        edge_length_mm=pct(edge_len * 1000, (0, 50, 99, 100)),
        bbox_min=verts.min(0).tolist(), bbox_max=verts.max(0).tolist(),
        sdf_at_vertices_mm=dict(abs_max=float(np.abs(sdf_v).max() * 1000), abs_p99=float(np.percentile(np.abs(sdf_v), 99) * 1000),
                                abs_mean=float(np.abs(sdf_v).mean() * 1000)),
        normals=dict(eps_m=eps, grad_mag=pct(gmag, (0, 1, 50, 99, 100)), fallback_face_normals=int(bad.sum()),
                     dot_with_face_normals=pct(dot, (0, 1, 5, 50))),
        stl_agreement_mm=dict(
            note="150k area-weighted samples each way; exact point-triangle distance over the 12 nearest centroids",
            stl_to_new=pct(d_stl_to_new * 1000, (50, 99, 99.9, 100)),
            new_to_stl=pct(d_new_to_stl * 1000, (50, 99, 99.9, 100)),
            abs_car_sdf_at_stl_samples=pct(np.abs(sdf_stl_pts) * 1000, (50, 99, 99.9, 100)),
            stl_spacing_mm=22.5, new_spacing_mm=H * 1000,
            pass_max_lt_stl_spacing=bool(max(d_stl_to_new.max(), d_new_to_stl.max()) < 0.0225),
            pass_p999_lt_new_spacing=bool(max(np.percentile(d_stl_to_new, 99.9), np.percentile(d_new_to_stl, 99.9)) < H),
            frac_samples_gt_new_spacing=float(max((d_stl_to_new > H).mean(), (d_new_to_stl > H).mean())),
            where_largest="sharp creases the 22.5 mm STL rounds off: floor leading edge (x = 1.55 m, STL up to "
                          "9.7 mm inside the analytic surface), airbox front (x = 2.95 m), front upper arm root; "
                          "compare abs_car_sdf_at_stl_samples (the STL's own error) with sdf_at_vertices_mm (this mesh's)"),
        parts=dict(names=list(cr.PARTS), vertex_counts={n: int((lab == k).sum()) for k, n in enumerate(cr.PARTS)},
                   probe_depth_m=PART_PROBE, probe_points_inside_no_part=int(none.sum()),
                   probe_sdf_max_mm=float(sdf_probe.max() * 1000)),
    ))


# ---------------------------------------------------------------- stage: ao
def stage_ao():
    m = np.load(os.path.join(WORK, "mesh.npz"))
    verts, nrm, faces = m["verts"], m["nrm"], m["faces"]
    t1, t2 = tangent_basis(nrm)
    th = np.deg2rad(AO_TILT_DEG)
    dirs = [nrm]
    for k in range(6):
        ph = 2 * np.pi * k / 6 + np.pi / 6
        dirs.append(nrm * np.cos(th) + (t1 * np.cos(ph) + t2 * np.sin(ph)) * np.sin(th))
    dir_w = [1.0] + [np.cos(th)] * 6
    occ = np.zeros(len(verts))
    wsum = 0.0
    t0 = time.time()
    for dvec, dw in zip(dirs, dir_w):
        c = 1.0 if dvec is nrm else np.cos(th)
        for dist, w in zip(AO_DIST, AO_DIST_W):
            p = verts + dvec * dist
            s = np.minimum(car_sdf(p), p[:, 1] - 0.0)      # the road plane occludes too
            ref = dist * c                                  # distance to the tangent plane
            occ += dw * w * np.clip((ref - s) / ref, 0.0, 1.0)
            wsum += dw * w
    occ /= wsum
    ao = np.clip(1.0 - AO_STRENGTH * occ, 0.0, 1.0)
    # one pass of edge-neighbour smoothing (removes marching-cubes facet noise)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    acc = ao.copy()
    cnt = np.ones(len(ao))
    np.add.at(acc, e[:, 0], ao[e[:, 1]])
    np.add.at(cnt, e[:, 0], 1)
    ao_s = acc / cnt
    log(f"ao: {len(verts)} verts x {len(dirs)*len(AO_DIST)} samples in {time.time()-t0:.0f}s; "
        f"AO p1 {np.percentile(ao_s,1):.3f} median {np.median(ao_s):.3f}")
    save_f32("car_ao.f32", ao_s)
    cr = car_run()
    lab = m["lab"]
    under = (nrm[:, 1] < -0.7) & (lab == cr.PARTS.index("floor+diffuser"))
    top = nrm[:, 1] > 0.7
    z = ao_s < 0.05
    zc = z & (lab == cr.PARTS.index("wheels")) & (verts[:, 1] < 0.06)
    zo = z & ~zc
    checks_update("ao", dict(
        near_zero=dict(threshold=0.05, count=int(z.sum()), tyre_contact_patches=int(zc.sum()),
                       elsewhere=int(zo.sum()), elsewhere_parts={n: int((lab[zo] == k).sum()) for k, n in enumerate(cr.PARTS)},
                       elsewhere_bbox=[np.round(verts[zo].min(0), 3).tolist(), np.round(verts[zo].max(0), 3).tolist()] if zo.any() else None),
        method="SDF AO: normal + 6 directions on a 45-deg cone, distances " + str(AO_DIST) +
               " m; occlusion = clamp((d cos - sdf)/(d cos)); sdf = min(car_sdf, y - y_road); "
               f"AO = clamp(1 - {AO_STRENGTH} * weighted mean occlusion), one neighbour-smoothing pass",
        all=pct(ao_s, (0, 1, 5, 50, 95, 100)),
        floor_underside_median=float(np.median(ao_s[under])) if under.any() else None,
        upward_faces_median=float(np.median(ao_s[top])),
        per_part_median={n: float(np.median(ao_s[lab == k])) for k, n in enumerate(cr.PARTS)},
    ))


# ---------------------------------------------------------------- stage: cp
def trilinear_fluid(field, fluid, Q):
    """Trilinear sample of field (z, y, x) at node coords Q (n, 3: x y z), weights over
    fluid nodes only, renormalised.  Returns (value, weight sum before renormalising)."""
    nz, ny, nx = field.shape
    x = np.clip(Q[:, 0], 0, nx - 1 - 1e-9)
    y = np.clip(Q[:, 1], 0, ny - 1 - 1e-9)
    z = np.mod(Q[:, 2], nz)
    i0, j0, k0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64), np.floor(z).astype(np.int64)
    fx, fy, fz = x - i0, y - j0, z - k0
    acc = np.zeros(len(Q))
    ws = np.zeros(len(Q))
    for dk in (0, 1):
        kk = (k0 + dk) % nz
        wz = fz if dk else 1 - fz
        for dj in (0, 1):
            jj = j0 + dj
            wy = fy if dj else 1 - fy
            for di in (0, 1):
                ii = i0 + di
                wx = fx if di else 1 - fx
                w = wx * wy * wz * fluid[kk, jj, ii]
                acc += w * field[kk, jj, ii]
                ws += w
    with np.errstate(invalid="ignore", divide="ignore"):
        return acc / ws, ws


def stage_cp():
    m = np.load(os.path.join(WORK, "mesh.npz"))
    verts, nrm, lab = m["verts"], m["nrm"], m["lab"]
    s, off = placement()
    cell = 1.0 / (1000.0 * s)
    mf = np.load(os.path.join(RUN, "mean_fields.npz"))
    rho = mf["rho"].astype(np.float64)
    solid = np.load(os.path.join(RUN, "geometry.npz"))["solid"]
    fluid = (~solid).astype(np.float64)
    summ = json.load(open(os.path.join(RUN, "summary.json")))
    u0 = float(summ["u0"])
    plane = rho[:, :, 1][~solid[:, :, 1]]
    rho_inf = float(plane.mean())
    q_dyn = 0.5 * 1.0 * u0 ** 2
    cp = np.full(len(verts), np.nan)
    used_dist = np.full(len(verts), np.nan)
    todo = np.arange(len(verts))
    for dc in CP_OUT_CELLS:
        if not len(todo):
            break
        Q = m_to_node(verts[todo] + nrm[todo] * dc * cell, s, off)
        val, ws = trilinear_fluid(rho, fluid, Q)
        ok = ws > 1e-6
        cp[todo[ok]] = ((val[ok] - rho_inf) / 3.0) / q_dyn
        used_dist[todo[ok]] = dc
        todo = todo[~ok]
    n_fail = len(todo)
    if n_fail:   # nearest fluid node as the last resort (reported)
        from scipy.ndimage import distance_transform_edt
        _, ind = distance_transform_edt(solid, return_indices=True)
        Q = np.rint(m_to_node(verts[todo], s, off)).astype(int)
        Q[:, 0] = np.clip(Q[:, 0], 0, rho.shape[2] - 1)
        Q[:, 1] = np.clip(Q[:, 1], 0, rho.shape[1] - 1)
        Q[:, 2] = np.mod(Q[:, 2], rho.shape[0])
        kk, jj, ii = (ind[a][Q[:, 2], Q[:, 1], Q[:, 0]] for a in range(3))
        cp[todo] = ((rho[kk, jj, ii] - rho_inf) / 3.0) / q_dyn
    cr = car_run()
    wheels = lab == cr.PARTS.index("wheels")
    contact = wheels & (verts[:, 1] < 0.06)
    per_part = {n: pct(cp[lab == k], (0, 1, 2, 5, 25, 50, 75, 95, 98, 99, 100)) for k, n in enumerate(cr.PARTS)}
    base = ~contact
    lo_raw, hi_raw = np.percentile(cp[base], 1), np.percentile(cp[base], 99)
    # display range: 1st-99th percentile of every vertex outside the tyre contact
    # patches (y < 60 mm on the tyres), rounded outward to 0.25
    lo = float(np.floor(lo_raw * 4) / 4)
    hi = float(np.ceil(hi_raw * 4) / 4)
    save_f32("car_cp.f32", cp)
    # ---- display field (extension, fix PHYS-2 / V3 / N4): Cp relative to the local far-field static
    # pressure Cp_ff(x), with the tyre-road contact wedge (|Cp| up to 17, a numerical artefact) faded out
    nzz, nyy, nxx = rho.shape
    xc = (np.arange(nxx) + 0.5 - off[0]) * cell
    yc = (np.arange(nyy) + 0.5 - off[1]) * cell
    zc = (np.arange(nzz) + 0.5 - off[2]) * cell
    ffm = (np.abs(zc) > CP_FF_ZABS_MIN)[:, None] & ((yc > CP_FF_Y[0]) & (yc < CP_FF_Y[1]))[None, :]
    cp_ff = np.array([((rho[:, :, i][ffm & ~solid[:, :, i]].mean() - rho_inf) / 3.0) / q_dyn for i in range(nxx)])
    cp_ff_v = np.interp(verts[:, 0], xc, cp_ff)
    w_tyre = np.ones(len(verts))
    wl = lab == car_run().PARTS.index("wheels")
    y_lo, y_hi = CP_TYRE_FADE
    w_tyre[wl] = smoothstep(y_lo, y_hi, verts[wl, 1])
    cp_local = (cp - cp_ff_v) * w_tyre
    save_f32("car_cp_local.f32", cp_local)
    shown = w_tyre > 0.999
    mag = max(abs(np.percentile(cp_local[shown], 5)), abs(np.percentile(cp_local[shown], 95)))
    loc_r = float(np.ceil(mag * 10) / 10)
    # cross-check: integrate -Cp n dA per part (pressure only) against the solver's per-part forces
    faces = m["faces"]
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fa = 0.5 * np.cross(b - a, c - a)                   # outward normal x area
    far = np.linalg.norm(fa, axis=1)
    cpf = cp[faces].mean(axis=1)
    flab = lab[faces[:, 0]]
    fcontact = (lab[faces] == cr.PARTS.index("wheels")).all(1) & (verts[faces][:, :, 1].max(1) < 0.06)
    A_ref = float(summ["info"]["frontal_area_cells"]) * cell ** 2
    integ = {}
    for k, n in enumerate(cr.PARTS):
        sel = flab == k
        F = -(cpf[sel, None] * fa[sel]).sum(0) / A_ref
        sel2 = sel & ~fcontact
        F2 = -(cpf[sel2, None] * fa[sel2]).sum(0) / A_ref
        integ[n] = dict(cl_pressure=float(F[1]), cd_pressure=float(F[0]), cl_pressure_excl_contact=float(F2[1]),
                        cl_solver=float(summ["parts_cl"][n]), cd_solver=float(summ["parts_cd"][n]))
    Ft = -(cpf[:, None] * fa).sum(0) / A_ref
    fl = flab == cr.PARTS.index("floor+diffuser")
    fny = fa[:, 1] / np.maximum(far, 1e-30)
    und, top = fl & (fny < -0.7), fl & (fny > 0.7)
    floor_faces = dict(underside_area_m2=float(far[und].sum()), underside_mean_cp=float((cpf[und] * far[und]).sum() / far[und].sum()),
                       exposed_top_area_m2=float(far[top].sum()), exposed_top_mean_cp=float((cpf[top] * far[top]).sum() / far[top].sum()))
    fb = {}
    for k, n in enumerate(cr.PARTS):
        sel = todo[lab[todo] == k]
        if len(sel):
            fb[n] = dict(count=int(len(sel)), bbox_min=np.round(verts[sel].min(0), 3).tolist(),
                         bbox_max=np.round(verts[sel].max(0), 3).tolist())
    log(f"cp: rho_inf {rho_inf:.6f}; Cp p1 {np.percentile(cp,1):.2f} p99 {np.percentile(cp,99):.2f} "
        f"min {cp.min():.2f} max {cp.max():.2f}; suggested [{lo}, {hi}]")
    checks_update("cp", dict(
        rho_inf=rho_inf, rho_inf_source="mean rho over the fluid nodes of plane x index 1 of mean_fields.npz",
        formula="Cp = ((rho - rho_inf)/3) / (0.5 * 1 * u0^2), u0 = %g" % u0,
        sample="trilinear over fluid nodes only (renormalised), %s cells out along the normal (first that has fluid)" % (CP_OUT_CELLS,),
        sample_distance_cells_counts={str(d): int((used_dist == d).sum()) for d in CP_OUT_CELLS},
        nearest_fluid_fallback=int(n_fail), nan_count=int(np.isnan(cp).sum()),
        all=pct(cp, (0, 1, 5, 50, 95, 99, 100)), per_part=per_part,
        contact_patch=dict(definition="wheels vertices with y < 0.06 m", count=int(contact.sum()),
                           cp=pct(cp[contact], (0, 1, 50, 99, 100))),
        excluding_contact_p1_p99=[float(lo_raw), float(hi_raw)],
        cp_range_suggested=[lo, hi],
        frac_vertices_outside_suggested=float(((cp < lo) | (cp > hi)).mean()),
        cp_range_tight=[float(np.floor(np.percentile(cp[base], 5) * 20) / 20),
                        float(np.ceil(np.percentile(cp[base], 95) * 20) / 20)],
        cp_range_tight_rule="5th-95th percentile outside the contact patches, rounded outward to 0.05",
        floor_underside_median=float(np.median(cp[(lab == cr.PARTS.index("floor+diffuser")) & (nrm[:, 1] < -0.7)])),
        floor_topside_median=float(np.median(cp[(lab == cr.PARTS.index("floor+diffuser")) & (nrm[:, 1] > 0.7)])),
        body_upward_median=float(np.median(cp[(lab == cr.PARTS.index("body")) & (nrm[:, 1] > 0.7)])),
        fallback_parts={n: int((lab[todo] == k).sum()) for k, n in enumerate(cr.PARTS)},
        fallback_where=fb,
        pressure_integral=dict(note="-sum(Cp n dA)/A_ref per part from this surface Cp (pressure only, no shear), "
                                    "A_ref = the solver's frontal area %.4f m^2; compare with summary.json parts_cl" % A_ref,
                               A_ref_m2=A_ref, per_part=integ, total_cl=float(Ft[1]), total_cd=float(Ft[0]),
                               solver_cl=float(summ["cl_mean"]), solver_cd=float(summ["cd_mean"])),
        floor_faces=floor_faces,
        local=dict(file="car_cp_local.f32", formula="(Cp - Cp_ff(x)) * w_tyre; Cp_ff(x) = mean Cp over fluid nodes with "
                   "|z| > %.1f m and %.2f < y < %.2f m at each x index, linear in x" % (CP_FF_ZABS_MIN, CP_FF_Y[0], CP_FF_Y[1]),
                   w_tyre="1 off the tyres; on the tyres smoothstep(%.2f, %.2f, y) (the tyre-road wedge fades to 0)" % CP_TYRE_FADE,
                   cp_ff_at_x_m={str(x): float(np.interp(x, xc, cp_ff)) for x in (-3.5, 0.0, 1.0, 2.75, 4.5, 5.5, 8.0, 15.6)},
                   cp_ff_profile=dict(x_m=[float(v) for v in xc], cp_ff=[float(v) for v in cp_ff]),
                   range_suggested=[-loc_r, loc_r],
                   range_rule="symmetric, max |5th, 95th percentile| of the vertices with w_tyre = 1, rounded up to 0.1",
                   per_part={n: pct(cp_local[(lab == k) & shown], (5, 25, 50, 75, 95)) for k, n in enumerate(cr.PARTS)},
                   floor_underside_median=float(np.median(cp_local[(lab == cr.PARTS.index("floor+diffuser")) & (nrm[:, 1] < -0.7)])),
                   floor_topside_median=float(np.median(cp_local[(lab == cr.PARTS.index("floor+diffuser")) & (nrm[:, 1] > 0.7)])),
                   body_upward_median=float(np.median(cp_local[(lab == cr.PARTS.index("body")) & (nrm[:, 1] > 0.7)])),
                   tyre_faded_vertices=int((w_tyre < 0.999).sum())),
    ))


# ---------------------------------------------------------------- stage: shadow
def write_png_gray8(path, img):
    """8-bit greyscale PNG without PIL dependence (row 0 = first image row)."""
    h, w = img.shape
    raw = b"".join(b"\x00" + img[r].astype(np.uint8).tobytes() for r in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)


def stage_shadow():
    from scipy.ndimage import gaussian_filter
    x0, x1, z0, z1 = SHADOW_BOX
    W, Hh = SHADOW_RES
    xc = x0 + (np.arange(W) + 0.5) * (x1 - x0) / W
    zc = z0 + (np.arange(Hh) + 0.5) * (z1 - z0) / Hh
    ZZ, XX = np.meshgrid(zc, xc, indexing="ij")          # row = z, col = x
    P = np.stack([XX.ravel(), np.zeros(XX.size), ZZ.ravel()], axis=1)
    t0 = time.time()
    d0 = car_sdf(P)
    # soft shadow toward a mostly overhead light (Quilez), sphere-traced
    L = np.asarray(SHADOW_LIGHT, float)
    L /= np.linalg.norm(L)
    res = np.ones(len(P))
    t = np.full(len(P), 0.01)
    act = np.arange(len(P))
    for it in range(96):
        if not len(act):
            break
        h = car_sdf(P[act] + L[None, :] * t[act, None])
        res[act] = np.minimum(res[act], SHADOW_K * h / t[act])
        t[act] += np.clip(h, 0.006, 0.25)
        keep = (res[act] > 0.002) & (t[act] < 2.5)
        act = act[keep]
    sh = np.clip(res, 0.0, 1.0)
    sh = sh * sh * (3 - 2 * sh)
    # AO on the road from the car (road itself excluded: it is the tangent plane)
    th_rings = [(0.0, 1), (np.deg2rad(35), 8), (np.deg2rad(65), 8)]
    dists = (0.03, 0.07, 0.15, 0.30, 0.55)
    dw = (1.0, 1.0, 0.9, 0.8, 0.7)
    occ = np.zeros(len(P))
    wsum = 0.0
    near = np.nonzero(d0 < 0.9)[0]                       # far texels: nothing to occlude
    up = np.array([0.0, 1.0, 0.0])
    for th, n_az in th_rings:
        for k in range(n_az):
            ph = 2 * np.pi * k / n_az + (np.pi / n_az if th > 0.5 else 0.0)
            dvec = np.array([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)])
            c = float(dvec @ up)
            for dist, w in zip(dists, dw):
                p = P[near] + dvec * dist
                s = car_sdf(p)
                ref = dist * c
                o = np.clip((ref - s) / ref, 0.0, 1.0)
                occ[near] += c * w * o
                wsum += c * w
    occ /= wsum
    os.makedirs(WORK, exist_ok=True)
    np.savez(os.path.join(WORK, "shadow_raw.npz"), sh=sh.reshape(Hh, W), occ=occ.reshape(Hh, W))
    log(f"shadow: raw terms in {time.time()-t0:.0f}s")
    compose_shadow()


def compose_shadow():
    """Road shade from the cached raw terms: (1 - a (1 - soft shadow)) (1 - b AO occlusion), blurred,
    faded to 1 at the border, dithered to 8 bits."""
    from scipy.ndimage import gaussian_filter
    x0, x1, z0, z1 = SHADOW_BOX
    W, Hh = SHADOW_RES
    raw = np.load(os.path.join(WORK, "shadow_raw.npz"))
    sh, occ = gaussian_filter(raw["sh"], SHADOW_SH_BLUR, mode="nearest"), raw["occ"]
    xc = x0 + (np.arange(W) + 0.5) * (x1 - x0) / W
    zc = z0 + (np.arange(Hh) + 0.5) * (z1 - z0) / Hh
    ZZ, XX = np.meshgrid(zc, xc, indexing="ij")
    L = np.asarray(SHADOW_LIGHT, float)
    L /= np.linalg.norm(L)
    a, b = SHADOW_MIX
    img = (1.0 - a * (1.0 - sh)) * np.clip(1.0 - b * occ, 0.0, 1.0)
    img = gaussian_filter(img, 1.2, mode="nearest")
    # fade to exactly 1 at the texture border so the quad's edge is invisible
    bx = smoothstep(0.0, 0.06, np.minimum(np.arange(W) + 0.5, W - np.arange(W) - 0.5) / W)
    bz = smoothstep(0.0, 0.10, np.minimum(np.arange(Hh) + 0.5, Hh - np.arange(Hh) - 0.5) / Hh)
    win = bz[:, None] * bx[None, :]
    img = 1.0 - (1.0 - img) * win
    rng = np.random.default_rng(SEED)
    q = np.clip(np.floor(img * 255.0 + rng.random(img.shape)), 0, 255)   # dithered to 8 bits
    write_png_gray8(os.path.join(OUT, "road_shadow.png"), q)
    np.ascontiguousarray(img, dtype="<f4").tofile(os.path.join(OUT, "road_shadow.f32"))
    meta = dict(x0=x0, x1=x1, z0=z0, z1=z1, y_road=0.0, width=W, height=Hh,
                texel_m=[(x1 - x0) / W, (z1 - z0) / Hh],
                mapping="pixel (row r, col c) is the texel centred at x = x0 + (c + 0.5)(x1 - x0)/width, "
                        "z = z0 + (r + 0.5)(z1 - z0)/height; image row 0 is z0. With three.js TextureLoader "
                        "(flipY = true): u = (x - x0)/(x1 - x0), v = 1 - (z - z0)/(z1 - z0).",
                value="grey, 1 = unshadowed: multiply the road colour by it",
                light_direction_to_light=list(L), penumbra_k=SHADOW_K, mix_shadow_ao=list(SHADOW_MIX),
                also="road_shadow.f32: the same image as float32 (height, width), undithered")
    json.dump(meta, open(os.path.join(OUT, "road_shadow.json"), "w"), indent=1)
    log(f"shadow: {W}x{Hh}; min {img.min():.3f} border min {min(img[0].min(), img[-1].min(), img[:,0].min(), img[:,-1].min()):.4f}")
    under = (XX > 2.3) & (XX < 3.8) & (np.abs(ZZ) < 0.5)
    fwing = (XX > 0.1) & (XX < 0.5) & (np.abs(ZZ) < 0.6)
    checks_update("shadow", dict(
        under_front_wing_median=float(np.median(img[fwing])), mix_shadow_ao=list(SHADOW_MIX),
        contact_patch_min=float(img.min()), directional_blur_texels=SHADOW_SH_BLUR,
        size=[W, Hh], box=SHADOW_BOX, min=float(img.min()), median=float(np.median(img)),
        border_min=float(min(img[0].min(), img[-1].min(), img[:, 0].min(), img[:, -1].min())),
        under_floor_median=float(np.median(img[under])),
        frac_below_0p9=float((img < 0.9).mean()),
    ))


# ---------------------------------------------------------------- stage: tracers
class VelocityField:
    """Trilinear (x y z node coords -> cells/step) over the mean field, u = 0 in solid nodes."""

    def __init__(self, ux, uy, uz, solid):
        U = np.stack([ux, uy, uz], axis=-1).astype(np.float32)
        U[solid] = 0.0
        self.U = U
        self.nz, self.ny, self.nx = solid.shape

    def __call__(self, Q):
        x = np.clip(Q[:, 0], 0, self.nx - 1 - 1e-6)
        y = np.clip(Q[:, 1], 0, self.ny - 1 - 1e-6)
        z = np.mod(Q[:, 2], self.nz)
        i0, j0, k0 = x.astype(np.int64), y.astype(np.int64), np.floor(z).astype(np.int64)
        fx, fy, fz = (x - i0)[:, None], (y - j0)[:, None], (z - k0)[:, None]
        k1 = (k0 + 1) % self.nz
        U = self.U
        c00 = U[k0, j0, i0] * (1 - fx) + U[k0, j0, i0 + 1] * fx
        c01 = U[k0, j0 + 1, i0] * (1 - fx) + U[k0, j0 + 1, i0 + 1] * fx
        c10 = U[k1, j0, i0] * (1 - fx) + U[k1, j0, i0 + 1] * fx
        c11 = U[k1, j0 + 1, i0] * (1 - fx) + U[k1, j0 + 1, i0 + 1] * fx
        c0 = c00 * (1 - fy) + c01 * fy
        c1 = c10 * (1 - fy) + c11 * fy
        return (c0 * (1 - fz) + c1 * fz).astype(np.float64)


def halton(n, base):
    out = np.zeros(n)
    for i in range(n):
        f, r, k = 1.0, 0.0, i + 1
        while k > 0:
            f /= base
            r += f * (k % base)
            k //= base
        out[i] = r
    return out


def rake_seeds(x_rake, rng):
    """(y, z>0) groups, mirrored to -z: base grid, low (under the floor), front-wing
    endplates/tips, rear-wing tips, centre top, wheel wakes.  Metres."""
    groups = [  # name, n_half, y range, z range
        ("base", 800, (0.03, 1.20), (0.0, 1.20)),
        ("low_underfloor", 320, (0.03, 0.14), (0.0, 0.85)),
        ("front_wing_tips", 300, (0.06, 0.45), (0.72, 1.00)),
        ("centre_top", 200, (0.45, 1.15), (0.0, 0.30)),
        ("wheel_wakes", 250, (0.03, 0.75), (0.55, 1.10)),
    ]
    ys, zs, names = [], [], []
    for gi, (name, n, (y0, y1), (z0, z1)) in enumerate(groups):
        sh = rng.random(2)
        u = np.mod(halton(n, 2) + sh[0], 1.0)
        v = np.mod(halton(n, 3) + sh[1], 1.0)
        y = y0 + (y1 - y0) * u
        z = z0 + (z1 - z0) * v
        z = np.maximum(z, 0.004)
        ys.append(np.concatenate([y, y]))
        zs.append(np.concatenate([z, -z]))
        names += [gi] * (2 * n)
    y = np.concatenate(ys)
    z = np.concatenate(zs)
    P = np.stack([np.full_like(y, x_rake), y, z], axis=1)
    return P, np.array(names, dtype=np.int32), [g[0] for g in groups]


BACKTRACE = dict(name="rear_wing_tips_backtraced", n_half=330, x=4.80, y=(0.50, 1.05), z=(0.34, 0.62))


def backtrace_seeds(field, s, off, x_rake, rng, spec=BACKTRACE, max_iter=3000, dt=-2.0):
    """Seeds on the rake whose paths pass the rear-wing tips: RK4 backwards in the same field from
    targets just ahead of the endplates (x = spec x, a y-z patch around |z| = 0.42 m) to the rake
    plane; targets whose backward path reaches the car (SDF < 25 mm) or stalls are dropped."""
    n = spec["n_half"]
    sh = rng.random(2)
    u = np.mod(halton(n, 2) + sh[0], 1.0)
    v = np.mod(halton(n, 3) + sh[1], 1.0)
    T = np.stack([np.full(n, spec["x"]), spec["y"][0] + (spec["y"][1] - spec["y"][0]) * u,
                  spec["z"][0] + (spec["z"][1] - spec["z"][0]) * v], axis=1)
    q = m_to_node(T, s, off)
    x_r = float(m_to_node(np.array([[x_rake, 0.0, 0.0]]), s, off)[0, 0])
    kill_m = KILL_CELLS / (1000.0 * s)
    alive = np.ones(n, bool)
    seed = np.full((n, 3), np.nan)
    for _ in range(max_iter):
        idx = np.nonzero(alive)[0]
        if not len(idx):
            break
        qa = q[idx]
        k1 = field(qa)
        k2 = field(qa + 0.5 * dt * k1)
        k3 = field(qa + 0.5 * dt * k2)
        k4 = field(qa + dt * k3)
        qn = qa + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        hit = car_sdf(node_to_m(qn, s, off)) < kill_m
        crossed = (qn[:, 0] <= x_r) & ~hit
        f = (qa[crossed, 0] - x_r) / (qa[crossed, 0] - qn[crossed, 0])
        seed[idx[crossed]] = qa[crossed] + (qn[crossed] - qa[crossed]) * f[:, None]
        stalled = np.linalg.norm(qn - qa, axis=1) < 1e-4
        alive[idx[hit | crossed | stalled]] = False
        q[idx] = qn
    ok = ~np.isnan(seed[:, 0])
    sm = node_to_m(seed[ok], s, off)
    sm[:, 0] = x_rake
    sm[:, 2] = np.maximum(np.abs(sm[:, 2]), 0.004)
    seeds = np.concatenate([sm, sm * np.array([1.0, 1.0, -1.0])])
    return seeds, dict(targets_half=int(n), reached_rake_half=int(ok.sum()),
                       seed_y_range=[float(sm[:, 1].min()), float(sm[:, 1].max())],
                       seed_absz_range=[float(sm[:, 2].min()), float(sm[:, 2].max())], target=spec)


def stage_tracers():
    s, off = placement()
    cell = 1.0 / (1000.0 * s)
    mf = np.load(os.path.join(RUN, "mean_fields.npz"))
    solid = np.load(os.path.join(RUN, "geometry.npz"))["solid"]
    summ = json.load(open(os.path.join(RUN, "summary.json")))
    u0 = float(summ["u0"])
    field = VelocityField(mf["ux"], mf["uy"], mf["uz"], solid)
    m = np.load(os.path.join(WORK, "mesh.npz"))
    bmin, bmax = m["verts"].min(0), m["verts"].max(0)
    rng = np.random.default_rng(SEED)
    x_rake = float(bmin[0] - RAKE_AHEAD)
    seeds, group, group_names = rake_seeds(x_rake, rng)
    bt_seeds, bt_info = backtrace_seeds(field, s, off, x_rake, rng)
    seeds = np.concatenate([seeds, bt_seeds])
    group = np.concatenate([group, np.full(len(bt_seeds), len(group_names), dtype=np.int32)])
    group_names = group_names + [BACKTRACE["name"]]
    log(f"tracers: back-traced {bt_info['reached_rake_half']}/{bt_info['targets_half']} rear-wing-tip targets to the rake")
    P = len(seeds)
    N, K, T = N_SAMPLES, K_PHASES, TRAIL
    assert VIDEO_FRAMES % N == 0
    steps_per_frame = S_STEPS / FPS
    dt = steps_per_frame / SUBSTEPS
    kill_m = KILL_CELLS * cell
    log(f"tracers: P={P} seeds at x={x_rake:.3f} m, N={N}, K={K}, S={S_STEPS} ({steps_per_frame:g} steps/frame, "
        f"{SUBSTEPS} RK4 substeps of {dt:g})")
    Q = m_to_node(seeds, s, off)
    pos = np.zeros((P, N, 3))
    pos[:, 0] = Q
    alive = np.ones(P, bool)
    kill = np.full(P, N, dtype=np.int64)          # first sample index with alpha 0 (killed)
    kill_reason = np.zeros(P, dtype=np.int8)      # 0 none, 1 car, 2 domain
    near_lo = m_to_node(bmin - 0.12, s, off)
    near_hi = m_to_node(bmax + 0.12, s, off)
    keep = DOMAIN_KEEP
    min_sdf_substep = np.full(P, np.inf)
    t0 = time.time()
    q = Q.copy()
    for a in range(1, N):
        idx = np.nonzero(alive)[0]
        qa = q[idx]
        hit = np.zeros(len(idx), bool)
        out = np.zeros(len(idx), bool)
        for _ in range(SUBSTEPS):
            k1 = field(qa)
            k2 = field(qa + 0.5 * dt * k1)
            k3 = field(qa + 0.5 * dt * k2)
            k4 = field(qa + dt * k3)
            qa = qa + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            nb = np.all((qa >= near_lo) & (qa <= near_hi), axis=1) & ~hit
            if nb.any():
                d = car_sdf(node_to_m(qa[nb], s, off))
                sel = np.nonzero(nb)[0]
                min_sdf_substep[idx[sel]] = np.minimum(min_sdf_substep[idx[sel]], d)
                hit[sel[d < kill_m]] = True
            pm = node_to_m(qa, s, off)
            out |= (pm[:, 0] > keep["x_max"]) | (pm[:, 1] < keep["y_min"]) | (pm[:, 1] > keep["y_max"]) \
                | (np.abs(pm[:, 2]) > keep["z_abs_max"])
        dead = hit | out
        # killed paths freeze at their last good sample (alpha 0 from sample a on)
        newly = idx[dead]
        kill[newly] = a
        kill_reason[idx[hit]] = 1
        kill_reason[idx[out & ~hit]] = 2
        q[idx[~dead]] = qa[~dead]
        alive[newly] = False
        pos[:, a] = q
    log(f"tracers: integrated in {time.time()-t0:.0f}s; killed by car {int((kill_reason==1).sum())}, "
        f"by domain {int((kill_reason==2).sum())}, full life {int((kill_reason==0).sum())}")

    # per-sample field speed and disturbance
    flat = pos.reshape(-1, 3)
    u = field(flat)
    speed = (np.linalg.norm(u, axis=1) / u0).reshape(P, N)
    dev = (np.linalg.norm(u - np.array([u0, 0, 0]), axis=1) / u0).reshape(P, N)
    a_idx = np.arange(N)[None, :]
    w_dist = smoothstep(DEV_EDGES[0], DEV_EDGES[1], dev)
    ker = np.ones(DEV_SMOOTH) / DEV_SMOOTH
    pad = DEV_SMOOTH // 2
    wp = np.pad(w_dist, ((0, 0), (pad, pad)), mode="edge")
    w_dist = np.stack([np.convolve(r, ker, mode="valid") for r in wp])
    life = smoothstep(0, FADE_IN, a_idx) * smoothstep(0, FADE_OUT, (N - 1 - T) - a_idx)
    kfade = smoothstep(0, KILL_FADE, kill[:, None] - a_idx)
    kfade[a_idx >= kill[:, None]] = 0.0
    alpha = np.clip(w_dist * life * kfade, 0.0, 1.0)
    alpha[alpha < 1e-4] = 0.0
    # phases: K particles per path, evenly spaced, with a random per-path offset
    base = rng.integers(0, N, size=P)
    phase = (base[:, None] + (np.arange(K)[None, :] * N) // K) % N

    pos_m = node_to_m(pos.reshape(-1, 3), s, off).reshape(P, N, 3)
    field_speed_max_pre = float(np.sqrt((field.U.astype(np.float64) ** 2).sum(-1)).max())
    save_f32("tracer_pos.f32", pos_m)
    save_f32("tracer_speed.f32", speed)
    save_f32("tracer_alpha.f32", alpha)
    save_i32("tracer_phase.i32", phase)

    # ------------------------------------------------------------ self-checks
    vis = alpha > 0.01
    # (1) nothing outruns the flow: per-frame displacement vs the field speed along it
    seg_vis = vis[:, :-1] | vis[:, 1:]
    disp = np.linalg.norm(pos[:, 1:] - pos[:, :-1], axis=2)                # cells / frame
    mid = 0.5 * (pos[:, 1:] + pos[:, :-1])
    um = np.linalg.norm(field(mid.reshape(-1, 3)), axis=1).reshape(P, N - 1)
    ua = np.linalg.norm(u, axis=1).reshape(P, N)
    umax_seg = np.maximum(np.maximum(ua[:, :-1], ua[:, 1:]), um) * steps_per_frame
    moving = seg_vis & (umax_seg > 1e-9)
    ratio = disp[moving] / umax_seg[moving]
    field_speed_max = float(np.sqrt((field.U.astype(np.float64) ** 2).sum(-1)).max())
    # (2) inside the car: exact SDF at visible samples and at points along visible segments
    sdf_vis = car_sdf(pos_m[vis])
    segs = np.nonzero(seg_vis)
    seg_pts = []
    for f in (0.25, 0.5, 0.75):
        seg_pts.append(pos_m[segs[0], segs[1]] * (1 - f) + pos_m[segs[0], segs[1] + 1] * f)
    seg_pts = np.concatenate(seg_pts)
    nearb = np.all((seg_pts >= bmin - 0.15) & (seg_pts <= bmax + 0.15), axis=1)
    sdf_seg = car_sdf(seg_pts[nearb]) if nearb.any() else np.array([np.inf])
    all_samples_sdf_min = float(car_sdf(pos_m.reshape(-1, 3)[np.all((pos_m.reshape(-1, 3) >= bmin - 0.15) & (pos_m.reshape(-1, 3) <= bmax + 0.15), axis=1)]).min())
    # (3) visible fraction, on screen per frame
    heads_vis = []
    for f in range(0, VIDEO_FRAMES, 5):
        aa = (f + phase) % N
        heads_vis.append(float((alpha[np.arange(P)[:, None], aa] > 0.01).mean()))
    # (4) periodicity of the phase rule and invisible wrap
    a0 = (0 + phase) % N
    a690 = (VIDEO_FRAMES + phase) % N
    wrap_alpha = float(max(alpha[:, 0].max(), alpha[:, N - 1 - T:].max()))
    dalpha = np.abs(np.diff(alpha, axis=1))
    dk = np.nonzero(kill_reason == 2)[0]
    last = pos_m[dk, np.maximum(kill[dk] - 1, 0)]
    step_m = steps_per_frame * field_speed_max_pre * cell
    at_x = last[:, 0] > keep["x_max"] - step_m          # exclusive: the outlet side first
    domain_side = dict(x_max=int(at_x.sum()),
                       y_min=int((~at_x & (last[:, 1] < keep["y_min"] + step_m)).sum()),
                       y_max=int((~at_x & (last[:, 1] > keep["y_max"] - step_m)).sum()),
                       z=int((~at_x & (np.abs(last[:, 2]) > keep["z_abs_max"] - step_m)).sum()))
    X, Y, Z = pos_m[..., 0], pos_m[..., 1], pos_m[..., 2]
    regions = {
        "under_floor (x 2.1-3.9, y<0.15, |z|<0.7)": (X > 2.1) & (X < 3.9) & (Y < 0.15) & (np.abs(Z) < 0.7),
        "diffuser_exit (x 4.6-5.3, y<0.45, |z|<0.45)": (X > 4.6) & (X < 5.3) & (Y < 0.45) & (np.abs(Z) < 0.45),
        "front_wing_tips (x 0-1, ||z|-0.86|<0.12, y<0.5)": (X > 0) & (X < 1.0) & (np.abs(np.abs(Z) - 0.86) < 0.12) & (Y < 0.5),
        "rear_wing_tips (x 4.9-6.5, ||z|-0.42|<0.12, 0.5<y<1.1)": (X > 4.9) & (X < 6.5) & (np.abs(np.abs(Z) - 0.42) < 0.12) & (Y > 0.5) & (Y < 1.1),
        "front_wheel_wakes (x 1.5-3, 0.65<|z|<1.05, y<0.75)": (X > 1.5) & (X < 3.0) & (np.abs(Z) > 0.65) & (np.abs(Z) < 1.05) & (Y < 0.75),
    }
    coverage = {k: dict(paths_visible=int((r & vis).any(1).sum()), visible_samples=int((r & vis).sum()),
                        speed_median=float(np.median(speed[r & vis])) if (r & vis).any() else None)
                for k, r in regions.items()}
    # disturbance stats
    log(f"tracers: visible samples {vis.mean()*100:.1f}%; max disp/field ratio {ratio.max():.4f}; "
        f"min SDF visible {sdf_vis.min()*1000:.1f} mm; seg min {sdf_seg.min()*1000:.1f} mm; wrap alpha {wrap_alpha}")
    meta = dict(
        P=int(P), N=int(N), K=int(K), fps=FPS, steps_per_second=S_STEPS, steps_per_frame=steps_per_frame,
        trail_frames=T, u_inf_m_per_video_s=u0 * S_STEPS * cell, u_inf_m_per_frame=u0 * steps_per_frame * cell,
        cell_m=cell, u0_lattice=u0, video_frames=VIDEO_FRAMES, loops_per_video=VIDEO_FRAMES // N,
        rake=dict(x_m=x_rake, ahead_of_nose_m=RAKE_AHEAD, groups=group_names,
                  group_counts={n: int((group == k).sum()) for k, n in enumerate(group_names)}),
        speed_note="tracer_speed = |u|/U_inf of the time-averaged field at the sample (U_inf = u0 = %g)" % u0,
        speed_percentiles_visible=pct(speed[vis], (1, 5, 50, 95, 99)),
        speed_display_suggested=dict(
            slow=float(np.floor(np.percentile(speed[vis], 5) * 20) / 20), neutral=1.0,
            fast=float(np.ceil(np.percentile(speed[vis], 99) * 20) / 20),
            rule="diverging, neutral at the free stream (1.0); slow end = 5th percentile of visible samples, "
                 "fast end = 99th, rounded outward to 0.05 (the field is mostly slower than U_inf behind the car)"),
        legend="slower <- free stream -> faster",
        alpha_rule=dict(disturbance=f"smoothstep({DEV_EDGES[0]}, {DEV_EDGES[1]}, |u - U_inf x|/U_inf), "
                                    f"{DEV_SMOOTH}-frame moving average along the path",
                        life=f"smoothstep over the first {FADE_IN} frames x fade-out over {FADE_OUT} frames ending "
                             f"{T} frames before the path's end (sample N-1-T), so a wrapping trail is invisible",
                        kill=f"alpha 0 from the first sample within {KILL_CELLS} cell ({kill_m*1000:.0f} mm) of the car "
                             f"surface (exact generator SDF, every RK4 substep) or outside x<{keep['x_max']} m, "
                             f"{keep['y_min']}<y<{keep['y_max']} m, |z|<{keep['z_abs_max']} m; faded over {KILL_FADE} frames "
                             "before; killed paths keep their last good position from there on"),
        phase_rule="particle (p, k) at video frame f sits at sample a = (f + phase[p, k]) mod N of path p; "
                   "its trail covers samples max(0, a - T) .. a; phase[p, k] = (r_p + floor(k N / K)) mod N, r_p random",
        files=dict(tracer_pos="float32 (P, N, 3) metres", tracer_speed="float32 (P, N)",
                   tracer_alpha="float32 (P, N)", tracer_phase="int32 (P, K)"),
        note="Paths are RK4 (6 substeps per frame) through the run's time-averaged velocity (steps 6000-12000, "
             "u = 0 in solid nodes), trilinear in the lattice-node grid; one constant time mapping S lattice steps "
             "per video second for tracers and the rolling road (road speed = u_inf_m_per_video_s).",
    )
    json.dump(meta, open(os.path.join(OUT, "tracers.json"), "w"), indent=1)
    checks_update("tracers", dict(
        P=int(P), N=int(N), K=int(K), T=T, S=S_STEPS,
        integrate_s=round(time.time() - t0, 1),
        kills=dict(car=int((kill_reason == 1).sum()), domain=int((kill_reason == 2).sum()), none=int((kill_reason == 0).sum()),
                   domain_exit_side=domain_side),
        outrun=dict(note="per-frame displacement / (steps_per_frame * max |u| at the two samples and the midpoint), visible segments",
                    max_ratio=float(ratio.max()), p99_ratio=float(np.percentile(ratio, 99)),
                    max_disp_m_per_frame=float(disp[seg_vis].max() * cell),
                    field_speed_max_m_per_frame=float(field_speed_max * steps_per_frame * cell),
                    free_stream_m_per_frame=float(u0 * steps_per_frame * cell)),
        inside_car=dict(visible_samples=int(vis.sum()), min_sdf_visible_mm=float(sdf_vis.min() * 1000),
                        n_visible_alpha_gt_0p01_with_sdf_lt_0=int((sdf_vis < 0).sum()),
                        min_sdf_on_visible_segments_mm=float(sdf_seg.min() * 1000),
                        min_sdf_any_stored_sample_mm=all_samples_sdf_min * 1000,
                        min_sdf_any_substep_mm=float(min_sdf_substep[np.isfinite(min_sdf_substep)].min() * 1000)),
        visible=dict(frac_samples_alpha_gt_0p01=float(vis.mean()),
                     frac_heads_visible_per_frame=dict(min=min(heads_vis), mean=float(np.mean(heads_vis)), max=max(heads_vis)),
                     particles_on_screen=int(P * K)),
        alpha_max_change_per_frame=float(dalpha.max()),
        frozen_samples_visible=int((vis[:, 1:] & (disp < 1e-12)).sum()),
        periodicity=dict(video_frames=VIDEO_FRAMES, N=N, divides=bool(VIDEO_FRAMES % N == 0),
                         phase_f0_equals_f690=bool(np.array_equal(a0, a690)),
                         max_alpha_at_wrap_samples=wrap_alpha),
        backtrace=bt_info,
        coverage=coverage,
        disturbance=dict(dev_percentiles_all=pct(dev, (5, 25, 50, 75, 95)),
                         dev_upstream_rake=pct(dev[:, 0], (50, 99, 100))),
    ))


# ---------------------------------------------------------------- stage: voxels
def stage_voxels():
    cr = car_run()
    t0 = time.time()
    geo = cr.build_geometry(40)
    log(f"voxels: build_geometry(40) in {time.time()-t0:.0f}s")
    g = np.load(os.path.join(RUN, "geometry.npz"))
    same_solid = bool(np.array_equal(geo["solid"], g["solid"]))
    s, off = float(geo["scale"]), np.asarray(geo["off"], float)
    solid = geo["solid"]
    nz, ny, nx = solid.shape
    fluid = ~solid
    touch = np.zeros_like(solid)
    # 6-neighbours: z periodic, x clamped, y: below 0 is the road wall (not fluid)
    touch |= np.roll(fluid, 1, axis=0) | np.roll(fluid, -1, axis=0)
    up = np.zeros_like(fluid)
    up[:, :-1] = fluid[:, 1:]
    dn = np.zeros_like(fluid)
    dn[:, 1:] = fluid[:, :-1]
    xp = np.zeros_like(fluid)
    xp[:, :, :-1] = fluid[:, :, 1:]
    xm = np.zeros_like(fluid)
    xm[:, :, 1:] = fluid[:, :, :-1]
    touch |= up | dn | xp | xm
    surf = solid & touch
    k, j, i = np.nonzero(surf)
    cen = node_to_m(np.stack([i, j, k], axis=1), s, off)
    save_f32("voxels_surface.f32", cen)
    from aero.lbm.boundary3d import build_surface_links_3d
    from aero.lbm.lattice3d import D3Q19
    links, q = build_surface_links_3d(solid, geo["phi"], lattice=D3Q19)
    e = D3Q19.E[links[:, 0]].astype(np.float64)
    qv = q.astype(np.float64)
    wp_node = np.stack((links[:, 3] + qv * e[:, 0], links[:, 2] + qv * e[:, 1], links[:, 1] + qv * e[:, 2]), axis=1)
    wp = node_to_m(wp_node, s, off)
    save_f32("wall_points.f32", wp)
    summ = json.load(open(os.path.join(RUN, "summary.json")))
    sdf_wp = car_sdf(wp)
    log(f"voxels: {len(cen)} surface voxels, {len(wp)} wall points (run: {summ['info']['n_links']}); "
        f"|SDF| at wall points max {np.abs(sdf_wp).max()*1000:.1f} mm")
    checks_update("voxels", dict(
        solid_matches_run_geometry=same_solid, solid_cells=int(solid.sum()), surface_voxels=int(len(cen)),
        wall_points=int(len(wp)), run_n_links=int(summ["info"]["n_links"]),
        wall_points_match_run=bool(len(wp) == int(summ["info"]["n_links"])),
        q=pct(qv, (0, 50, 100)), abs_sdf_at_wall_points_mm=pct(np.abs(sdf_wp) * 1000, (50, 99, 100)),
        note="wall points = fluid node + q e_i (Bouzidi q from the run's phi), the same function the solver calls "
             "(aero.lbm.boundary3d.build_surface_links_3d on build_geometry(40)'s solid and phi) and the same "
             "formula as Solver3D.link_wall_points; converted node -> metres with m = (node + 0.5 - off)/(1000 s)",
    ))


# ---------------------------------------------------------------- stage: scene
def stage_scene():
    s, off = placement()
    cell = 1.0 / (1000.0 * s)
    summ = json.load(open(os.path.join(RUN, "summary.json")))
    nx, ny, nz = summ["dims"]
    u0 = float(summ["u0"])
    ck = json.load(open(os.path.join(OUT, "checks.json")))
    mtc = gen()
    cr = car_run()
    meta = dict(
        vertex_count=ck["mesh"]["vertex_count"], index_count=ck["mesh"]["index_count"],
        triangle_count=ck["mesh"]["triangle_count"],
        bbox_min=ck["mesh"]["bbox_min"], bbox_max=ck["mesh"]["bbox_max"],
        parts=list(cr.PARTS), cp_range_suggested=ck["cp"]["cp_range_suggested"],
        mesh_spacing_m=MESH_H,
        files=dict(car_pos="float32 (V, 3) metres", car_nrm="float32 (V, 3) unit", car_idx="uint32 (T, 3), CCW = outward",
                   car_part="uint8 (V) index into parts", car_ao="float32 (V) 0..1, 1 = open",
                   car_cp="float32 (V) time-averaged surface Cp (vs the inlet plane)",
                   car_cp_local="float32 (V) display Cp vs the local far-field static, contact wedge faded"),
        cp_range_tight=ck["cp"]["cp_range_tight"],
        cp_local_range_suggested=ck["cp"]["local"]["range_suggested"],
        cp_local_note="car_cp_local.f32 (extension): display Cp relative to the local far-field static pressure "
                      "Cp_ff(x) (the tunnel's own pressure field at that x, away from the car), tyre-road contact wedge "
                      "faded to 0; see checks.json cp.local. car_cp.f32 stays the inlet-referenced Cp (as the solver's forces).",
        cp_local_percentiles_per_part=ck["cp"]["local"]["per_part"],
        cp_note="range rule: 1st-99th percentile of all vertices outside the tyre contact patches "
                "(wheel vertices below 60 mm), rounded outward to 0.25; the patches reach Cp %.1f .. %.1f "
                "(the wedge between tyre and moving road), so clamp them" % (ck["cp"]["contact_patch"]["cp"]["p0"],
                                                                            ck["cp"]["contact_patch"]["cp"]["p100"]),
        cp_percentiles_per_part=ck["cp"]["per_part"],
        ao_percentiles=ck["ao"]["all"],
        part_vertex_counts=ck["mesh"]["parts"]["vertex_counts"],
    )
    json.dump(meta, open(os.path.join(OUT, "car_meta.json"), "w"), indent=1)
    scene = dict(
        y_road_m=0.0,
        car_bbox=dict(min=ck["mesh"]["bbox_min"], max=ck["mesh"]["bbox_max"]),
        domain_bbox_m=dict(min=node_to_m(np.array([-0.5, -0.5, -0.5]), s, off).tolist(),
                           max=node_to_m(np.array([nx - 0.5, ny - 0.5, nz - 0.5]), s, off).tolist(),
                           note="cell faces of the 384x80x128 grid (grid coords 0..n); z is periodic"),
        cell_m=cell, S=S_STEPS, fps=FPS, steps_per_frame=S_STEPS / FPS,
        u_inf_m_per_video_s=u0 * S_STEPS * cell, road_speed_m_per_video_s=u0 * S_STEPS * cell,
        road_speed_m_per_frame=u0 * S_STEPS / FPS * cell,
        wheels=dict(front_axle_x_m=mtc.FRONT_AXLE, rear_axle_x_m=mtc.REAR_AXLE, axle_y_m=mtc.WHEEL_Y,
                    rolling_radius_m=cr.R_CONTACT_M,
                    omega_rad_per_video_s=u0 * S_STEPS * cell / cr.R_CONTACT_M,
                    note="the solver's wheels roll without slip about each axle at u0 / R_contact (contact speed = road speed)"),
        transform=dict(scale_cells_per_mm=s, off=off.tolist(),
                       note="grid = s*mm + off (x, y, z); node index i at grid i + 0.5; arrays (z, y, x)"),
        run=dict(dir=RUN, re_L=summ["re_L"], u0=u0, dims=summ["dims"], window="steps 6000-12000 (mean_fields.npz)"),
        shadow=json.load(open(os.path.join(OUT, "road_shadow.json"))),
        tracers="tracers.json",
        overlay=dict(voxels_surface="float32 (%d, 3): centres of solid cells with a fluid 6-neighbour, metres"
                     % ck["voxels"]["surface_voxels"], cube_size_m=cell,
                     wall_points="float32 (%d, 3): Bouzidi wall points (fluid node + q e_i), metres"
                     % ck["voxels"]["wall_points"]),
    )
    json.dump(scene, open(os.path.join(OUT, "scene.json"), "w"), indent=1)

    # read every binary back and check its size against the counts
    tj = json.load(open(os.path.join(OUT, "tracers.json")))
    V, T3 = meta["vertex_count"], meta["index_count"]
    expect = {"car_pos.f32": V * 12, "car_nrm.f32": V * 12, "car_idx.u32": T3 * 4, "car_part.u8": V,
              "car_ao.f32": V * 4, "car_cp.f32": V * 4, "car_cp_local.f32": V * 4,
              "tracer_pos.f32": tj["P"] * tj["N"] * 12, "tracer_speed.f32": tj["P"] * tj["N"] * 4,
              "tracer_alpha.f32": tj["P"] * tj["N"] * 4, "tracer_phase.i32": tj["P"] * tj["K"] * 4,
              "voxels_surface.f32": ck["voxels"]["surface_voxels"] * 12, "wall_points.f32": ck["voxels"]["wall_points"] * 12}
    size_ok = {f: os.path.getsize(os.path.join(OUT, f)) == n for f, n in expect.items()}
    idx = np.fromfile(os.path.join(OUT, "car_idx.u32"), "<u4")
    nrm = load_f32("car_nrm.f32", (-1, 3))
    part = np.fromfile(os.path.join(OUT, "car_part.u8"), "u1")
    ao = load_f32("car_ao.f32")
    al = load_f32("tracer_alpha.f32")
    phs = np.fromfile(os.path.join(OUT, "tracer_phase.i32"), "<i4")
    finite = all(np.isfinite(load_f32(f)).all() for f in expect if f.endswith(".f32"))
    consistency = dict(sizes_match=size_ok, index_max_lt_V=bool(idx.max() < V),
                       normals_unit=float(np.abs(np.linalg.norm(nrm, axis=1) - 1).max()),
                       part_max=int(part.max()), ao_in_0_1=bool((ao >= 0).all() and (ao <= 1).all()),
                       alpha_in_0_1=bool((al >= 0).all() and (al <= 1).all()),
                       phase_in_0_N=bool((phs >= 0).all() and (phs < tj["N"]).all()), all_finite=bool(finite))
    checks_update("consistency", consistency)
    ck = json.load(open(os.path.join(OUT, "checks.json")))

    # gate DONE on the checks
    fails = []
    m = ck["mesh"]
    if m["triangle_count"] > 1_500_000:
        fails.append("triangles > 1.5M")
    if m["boundary_edges"] or m["nonmanifold_edges"]:
        fails.append("mesh not closed/manifold")
    if not (m["stl_agreement_mm"]["pass_max_lt_stl_spacing"] and m["stl_agreement_mm"]["pass_p999_lt_new_spacing"]):
        fails.append("STL agreement: max >= STL spacing or p99.9 >= mesh spacing")
    if ck["cp"]["nan_count"]:
        fails.append("Cp NaN")
    t = ck["tracers"]
    if t["inside_car"]["n_visible_alpha_gt_0p01_with_sdf_lt_0"] or t["inside_car"]["min_sdf_on_visible_segments_mm"] <= 0:
        fails.append("visible tracer inside the car")
    if t["outrun"]["max_ratio"] > 1.02:
        fails.append("tracer outruns the flow")
    if not (t["periodicity"]["divides"] and t["periodicity"]["phase_f0_equals_f690"]) or t["periodicity"]["max_alpha_at_wrap_samples"] > 0:
        fails.append("loop not clean")
    v = ck["voxels"]
    if not (v["solid_matches_run_geometry"] and v["wall_points_match_run"]):
        fails.append("voxels/wall points do not match the run")
    if ck["shadow"]["border_min"] < 0.995:
        fails.append("shadow border not 1")
    c = ck["consistency"]
    if not (all(c["sizes_match"].values()) and c["index_max_lt_V"] and c["normals_unit"] < 1e-4 and c["ao_in_0_1"]
            and c["alpha_in_0_1"] and c["phase_in_0_N"] and c["all_finite"] and c["part_max"] < len(cr.PARTS)):
        fails.append("file consistency")
    checks_update("gate", dict(fails=fails, ok=not fails))
    sizes = {f: os.path.getsize(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT))
             if os.path.isfile(os.path.join(OUT, f))}
    checks_update("files_bytes", sizes)
    write_readme(json.load(open(os.path.join(OUT, "checks.json"))), scene, tj, meta)
    log("scene: gate " + ("OK" if not fails else "FAILED: " + "; ".join(fails)))
    done = os.path.join(OUT, "DONE")
    if not fails:
        open(done, "w").close()
    elif os.path.exists(done):
        os.remove(done)



# ---------------------------------------------------------------- README
def write_readme(ck, scene, tj, meta):
    m, ao, cp, sh, t, v, g = ck["mesh"], ck["ao"], ck["cp"], ck["shadow"], ck["tracers"], ck["voxels"], ck["gate"]
    sa = m["stl_agreement_mm"]
    pp = cp["per_part"]
    f2 = lambda x: f"{x:.2f}"
    f3 = lambda x: f"{x:.3f}"
    rows = "\n".join(f"| {n} | {m['parts']['vertex_counts'][n]:,} | {f2(pp[n]['p1'])} | {f2(pp[n]['p5'])} | "
                     f"{f2(pp[n]['p50'])} | {f2(pp[n]['p95'])} | {f2(pp[n]['p99'])} | {f2(pp[n]['p0'])} .. {f2(pp[n]['p100'])} |"
                     for n in meta["parts"])
    files = "\n".join(f"| `{k}` | {vv:,} |" for k, vv in ck["files_bytes"].items() if not k.startswith("_"))
    ff, pi = cp["floor_faces"], cp["pressure_integral"]
    irows = "\n".join(f"| {n} | {pi['per_part'][n]['cl_pressure']:+.3f} | {pi['per_part'][n]['cl_pressure_excl_contact']:+.3f} | "
                      f"{pi['per_part'][n]['cl_solver']:+.3f} |" for n in meta["parts"])
    sds = tj["speed_display_suggested"]
    cov = "\n".join(f"  - {k}: {vv['paths_visible']} paths, {vv['visible_samples']:,} visible samples, speed {vv['speed_median']:.2f} U_inf"
                    for k, vv in t["coverage"].items())
    txt = f"""# Scene assets for the Aero F1 video

Built by `build_assets.py` in this directory (re-runnable: `python3 build_assets.py`,
or one stage: `mesh ao cp shadow tracers voxels scene`; about 2.5 min on one core).
Every number below is read from `checks.json`, which the script writes; `DONE` is
touched only when the gate in the `scene` stage passes (gate: {"OK" if g["ok"] else "FAILED " + "; ".join(g["fails"])}).

Inputs (read only): the Size-40 run `{RUN}` (`mean_fields.npz`,
`geometry.npz`, `summary.json`), the driver `{CAR_RUN}` (`PARTS`,
`FLOOR_LOFT`, `build_geometry`), the car SDF `{GEN}`
and, for one check only, `{STL}`.

## Conventions

- Metres, STL axes: x downstream (car nose at x = 0), y up (road at y = 0), z across. Little-endian.
- Solver placement: grid = s * mm + off with s = {scene['transform']['scale_cells_per_mm']:.9f} cells/mm,
  off = {[round(o, 6) for o in scene['transform']['off']]}; lattice node index i sits at grid i + 0.5, so
  node = 1000 s m + off - 0.5. One cell = {scene['cell_m']:.6f} m.
- Car bbox {[round(x, 4) for x in meta['bbox_min']]} .. {[round(x, 4) for x in meta['bbox_max']]} m.
- One time mapping for everything that moves: S = {tj['steps_per_second']} lattice steps per video second
  ({tj['steps_per_frame']:g} steps per frame at {tj['fps']} fps). The free stream (u0 = {tj['u0_lattice']}) and the rolling
  road move at {tj['u_inf_m_per_video_s']:.4f} m per video second = {tj['u_inf_m_per_frame']:.4f} m per frame; the car
  length (5.5 m) takes {5.5 / tj['u_inf_m_per_video_s']:.2f} s. Wheels (if rotated): {scene['wheels']['omega_rad_per_video_s']:.3f} rad per
  video second about the axles x = {scene['wheels']['front_axle_x_m']} / {scene['wheels']['rear_axle_x_m']} m, y = {scene['wheels']['axle_y_m']} m.

## Files

| file | contents |
|---|---|
| `car_meta.json` | vertex_count {meta['vertex_count']:,}, index_count {meta['index_count']:,} ({meta['triangle_count']:,} triangles), bbox, parts, cp_range_suggested {meta['cp_range_suggested']} (also cp_range_tight {meta['cp_range_tight']}, per-part Cp and AO percentiles) |
| `car_pos.f32` | float32 (V, 3) vertex positions, m |
| `car_nrm.f32` | float32 (V, 3) unit normals from the SDF gradient |
| `car_idx.u32` | uint32 (T, 3) triangles, counter-clockwise seen from outside (three.js front faces) |
| `car_part.u8` | uint8 (V) index into `parts` = {meta['parts']} (3 = wheels: matte tyres) |
| `car_ao.f32` | float32 (V) baked ambient occlusion, 1 = open, 0 = fully occluded |
| `car_cp.f32` | float32 (V) time-averaged surface pressure coefficient, relative to the inlet plane (the solver's force reference) |
| `car_cp_local.f32` | extension: float32 (V) display Cp relative to the local far-field static pressure Cp_ff(x), tyre-road wedge faded to 0 (see below); range {meta['cp_local_range_suggested']} |
| `road_shadow.png` | 8-bit grey {sh['size'][0]} x {sh['size'][1]}, 1 = unshadowed; mapping in `road_shadow.json` (and `scene.json`) |
| `road_shadow.json` | x0 {scene['shadow']['x0']}, x1 {scene['shadow']['x1']}, z0 {scene['shadow']['z0']}, z1 {scene['shadow']['z1']} m, y_road 0; pixel (row r, col c) is centred at x = x0 + (c + 0.5)(x1 - x0)/width, z = z0 + (r + 0.5)(z1 - z0)/height; with TextureLoader (flipY) u = (x - x0)/(x1 - x0), v = 1 - (z - z0)/(z1 - z0) |
| `road_shadow.f32` | extension: the same image as float32 (height, width), undithered |
| `tracer_pos.f32` | float32 (P, N, 3) = ({tj['P']}, {tj['N']}, 3) path samples, m, one per video frame |
| `tracer_speed.f32` | float32 (P, N) \\|u\\|/U_inf of the mean field at each sample |
| `tracer_alpha.f32` | float32 (P, N) 0..1, every fade and kill included |
| `tracer_phase.i32` | int32 (P, K) = ({tj['P']}, {tj['K']}) integer frame phases |
| `tracers.json` | P, N, K, fps, steps_per_second S, trail_frames T = {tj['trail_frames']}, u_inf_m_per_video_s, cell_m, rules, suggested speed colours |
| `voxels_surface.f32` | float32 ({v['surface_voxels']:,}, 3) centres of the run's solid cells that touch fluid, m (cube edge = one cell) |
| `wall_points.f32` | float32 ({v['wall_points']:,}, 3) Bouzidi wall points (fluid node + q e_i), m |
| `scene.json` | y_road_m, car_bbox, domain_bbox_m, cell_m, S, u_inf_m_per_video_s, transform, wheels, shadow mapping |
| `checks.json` | every self-check below, as measured |
| `DONE` | empty; written last, only if the gate passes |

Playback rule (tracers): at video frame f, particle (p, k) is at sample a = (f + phase[p, k]) mod N of
path p; its trail covers samples max(0, a - T) .. a. 690 % {tj['N']} == 0, so frame 690 is frame 0
({tj['loops_per_video']} loops of every path per video). Draw each trail sample with its own `tracer_alpha` (times any
taper you like): alpha is 0 at sample 0 and from sample N - 1 - T on, so a trail that wraps is already
invisible; after a kill alpha is 0 and the position is frozen at the last good sample, so a killed
trail drains into that point within T frames. Colour by `tracer_speed` on a diverging map, neutral at
1.0 (free stream); suggested ends slow {sds['slow']} / fast {sds['fast']} ({sds['rule']}). Legend: "{tj['legend']}".

## How each asset is made, and its checks

### Car mesh (`mesh`)
- Marching cubes (scikit-image) on the generator's `car_sdf` sampled every {m['spacing_m'] * 1000:.0f} mm
  ({m['sdf_grid'][0]} x {m['sdf_grid'][1]} x {m['sdf_grid'][2]}), samples offset off the round numbers and mirrored
  about z = 0 exactly as `make_tunnel_car.py` does (the STL used 22.5 mm). Contact-patch vertices
  below 1 mm are put on the road (y = 0), as in the STL.
- Welded (vertices within 1 um merged: {m['merged_vertices']}; degenerate triangles dropped: {m['degenerate_dropped']}).
  Result: {m['vertex_count']:,} vertices, {m['triangle_count']:,} triangles (limit 1.5M). Closed and manifold: boundary
  edges {m['boundary_edges']}, non-manifold edges {m['nonmanifold_edges']}, directed-edge duplicates {m['directed_edge_duplicates']}
  (consistent winding), {m['components']} connected component, Euler characteristic {m['euler_characteristic']} (genus
  {(2 - m['euler_characteristic']) // 2}: suspension, halo and wing loops). Volume {m['volume_m3']:.3f} m^3, area
  {m['area_m2']:.2f} m^2, outward (positive signed volume).
- Normals: central differences of `car_sdf` with a {m['normals']['eps_m'] * 1000:.1f} mm step, normalised;
  |grad| median {m['normals']['grad_mag']['p50']:.3f} (the blended SDF is not an exact distance everywhere, so
  only the direction is used); {m['normals']['fallback_face_normals']} vertices fall back to the area-weighted face normal
  (|grad| < 0.2 or pointing against it); dot with face normals p1 {m['normals']['dot_with_face_normals']['p1']:.3f}, median
  {m['normals']['dot_with_face_normals']['p50']:.5f}.
- Distance to the SDF zero level: |car_sdf| at the vertices mean {m['sdf_at_vertices_mm']['abs_mean']:.3f} mm,
  p99 {m['sdf_at_vertices_mm']['abs_p99']:.2f} mm, max {m['sdf_at_vertices_mm']['abs_max']:.2f} mm (rear-flap leading edge).
- Agreement with `tunnel_car.stl` (150k area-weighted samples each way, exact point-triangle distance):
  STL to new median {sa['stl_to_new']['p50']:.2f} mm, p99 {sa['stl_to_new']['p99']:.2f}, p99.9 {sa['stl_to_new']['p99.9']:.2f},
  max {sa['stl_to_new']['p100']:.2f} mm; new to STL median {sa['new_to_stl']['p50']:.2f}, p99 {sa['new_to_stl']['p99']:.2f},
  p99.9 {sa['new_to_stl']['p99.9']:.2f}, max {sa['new_to_stl']['p100']:.2f} mm. The STL's own distance from the analytic
  surface reaches {sa['abs_car_sdf_at_stl_samples']['p100']:.2f} mm (p99 {sa['abs_car_sdf_at_stl_samples']['p99']:.2f}), at sharp
  creases its 22.5 mm sampling rounds off ({sa['where_largest']}). So the max differences are the
  STL's error, not this mesh's. Pass rule: max < the STL spacing 22.5 mm ({sa['pass_max_lt_stl_spacing']}) and
  p99.9 < this mesh's 9 mm spacing ({sa['pass_p999_lt_new_spacing']}); {sa['frac_samples_gt_new_spacing'] * 100:.3f}% of samples are
  more than 9 mm apart.

### Parts (`car_part.u8`)
The rule `build_geometry` uses for the solver's labels: the first part in `PARTS` order whose SDF is
negative, else the part with the smallest SDF; evaluated {m['parts']['probe_depth_m'] * 1000:.0f} mm inside the surface along
the normal (on the surface itself every part SDF is near zero). {m['parts']['probe_points_inside_no_part']:,} probe points
lie in none of the parts (blend fillets) and take the nearest part. Vertex counts:
{", ".join(f"{k} {vv:,}" for k, vv in m['parts']['vertex_counts'].items())}.

### Ambient occlusion (`car_ao.f32`)
{ao['method']}. AO p1 {ao['all']['p1']:.2f}, p5 {ao['all']['p5']:.2f}, median {ao['all']['p50']:.2f}, p95 {ao['all']['p95']:.2f};
floor underside median {ao['floor_underside_median']:.2f}, upward faces median {ao['upward_faces_median']:.2f}; per part median
{", ".join(f"{k} {vv:.2f}" for k, vv in ao['per_part_median'].items())}. AO < 0.05 on {ao['near_zero']['count']:,} vertices:
{ao['near_zero']['tyre_contact_patches']:,} on the tyre contact patches (wheel vertices below 60 mm, facing the road) and
{ao['near_zero']['elsewhere']:,} elsewhere ({", ".join(f"{k} {vv}" for k, vv in ao['near_zero']['elsewhere_parts'].items() if vv)}; within
{ao['near_zero']['elsewhere_bbox']} m: the floor of the cockpit opening around the helmet's base).

### Surface pressure (`car_cp.f32`)
rho_inf = {cp['rho_inf']:.7f} ({cp['rho_inf_source']}). {cp['formula']}. Sampled {cp['sample']}:
{cp['sample_distance_cells_counts']} vertices at each distance; {cp['nearest_fluid_fallback']:,} vertices with no fluid node in
any of those cells take the nearest fluid node: {"; ".join(f"{k} {vv['count']} within {vv['bbox_min']} .. {vv['bbox_max']} m" for k, vv in cp['fallback_where'].items())}
(the tyre bottoms against the road, and the cockpit opening, which the 50 mm grid fills in). NaN: {cp['nan_count']}.

| part | vertices | p1 | p5 | median | p95 | p99 | min .. max |
|---|---|---|---|---|---|---|---|
{rows}

The tyre contact patches (wheel vertices below 60 mm, {cp['contact_patch']['count']:,} vertices) reach
Cp {cp['contact_patch']['cp']['p0']:.1f} .. {cp['contact_patch']['cp']['p100']:.1f}: the wedge where the rolling tyre meets the moving
road, three cells of fluid at most. Outside them Cp p1 / p99 = {cp['excluding_contact_p1_p99'][0]:.3f} / {cp['excluding_contact_p1_p99'][1]:.3f},
so the suggested display range is {cp['cp_range_suggested']} (rounded outward to 0.25; {cp['frac_vertices_outside_suggested'] * 100:.1f}%
of all vertices fall outside it and should clamp); a tighter option is {cp['cp_range_tight']} ({cp['cp_range_tight_rule']}).
Floor underside median Cp {cp['floor_underside_median']:.3f}, exposed floor top side {cp['floor_topside_median']:.3f}, body upward faces
{cp['body_upward_median']:.3f}: most of the car sits in suction, so the Cp map will not show the floor as
much bluer than the body. By area: the floor's underside is {ff['underside_area_m2']:.2f} m^2 at mean Cp {ff['underside_mean_cp']:.3f}, its
exposed top {ff['exposed_top_area_m2']:.2f} m^2 at {ff['exposed_top_mean_cp']:.3f} (the rest of its top is covered by the body).

Cross-check of this Cp against the solver's forces: integrating -Cp n dA over each part's faces
(pressure only, no shear; A_ref = {pi['A_ref_m2']:.3f} m^2, the solver's frontal area) gives

| part | Cl from surface Cp | Cl from surface Cp, no contact patches | solver Cl (summary.json) |
|---|---|---|---|
{irows}

so the per-vertex Cp carries the solver's lift split wherever the wall is not the tyre-road wedge
(the wheels' value hangs on the contact-patch extremes, which the solver also feels).

### Display pressure (`car_cp_local.f32`, extension added by the review fixes)
The tunnel is confined (4 m slip ceiling, 6.4 m periodic span, 5.7% blockage) and the static pressure falls along x,
so the air around the car sits below the inlet plane: Cp_ff(x) = {", ".join(f"{float(k):g} m: {vv:+.3f}" for k, vv in cp['local']['cp_ff_at_x_m'].items())}
({cp['local']['formula']}). Inlet-referenced Cp therefore paints almost the whole car the same suction colour.
`car_cp_local.f32` = {cp['local']['formula'].split(';')[0]}, with {cp['local']['w_tyre']}
({cp['local']['tyre_faded_vertices']:,} tyre vertices faded). Suggested symmetric range {cp['local']['range_suggested']}
({cp['local']['range_rule']}). Medians: floor underside {cp['local']['floor_underside_median']:+.3f}, exposed floor top
{cp['local']['floor_topside_median']:+.3f}, body upward faces {cp['local']['body_upward_median']:+.3f}: the underside is in no more
suction than the top of the car (no ground-effect suction at this resolution and Re). Use it for colour only; forces stay
the solver's (summary.json), and numbers/compute_numbers.py re-references the per-part split the same way.

### Road contact shadow (`road_shadow.png`)
Over x {sh['box'][0]} .. {sh['box'][1]} m, z {sh['box'][2]} .. {sh['box'][3]} m ({scene['shadow']['texel_m'][0] * 1000:.2f} x {scene['shadow']['texel_m'][1] * 1000:.2f} mm texels).
A soft shadow sphere-traced through `car_sdf` toward a mostly overhead light (direction to the light
{[round(x, 3) for x in scene['shadow']['light_direction_to_light']]}, penumbra k = {scene['shadow']['penumbra_k']}, then blurred {sh['directional_blur_texels']} texels)
and hemisphere AO from the car (17 directions x 5 distances): shade = (1 - {sh['mix_shadow_ao'][0]} (1 - shadow)) (1 - {sh['mix_shadow_ao'][1]} occlusion),
Gaussian blur 1.2 texels, faded to exactly 1 over the outer 6% (x) / 10% (z) of the texture,
dithered to 8 bits. Measured: min {sh['min']:.3f} (contact patches), under the floor median {sh['under_floor_median']:.2f},
under the front wing median {sh['under_front_wing_median']:.2f}, border min {sh['border_min']:.4f}.

### Tracers
- Field: the run's time-averaged velocity (steps 6000-12000), u = 0 in the solid nodes, trilinear in
  the node grid (z periodic). RK4, {SUBSTEPS} substeps per frame ({tj['steps_per_frame'] / SUBSTEPS:g} lattice steps each).
- Seeds: a rake at x = {tj['rake']['x_m']:.3f} m ({tj['rake']['ahead_of_nose_m']} m ahead of the nose), mirrored in z:
  {", ".join(f"{k} {vv}" for k, vv in tj['rake']['group_counts'].items())} (P = {tj['P']}; K = {tj['K']} particles per path,
  {t['visible']['particles_on_screen']:,} in all). The rear-wing-tip group is back-traced: {t['backtrace']['targets_half']} targets per side
  just ahead of the endplates (x = {t['backtrace']['target']['x']} m, y {t['backtrace']['target']['y']} m, |z| {t['backtrace']['target']['z']} m) are
  integrated backwards (RK4, same field) to the rake; {t['backtrace']['reached_rake_half']} per side arrive (the rest reach the car
  or stall) and land at y {t['backtrace']['seed_y_range'][0]:.2f}-{t['backtrace']['seed_y_range'][1]:.2f} m, well below the wing: the air rises over the car.
- Coverage (paths with visible samples in each region; median speed there):
{cov}
- Alpha: {tj['alpha_rule']['disturbance']}; {tj['alpha_rule']['life']}; {tj['alpha_rule']['kill']}.
- Kills: {t['kills']['car']} paths reach the car, {t['kills']['domain']} leave the useful domain (exit side, within one frame's travel of the limit: {t['kills']['domain_exit_side']}), {t['kills']['none']} live the full N.
- Nothing outruns the flow: per-frame displacement / (frame length x the largest field speed at the
  two samples and the midpoint) max {t['outrun']['max_ratio']:.4f}, p99 {t['outrun']['p99_ratio']:.4f} (above 1 by the curvature of the
  speed along the step, at most {(t['outrun']['max_ratio'] - 1) * 100:.1f}%); largest displacement {t['outrun']['max_disp_m_per_frame'] * 1000:.1f} mm per frame against
  a field maximum of {t['outrun']['field_speed_max_m_per_frame'] * 1000:.1f} mm per frame (free stream {t['outrun']['free_stream_m_per_frame'] * 1000:.1f}).
  No visible sample stands still ({t['frozen_samples_visible']} frozen visible samples); alpha changes by at most
  {t['alpha_max_change_per_frame']:.3f} per frame.
- Never inside the car: {t['inside_car']['visible_samples']:,} visible samples (alpha > 0.01), {t['inside_car']['n_visible_alpha_gt_0p01_with_sdf_lt_0']} with SDF < 0;
  min SDF at visible samples {t['inside_car']['min_sdf_visible_mm']:.1f} mm, at the 1/4, 1/2, 3/4 points of visible trail segments
  {t['inside_car']['min_sdf_on_visible_segments_mm']:.1f} mm, at any stored sample {t['inside_car']['min_sdf_any_stored_sample_mm']:.1f} mm (the kill test runs at every
  substep; the closest substep was {t['inside_car']['min_sdf_any_substep_mm']:.1f} mm, that path is killed there).
- Visible: {t['visible']['frac_samples_alpha_gt_0p01'] * 100:.1f}% of samples; heads visible per frame {t['visible']['frac_heads_visible_per_frame']['min'] * 100:.1f}% ..
  {t['visible']['frac_heads_visible_per_frame']['max'] * 100:.1f}% (the phases spread every path's particles evenly, so frame 0 is fully developed).
  Disturbance along the paths: median {t['disturbance']['dev_percentiles_all']['p50']:.2f}; at the rake
  median {t['disturbance']['dev_upstream_rake']['p50']:.3f}, max {t['disturbance']['dev_upstream_rake']['p100']:.3f} (the bluff car slows the air
  that far ahead, so the ramp starts at {DEV_EDGES[0]}).
- Loop: 690 % N == 0 {t['periodicity']['divides']}; phase rule at f = 0 equals f = 690 {t['periodicity']['phase_f0_equals_f690']}; max alpha at the
  wrap samples (a = 0 and a >= N - 1 - T) {t['periodicity']['max_alpha_at_wrap_samples']}.

### Voxel overlay
`build_geometry(40)` from the driver reproduces the run's solid mask ({v['solid_matches_run_geometry']}, {v['solid_cells']:,}
solid cells); {v['surface_voxels']:,} of them touch fluid (6-neighbours; z periodic; the road is not fluid). Wall points:
`aero.lbm.boundary3d.build_surface_links_3d(solid, phi)`, the call the solver makes, with
`Solver3D.link_wall_points`' formula: {v['wall_points']:,} links, the run's n_links {v['run_n_links']:,} ({v['wall_points_match_run']}).
|car_sdf| at the wall points median {v['abs_sdf_at_wall_points_mm']['p50']:.2f} mm, p99 {v['abs_sdf_at_wall_points_mm']['p99']:.2f},
max {v['abs_sdf_at_wall_points_mm']['p100']:.1f} mm (q interpolates phi linearly along each link).

### File consistency
Sizes match the counts: {all(ck['consistency']['sizes_match'].values())}; indices < V: {ck['consistency']['index_max_lt_V']}; normals unit to
{ck['consistency']['normals_unit']:.1e}; AO, alpha in 0..1, phases in 0..N-1, every float finite: {ck['consistency']['all_finite']}.

| file | bytes |
|---|---|
{files}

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
"""
    open(os.path.join(OUT, "README.md"), "w").write(txt)


STAGES = dict(mesh=stage_mesh, ao=stage_ao, cp=stage_cp, shadow=stage_shadow, shadow_compose=compose_shadow,
              tracers=stage_tracers, voxels=stage_voxels, scene=stage_scene)
DEFAULT = ["mesh", "ao", "cp", "shadow", "tracers", "voxels", "scene"]

if __name__ == "__main__":
    todo = sys.argv[1:] or DEFAULT
    if os.path.exists(os.path.join(OUT, "DONE")) and todo != ["scene"]:
        os.remove(os.path.join(OUT, "DONE"))
    for st in todo:
        t0 = time.time()
        log(f"== {st}")
        STAGES[st]()
        log(f"== {st} done in {time.time()-t0:.0f}s")
