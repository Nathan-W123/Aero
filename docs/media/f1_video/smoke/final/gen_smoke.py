#!/usr/bin/env python3
"""Production smoke for the Aero F1 video: dye filaments (streaklines) through the solver's UNSTEADY
velocity field (prototype B, switched to the continuation snapshots, with the review's fixes).

Each nozzle releases R dye particles per video frame; the particles of one nozzle, in release order,
form one filament (a streakline).  Every particle is advected through u(x, t) of the solver with RK4 at
NS substeps per video frame (12 lattice steps per frame, the video's one time mapping).  Nothing else
moves the dye: no noise, no jitter, no procedural motion.  Purely visual per-particle values stored
with it: the dye amount (release modulation x fades x disturbance gate x slow-dye fade) and the
filament's line density lambda = initial spacing / current spacing (dye conservation along the filament).

    nice -n 19 python3 gen_smoke.py [--manifest M.json] [--out DIR] [--last 689] [--probe f,f,...]

Velocity u(q, t), q = lattice node coordinates (x, y, z; node i at q = i), t = lattice steps after video
frame 0: the continuation's instantaneous snapshots (manifest: one file per steps_per_snapshot lattice
steps; video frame f is snapshot frame0_snapshot_index + f * 12 / steps_per_snapshot).  Trilinear in
space on the crop (u = 0 in the run's solid nodes), linear in time between the two snapshots that bracket
each RK4 substep (a substep never straddles a snapshot time; any spacing that is a multiple of the
substep length works).  The dye is retired (killed) before it can leave the snapshot crop, so it never
switches to another field; no velocity outside the crop is ever looked up (counted in the log).

Seamless loop (dye opacity only, nothing moves differently): the run integrates from frame T_START
(warm-up, so every filament is full) to frame 689 continuously and keeps frames -K..-1 (K = the
manifest's loop_overlap_frames) in memory.  Output frame f = sim(f) for f < 690 - K; for the last K frames
both populations are written: sim(f) with dye x (1 - w) and sim(f - 690) with dye x w,
w = smoothstep((f - 690 + K + 1) / (K + 1)).  sim(f - 690) flows continuously into sim(0) = frame 0, so
frame 689 -> frame 0 is one ordinary step of the second population, and frame 0 is a single population.

Output (DIR/): meta.json, nozzles.json, gen_log.json (per frame: exact-SDF check, outrun ratios, alive,
fills) and one file per video frame f0000.bin .. f0689.bin:  uint16 (F_f, K, 3) positions quantised over
meta.qbox, then float16 (F_f, K, 3) (dye, lambda, cut), F_f = F (or 2 F on the cross-fade frames, population
A first).  Slot k of filament i holds the particle released k / R frames before the frame.

fix2 (review of the first smoke cut; drawing data only, no particle moves differently):
  - cut = 1 on slot k: the page must not draw the ribbon between slots k and k + 1, because the straight chord
    between the two particles comes within CUT_M of the car (it went round the car on two sides, so the strip
    would cross the solid).  Tested with the exact car SDF every CHORD_STEP along the chord.
  - lambda is min(local, smoothed): a single long, stretched segment keeps its own low line density (the
    smoothing over LAM_SMOOTH slots used to lift it to its neighbours' value, so long straight chords were
    drawn almost as dense as the filament around them).
  - the slow-dye fade (SLOW_*) has a floor (SLOW_FLOOR): dye trapped in the recirculation behind the car is
    dimmed, no longer removed.
"""
import argparse
import importlib.util
import json
import os
import time

import numpy as np
import numba as nb
from scipy.ndimage import uniform_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.dirname(os.path.dirname(HERE)) if os.path.isdir(os.path.join(HERE, "..", "..", "car2")) else os.path.dirname(os.path.dirname(os.path.dirname(HERE)))   # data root (car2/): the pipeline folder (smoke/final/../..) if it holds car2/, else its parent (the layout the video was made in)
RUN = f"{S}/car2/runs/s40_re2750"          # read only (geometry)
MANIFEST = f"{S}/car2/runs/s40_re2750_unsteady/manifest.json"   # read only
GEN = next((os.path.join(p, "samples", "stl", "make_tunnel_car.py") for p in (os.path.abspath(os.path.join(HERE, *[".."] * k)) for k in range(1, 9)) if os.path.isfile(os.path.join(p, "samples", "stl", "make_tunnel_car.py"))), "/home/user/Aero/samples/stl/make_tunnel_car.py")   # read only (car SDF): the Aero repo above this file, else the original clone

FPS = 30
STEPS_PER_FRAME = 12          # 360 lattice steps per video second
VIDEO_FRAMES = 690
U0 = 0.1                      # lattice free stream
NS = 4                        # RK4 substeps per video frame (3 lattice steps each)
R = 2                         # releases per frame per nozzle
A = 250                       # filament length in frames of age
K = A * R                     # slots per filament
KILL_M = 0.025                # dye removed within 25 mm of the car surface (SDF grid, every substep)
SDF_FADE = (0.025, 0.09)      # and faded in from there
ROAD_FADE = (0.004, 0.03)     # dye fades out towards the road (m above it)
DEV_EDGES = (0.15, 0.40)      # disturbance gate smoothstep on |u - U0 x| / U0
GATE_DECAY = 25.0             # frames: the gate remembers disturbance (exp decay) once the dye leaves it
# kill box (m): kept >= 1.5 cells inside the snapshot crop (x -1.50..11.65, y ..2.375, |z| ..2.375 m)
DOMAIN = dict(x_min=-1.40, x_max=11.0, y_min=0.004, y_max=2.30, z_abs_max=2.28)
X_FADE = (9.0, 10.8)          # dye fades out downstream (m)
Y_FADE = (1.90, 2.25)         # ... towards the top of the crop
Z_FADE = (1.90, 2.25)         # ... and its sides
AGE_FADE_IN = 6.0             # frames (a soft start at the nozzle, no hard-edged wedge)
AGE_FADE_OUT = 70.0           # frames before age A
LAM_SMOOTH = 9                # slots: lambda is smoothed along the filament (log space)
# slow, trapped dye (review fix): a particle's 'slow count' grows by 1 per frame below SLOW_U x U0 and
# falls by SLOW_RECOVER per frame above it; its dye fades out between SLOW_FADE[0] and SLOW_FADE[1]
SLOW_U = 0.12
SLOW_RECOVER = 2.0
SLOW_FADE = (30.0, 70.0)
SLOW_FLOOR = 0.45             # fix2: trapped dye keeps this share of its dye (was 0: removed)
CUT_M = 0.010                 # fix2: no ribbon on a chord that comes within 10 mm of the car (exact SDF)
CHORD_STEP = 0.008            # fix2: chord sample spacing (m) for that test
QLO = np.array([-1.5, 0.0, -3.0])
QHI = np.array([12.0, 3.6, 3.0])
SDF_BOX = ((-0.40, 5.90), (0.0, 1.30), (-1.30, 1.30))
SDF_H = 0.02

# ------------------------------------------------------------------ nozzles (metres, +z side, mirrored)
# name, list of centres, cluster: list of (dy, dz) offsets, gain (visual dye strength)
C5 = [(0.0, 0.0), (0.03, 0.0), (-0.03, 0.0), (0.0, 0.03), (0.0, -0.03)]
C3Z = [(0.0, 0.0), (0.0, 0.035), (0.0, -0.035)]
C3Y = [(0.0, 0.0), (0.03, 0.0), (-0.03, 0.0)]
NOZZLES = [
    ("fw_tip", [(0.10, 0.50, 0.86), (0.10, 0.30, 1.00), (0.40, 0.49, 0.88), (0.30, 0.19, 1.00)], C5, 1.0),
    ("fw_main", [(-0.08, 0.24, 0.62)], C3Y, 0.7),
    ("tyre_front", [(0.62, 0.62, 0.84)], C5, 0.8),
    ("floor", [(1.45, 0.06, 0.07), (1.45, 0.06, 0.20), (1.45, 0.06, 0.32), (1.45, 0.11, 0.14),
               (1.45, 0.11, 0.27), (2.05, 0.07, 0.48), (2.05, 0.07, 0.64), (2.05, 0.11, 0.56)], [(0.0, 0.0)], 0.55),
    # added (review graft from A's skin ports): under the floor ahead of the diffuser, so the diffuser's outflow shows
    # (a floor-edge group was tried and dropped: its dye hugs the floor edge and outlines the car like a glow)
    ("diffuser", [(3.90, 0.08, 0.15), (3.90, 0.08, 0.42)], C3Z, 0.6),
    ("tyre_rear", [(4.25, 0.80, 0.80)], C3Z, 0.7),
    ("rw_tip", [(4.84, 1.02, 0.49), (4.84, 0.80, 0.55), (5.20, 1.06, 0.47)], C5, 1.0),
    ("rw_te", [(5.57, 0.90, 0.0), (5.57, 0.90, 0.20), (5.57, 0.88, 0.36)], C3Y, 0.8),
]
# release modulation (visual: how much dye leaves the nozzle when) -- periodic over the video
# m(r) = base + (1 - base) s^p,  s = 1/2 + 1/2 sum a_i cos(2 pi n_i r / 690 + phi_i) / sum a_i, phases per nozzle
# cluster (a cluster puffs together, like one smoke wand); every n_i divides the video, so m(r + 690) = m(r)
PUFF = dict(n=[23, 37, 59], a=[1.0, 0.7, 0.5], base=0.18, p=2.2)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = np.load(os.path.join(RUN, "geometry.npz"))
SCALE = float(G["scale"])
OFF = np.asarray(G["off"], dtype=np.float64)
SOLID = G["solid"]
NZ, NY, NX = SOLID.shape
CELL = 1.0 / (1000.0 * SCALE)


def m_to_q(P):
    return np.asarray(P, dtype=np.float64) * (1000.0 * SCALE) + OFF - 0.5


def q_to_m(Q):
    return (np.asarray(Q, dtype=np.float64) + 0.5 - OFF) / (1000.0 * SCALE)


# ------------------------------------------------------------------ numba kernels
@nb.njit(cache=True, inline="always")
def _tri(U, x, y, z):
    """Trilinear interpolation of U (nz, ny, nx, 3) at crop coords; clamped (the caller keeps q inside)."""
    nz, ny, nx = U.shape[0], U.shape[1], U.shape[2]
    if x < 0.0:
        x = 0.0
    if x > nx - 1 - 1e-6:
        x = nx - 1 - 1e-6
    if y < 0.0:
        y = 0.0
    if y > ny - 1 - 1e-6:
        y = ny - 1 - 1e-6
    if z < 0.0:
        z = 0.0
    if z > nz - 1 - 1e-6:
        z = nz - 1 - 1e-6
    i0 = int(x)
    j0 = int(y)
    k0 = int(z)
    fx = x - i0
    fy = y - j0
    fz = z - k0
    ox = 0.0
    oy = 0.0
    oz = 0.0
    for c in range(3):
        c00 = U[k0, j0, i0, c] * (1 - fx) + U[k0, j0, i0 + 1, c] * fx
        c01 = U[k0, j0 + 1, i0, c] * (1 - fx) + U[k0, j0 + 1, i0 + 1, c] * fx
        c10 = U[k0 + 1, j0, i0, c] * (1 - fx) + U[k0 + 1, j0, i0 + 1, c] * fx
        c11 = U[k0 + 1, j0 + 1, i0, c] * (1 - fx) + U[k0 + 1, j0 + 1, i0 + 1, c] * fx
        v = (c00 * (1 - fy) + c01 * fy) * (1 - fz) + (c10 * (1 - fy) + c11 * fy) * fz
        if c == 0:
            ox = v
        elif c == 1:
            oy = v
        else:
            oz = v
    return ox, oy, oz


@nb.njit(cache=True, inline="always")
def _vel(x, y, z, tau, uA, uB, lo, outside):
    """u(q, t): q node coords, tau in [0, 1] between snapshot uA (0) and uB (1).  Outside the crop
    (never reached by live dye, which is killed 1.5 cells inside it) the free stream; counted."""
    cz, cy, cx = uA.shape[0], uA.shape[1], uA.shape[2]
    xl = x - lo[0]
    yl = y - lo[1]
    zl = z - lo[2]
    # below the first node row (y < 0.025 m, the road is at q = -0.5) the bottom row is used (clamped)
    if xl < 0.0 or xl > cx - 1 or yl < -0.5 or yl > cy - 1 or zl < 0.0 or zl > cz - 1:
        outside[0] += 1
        return 0.1, 0.0, 0.0
    ax, ay, az = _tri(uA, xl, yl, zl)
    bx, by, bz = _tri(uB, xl, yl, zl)
    return (1 - tau) * ax + tau * bx, (1 - tau) * ay + tau * by, (1 - tau) * az + tau * bz


@nb.njit(cache=True, inline="always")
def _sdf(qx, qy, qz, sdf, slo, sh, scale, off):
    mx = (qx + 0.5 - off[0]) / (1000.0 * scale)
    my = (qy + 0.5 - off[1]) / (1000.0 * scale)
    mz = (qz + 0.5 - off[2]) / (1000.0 * scale)
    gx = (mx - slo[0]) / sh
    gy = (my - slo[1]) / sh
    gz = (mz - slo[2]) / sh
    nx, ny, nz = sdf.shape[0], sdf.shape[1], sdf.shape[2]
    if gx < 0.0 or gy < 0.0 or gz < 0.0 or gx > nx - 1 or gy > ny - 1 or gz > nz - 1:
        return 1.0
    i0 = min(int(gx), nx - 2)
    j0 = min(int(gy), ny - 2)
    k0 = min(int(gz), nz - 2)
    fx = gx - i0
    fy = gy - j0
    fz = gz - k0
    c00 = sdf[i0, j0, k0] * (1 - fx) + sdf[i0 + 1, j0, k0] * fx
    c01 = sdf[i0, j0 + 1, k0] * (1 - fx) + sdf[i0 + 1, j0 + 1, k0] * fx
    c10 = sdf[i0, j0, k0 + 1] * (1 - fx) + sdf[i0 + 1, j0, k0 + 1] * fx
    c11 = sdf[i0, j0 + 1, k0 + 1] * (1 - fx) + sdf[i0 + 1, j0 + 1, k0 + 1] * fx
    return (c00 * (1 - fy) + c01 * fy) * (1 - fz) + (c10 * (1 - fy) + c11 * fy) * fz


@nb.njit(cache=True, parallel=True)
def advance_sub(pos, alive, first_sub, s, dt, t0, th, t1, uA, uB, lo, sdf, slo, sh, scale, off,
                kill_m, dom_lo, dom_hi, min_sdf, outside):
    """One RK4 substep (number s of the frame, dt lattice steps, snapshot-interval fractions t0, th, t1
    at its start, middle and end) for every live particle with first_sub <= s.  Kills (alive = False,
    position kept) a particle whose substep lands within kill_m of the car or outside the kill box."""
    n = pos.shape[0]
    for p in nb.prange(n):
        if not alive[p] or first_sub[p] > s:
            continue
        x = pos[p, 0]
        y = pos[p, 1]
        z = pos[p, 2]
        oc = outside[p:p + 1]
        k1x, k1y, k1z = _vel(x, y, z, t0, uA, uB, lo, oc)
        k2x, k2y, k2z = _vel(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y, z + 0.5 * dt * k1z, th, uA, uB, lo, oc)
        k3x, k3y, k3z = _vel(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y, z + 0.5 * dt * k2z, th, uA, uB, lo, oc)
        k4x, k4y, k4z = _vel(x + dt * k3x, y + dt * k3y, z + dt * k3z, t1, uA, uB, lo, oc)
        nx_ = x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        ny_ = y + dt / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y)
        nz_ = z + dt / 6.0 * (k1z + 2 * k2z + 2 * k3z + k4z)
        d = _sdf(nx_, ny_, nz_, sdf, slo, sh, scale, off)
        if d < min_sdf[p]:
            min_sdf[p] = d
        if d < kill_m or nx_ < dom_lo[0] or nx_ > dom_hi[0] or ny_ < dom_lo[1] or ny_ > dom_hi[1] or \
                nz_ < dom_lo[2] or nz_ > dom_hi[2]:
            alive[p] = False
            continue
        pos[p, 0] = nx_
        pos[p, 1] = ny_
        pos[p, 2] = nz_


@nb.njit(cache=True, parallel=True)
def sample(pos, uA, uB, lo, tau, out, outside):
    for p in nb.prange(pos.shape[0]):
        a, b, c = _vel(pos[p, 0], pos[p, 1], pos[p, 2], tau, uA, uB, lo, outside[p:p + 1])
        out[p, 0] = a
        out[p, 1] = b
        out[p, 2] = c


@nb.njit(cache=True, parallel=True)
def sdf_at(pos, sdf, slo, sh, scale, off, out):
    for p in nb.prange(pos.shape[0]):
        out[p] = _sdf(pos[p, 0], pos[p, 1], pos[p, 2], sdf, slo, sh, scale, off)


@nb.njit(cache=True, parallel=True)
def line_density(pos, alive, s0, out):
    """lambda = s0 / s: s0 the spacing at release, s the current spacing to the neighbours along the
    filament (central difference over live neighbours, one-sided at the ends)."""
    F, Kk = pos.shape[0], pos.shape[1]
    for i in nb.prange(F):
        for k in range(Kk):
            if not alive[i, k]:
                out[i, k] = 0.0
                continue
            a = k - 1 if (k > 0 and alive[i, k - 1]) else k
            b = k + 1 if (k < Kk - 1 and alive[i, k + 1]) else k
            if a == b:
                out[i, k] = 1.0
                continue
            dx = pos[i, b, 0] - pos[i, a, 0]
            dy = pos[i, b, 1] - pos[i, a, 1]
            dz = pos[i, b, 2] - pos[i, a, 2]
            s = np.sqrt(dx * dx + dy * dy + dz * dz) / (b - a)
            v = s0[i, k] / max(s, 1e-6)
            out[i, k] = min(max(v, 1.0 / 32.0), 16.0)


# ------------------------------------------------------------------ velocity source
class SnapshotSource:
    """The continuation's instantaneous snapshots.  Snapshot n is at lattice time
    t_n = (n - frame0) * dts after video frame 0.  interval(t_mid) returns (uA, uB, tA) for the snapshot
    interval [tA, tA + dts] holding t_mid."""

    def __init__(self, manifest):
        self.man = json.load(open(manifest))
        self.pattern = (lambda p: p if os.path.isfile(p % 0) else os.path.join(os.path.dirname(os.path.abspath(manifest)), "snaps", os.path.basename(p)))(self.man["files"]["pattern"])   # the manifest's absolute path (the build session's), else snaps/ next to the manifest
        self.count = int(self.man["files"]["count"])
        self.dts = float(self.man["time"]["steps_per_snapshot"])
        self.frame0 = int(self.man["time"]["frame0_snapshot_index"])
        self.overlap = int(self.man["time"]["loop_overlap_frames"])
        box = self.man["crop"]["lattice_index_box_half_open"]
        self.lo = np.array([box["i"][0], box["j"][0], box["k"][0]], np.float64)     # x, y, z
        self.hi = np.array([box["i"][1] - 1, box["j"][1] - 1, box["k"][1] - 1], np.float64)
        self.cache = {}
        self.loaded = 0
        self.desc = (f"instantaneous snapshots {self.pattern} (one per {self.dts:g} lattice steps; video frame f = "
                     f"snapshot {self.frame0} + f x {STEPS_PER_FRAME / self.dts:g}); trilinear in space, linear in time; "
                     f"crop lattice nodes x {box['i']}, y {box['j']}, z {box['k']} (half open)")
        lo = self.lo.astype(int)
        self.sol = None

    def snap(self, n):
        if n < 0 or n >= self.count:
            raise RuntimeError(f"snapshot {n} outside 0..{self.count - 1}")
        if n not in self.cache:
            if len(self.cache) >= 3:
                self.cache.pop(min(self.cache))
            u = np.load(self.pattern % n)                    # (3, nz, ny, nx) float16
            u = np.ascontiguousarray(np.moveaxis(u, 0, -1).astype(np.float32))
            if self.sol is None:
                lo = self.lo.astype(int)
                self.sol = SOLID[lo[2]:lo[2] + u.shape[0], lo[1]:lo[1] + u.shape[1], lo[0]:lo[0] + u.shape[2]]
            u[self.sol] = 0.0                                # already exactly 0 in the files; kept as a guard
            self.cache[n] = u
            self.loaded += 1
        return self.cache[n]

    def interval(self, t0, t1):
        """Snapshot pair for a substep [t0, t1] (lattice steps after frame 0); the substep must lie in one interval."""
        tm = 0.5 * (t0 + t1)
        na = int(np.floor(tm / self.dts)) + self.frame0
        tA = (na - self.frame0) * self.dts
        if t0 < tA - 1e-9 or t1 > tA + self.dts + 1e-9:
            raise RuntimeError(f"substep [{t0}, {t1}] straddles a snapshot time (spacing {self.dts})")
        return self.snap(na), self.snap(na + 1), tA


# ------------------------------------------------------------------ helpers
def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def build_sdf_grid():
    cache = os.path.join(HERE, "_work", "sdf_grid.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["sdf"], d["lo"], float(d["h"])
    mtc = load_mod("mtc", GEN)
    xs = np.arange(SDF_BOX[0][0], SDF_BOX[0][1] + 1e-9, SDF_H)
    ys = np.arange(SDF_BOX[1][0], SDF_BOX[1][1] + 1e-9, SDF_H)
    zs = np.arange(SDF_BOX[2][0], SDF_BOX[2][1] + 1e-9, SDF_H)
    out = np.empty((len(xs), len(ys), len(zs)), np.float32)
    YY, ZZ = np.meshgrid(ys, zs, indexing="ij")
    for i, x in enumerate(xs):
        out[i] = mtc.car_sdf(np.full_like(YY, x), YY, ZZ)
    lo = np.array([xs[0], ys[0], zs[0]])
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, sdf=out, lo=lo, h=SDF_H)
    return out, lo, SDF_H


def nozzle_list():
    pts, group, gain, names, clus = [], [], [], [], []
    nc = 0
    for gi, (name, centres, cluster, g) in enumerate(NOZZLES):
        names.append(name)
        for c in centres:
            sides = (1.0, -1.0) if abs(c[2]) > 1e-9 else (1.0,)
            for sz in sides:
                for (dy, dz) in cluster:
                    pts.append((c[0], c[1] + dy, sz * (c[2] + dz)))
                    group.append(gi)
                    gain.append(g)
                    clus.append(nc)
                nc += 1
    return np.array(pts), np.array(group, np.int32), np.array(gain), names, np.array(clus, np.int32)


def puff(r, phases):
    """Release modulation at release time r (frames) for every filament; phases (F, len(n)) in turns."""
    acc = np.zeros(len(phases))
    for i, (n, a) in enumerate(zip(PUFF["n"], PUFF["a"])):
        acc += a * np.cos(2 * np.pi * (n * r / VIDEO_FRAMES + phases[:, i]))
    s_ = 0.5 + 0.5 * acc / sum(PUFF["a"])
    return PUFF["base"] + (1 - PUFF["base"]) * s_ ** PUFF["p"]


def quantise(Pm):
    t = (Pm - QLO) / (QHI - QLO)
    return np.clip(np.floor(t * 65535 + 0.5), 0, 65535).astype("<u2")


def xfade_weight(f, Kx):
    """Weight of the second population (sim(f - 690)) on output frame f; 0 before the cross-fade."""
    j = f - (VIDEO_FRAMES - Kx) + 1
    if j <= 0:
        return 0.0
    return float(smoothstep(0.0, 1.0, j / (Kx + 1.0)))


def cut_flags(pm, dye, mtc):
    """fix2: per-slot ribbon cut flags for the dye as written (float16), see the comment below."""
    # ribbon cut flags, on the chords car.html actually draws.  The page sees float16 dye; a slot with no dye
    # next to a dyed slot more than 0.08 m away is drawn at that neighbour (its dead-slot collapse: k - 1 first,
    # then k + 1).  Every segment (k, k + 1) with dye at either end is tested when its drawn chord could reach
    # within CUT_M of the car at all (L > d_k + d_k1 - 2 CUT_M, d = exact SDF at its two drawn ends); it is then
    # sampled every CHORD_STEP with the exact SDF and cut if any sample is closer than CUT_M.
    F, K = dye.shape
    cut = np.zeros((F, K))
    live = dye.astype("<f2").astype(np.float64) > 0
    Pm_ = np.concatenate([pm[:, :1], pm[:, :-1]], axis=1); lm_ = np.concatenate([live[:, :1], live[:, :-1]], axis=1)
    Pp_ = np.concatenate([pm[:, 1:], pm[:, -1:]], axis=1); lp_ = np.concatenate([live[:, 1:], live[:, -1:]], axis=1)
    cm_ = ~live & lm_ & (np.linalg.norm(Pm_ - pm, axis=-1) > 0.08)
    cp_ = ~live & ~cm_ & lp_ & (np.linalg.norm(Pp_ - pm, axis=-1) > 0.08)
    Pd = pm.copy(); Pd[cm_] = Pm_[cm_]; Pd[cp_] = Pp_[cp_]
    sv = live[:, :-1] | live[:, 1:]
    need = np.zeros((F, K), bool); need[:, :-1] |= sv; need[:, 1:] |= sv
    dex = np.full((F, K), 9.0)
    Pn = Pd[need]
    dex[need] = mtc.car_sdf(Pn[:, 0], Pn[:, 1], Pn[:, 2]) if len(Pn) else 9.0
    Lseg = np.linalg.norm(Pd[:, 1:] - Pd[:, :-1], axis=-1)
    cand = sv & (Lseg > dex[:, :-1] + dex[:, 1:] - 2 * CUT_M)
    ci, ck = np.nonzero(cand)
    n_cut_tested = len(ci)
    if len(ci):
        ns = np.maximum(2, np.ceil(Lseg[ci, ck] / CHORD_STEP).astype(int) + 1)
        seg_id = np.repeat(np.arange(len(ci)), ns)
        tt = np.concatenate([np.linspace(0.0, 1.0, n) for n in ns])
        pa_, pb_ = Pd[ci, ck], Pd[ci, ck + 1]
        pts = pa_[seg_id] + tt[:, None] * (pb_ - pa_)[seg_id]
        dmin = np.full(len(ci), 9.0)
        np.minimum.at(dmin, seg_id, mtc.car_sdf(pts[:, 0], pts[:, 1], pts[:, 2]))
        hit = dmin < CUT_M
        cut[ci[hit], ck[hit]] = 1.0
    return cut, n_cut_tested


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    ap.add_argument("--last", type=int, default=VIDEO_FRAMES - 1, help="last output frame (tests: stop early)")
    ap.add_argument("--only", default=None, help="write only these output frames (comma list); all still simulated")
    ap.add_argument("--slow-floor", type=float, default=SLOW_FLOOR, help="share of dye trapped dye keeps (0 = old fade)")
    ap.add_argument("--dump", default=None, help="save extra arrays (npz) for these output frames (tests)")
    args = ap.parse_args()
    slow_floor = float(args.slow_floor)
    dump = set(int(v) for v in args.dump.split(",")) if args.dump else set()
    os.makedirs(args.out, exist_ok=True)
    src = SnapshotSource(args.manifest)
    KX = src.overlap
    dt = STEPS_PER_FRAME / NS
    assert abs(src.dts / dt - round(src.dts / dt)) < 1e-9 or abs(dt / src.dts - round(dt / src.dts)) < 1e-9
    sdf, slo, sh = build_sdf_grid()
    mtc = load_mod("mtc", GEN)
    noz_m, ngroup, ngain, gnames, nclus = nozzle_list()
    F = len(noz_m)
    noz_q = m_to_q(noz_m)
    nsd = np.empty(F)
    sdf_at(noz_q, sdf, slo, sh, SCALE, OFF, nsd)
    nex = mtc.car_sdf(noz_m[:, 0], noz_m[:, 1], noz_m[:, 2])
    log(f"{F} filaments ({len(gnames)} groups), K = {K} slots ({A} frames x {R}); nozzle SDF min grid "
        f"{nsd.min()*1000:.0f} mm, exact {nex.min()*1000:.0f} mm; field: {src.desc}")
    assert (nex > KILL_M).all(), "a nozzle sits inside the kill distance"
    rng = np.random.default_rng(20261224)
    phases = rng.random((nclus.max() + 1, len(PUFF["n"])))[nclus]
    dom_lo = m_to_q([[DOMAIN["x_min"], DOMAIN["y_min"], -DOMAIN["z_abs_max"]]])[0]
    dom_hi = m_to_q([[DOMAIN["x_max"], DOMAIN["y_max"], DOMAIN["z_abs_max"]]])[0]
    assert dom_lo[0] > src.lo[0] + 1.4 and dom_lo[2] > src.lo[2] + 1.4 and dom_lo[1] >= src.lo[1] - 0.5, (dom_lo, src.lo)
    assert (dom_hi < src.hi - 1.4).all(), (dom_hi, src.hi)
    assert (noz_q[:, [0, 2]] > src.lo[[0, 2]] + 2).all() and (noz_q[:, 1] >= src.lo[1]).all() and (noz_q < src.hi - 2).all()

    first_out = -KX                            # frames -K..-1 feed the loop cross-fade
    T_start = first_out - A - 2                # warm-up: every slot is filled by frame -K
    n_first = src.frame0 + int(T_start * STEPS_PER_FRAME / src.dts)
    log(f"warm-up from frame {T_start} (snapshot {n_first}); output frames {first_out}..{args.last}; cross-fade K = {KX}")
    assert n_first >= 0

    pos = np.repeat(noz_q[:, None, :], K, axis=1).copy()
    alive = np.zeros((F, K), bool)
    s0 = np.ones((F, K))
    mod = np.zeros((F, K))
    gate = np.zeros((F, K))
    slowc = np.zeros((F, K))
    min_sdf = np.full((F, K), 9.0)
    lam = np.zeros((F, K))
    first_sub = np.zeros((F, K), np.int32)
    outside = np.zeros(F * K, np.int64)
    u_noz = np.empty((F, 3))
    only = set(int(v) for v in args.only.split(",")) if args.only else None
    meta = dict(variant="smoke filaments (prototype B) through the unsteady snapshots", F=F, K=K, R=R, A=A, NS=NS,
                steps_per_frame=STEPS_PER_FRAME, fps=FPS, video_frames=VIDEO_FRAMES,
                qbox=dict(lo=QLO.tolist(), hi=QHI.tolist()),
                record="f%04d.bin: uint16 (F_f, K, 3) position, m = lo + (hi - lo) q / 65535; then float16 (F_f, K, 3) "
                       "(dye, lambda, cut); slot k released k / R frames before the frame; cut = 1: no ribbon between "
                       "slots k and k + 1 (its chord comes within cut_m of the car); F_f = F, or 2 F on the loop "
                       "cross-fade frames (population sim(f) first, then sim(f - 690))",
                record_version=2, channels=3,
                groups=gnames, group=ngroup.tolist(), gain=ngain.tolist(), field=src.desc,
                manifest=os.path.abspath(args.manifest),
                cell_m=CELL, u_inf_m_per_frame=U0 * STEPS_PER_FRAME * CELL,
                loop=dict(method="dye-opacity cross-fade of two populations of the same continuous simulation",
                          overlap_frames=KX, frames=[VIDEO_FRAMES - KX, VIDEO_FRAMES - 1],
                          weights={str(f): xfade_weight(f, KX) for f in range(VIDEO_FRAMES - KX, VIDEO_FRAMES)},
                          snapshots_frame0=src.frame0, warmup_from_frame=T_start, warmup_from_snapshot=n_first),
                rules=dict(kill_m=KILL_M, sdf_fade_m=SDF_FADE, road_fade_m=ROAD_FADE, dev_edges=DEV_EDGES,
                           gate_decay_frames=GATE_DECAY, domain=DOMAIN, x_fade_m=X_FADE, y_fade_m=Y_FADE, z_fade_m=Z_FADE,
                           age_fade_in=AGE_FADE_IN, age_fade_out=AGE_FADE_OUT, slow=dict(u=SLOW_U, recover=SLOW_RECOVER,
                           fade_frames=SLOW_FADE, floor=slow_floor), puff=PUFF, cut_m=CUT_M, chord_step_m=CHORD_STEP,
                           lambda_stored="min(local, smoothed over %d slots in log space)" % LAM_SMOOTH, rk="RK4, %d substeps of %g lattice steps per frame" % (NS, dt)))
    json.dump(dict(m=noz_m.tolist(), group=ngroup.tolist(), names=gnames), open(os.path.join(args.out, "nozzles.json"), "w"))
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    held = {}                                   # frames -K..-1: (positions, dye, lambda) for the cross-fade
    flog = {}
    tw = time.time()
    tadv = 0.0
    pf = pos.reshape(-1, 3)
    al = alive.reshape(-1)
    fs_flat = first_sub.reshape(-1)
    ms = min_sdf.reshape(-1)
    for T in range(T_start, args.last):
        # frame step T -> T + 1
        t1 = time.time()
        old = pos.copy()
        old_alive = alive.copy()
        for arr in (pos, alive, s0, mod, gate, min_sdf, slowc):
            arr[:, R:] = arr[:, :-R]
        first_sub[:, :] = 0
        tf0 = STEPS_PER_FRAME * T
        uA, uB, tA = src.interval(tf0, tf0 + dt)
        sample(noz_q, uA, uB, src.lo, (tf0 - tA) / src.dts, u_noz, outside[:F])
        for j in range(R):
            # released at T + 1 - j / R: integrate from the nozzle for j / R frames
            pos[:, j] = noz_q
            alive[:, j] = True
            first_sub[:, j] = NS - (j * NS) // R
            s0[:, j] = np.linalg.norm(u_noz, axis=1) * STEPS_PER_FRAME / R
            mod[:, j] = puff(T + 1 - j / R, phases) * ngain
            gate[:, j] = 1.0
            slowc[:, j] = 0.0
            min_sdf[:, j] = 9.0
        for s in range(NS):
            ta, tb = tf0 + s * dt, tf0 + (s + 1) * dt
            uA, uB, tA = src.interval(ta, tb)
            advance_sub(pf, al, fs_flat, s, dt, (ta - tA) / src.dts, (0.5 * (ta + tb) - tA) / src.dts, (tb - tA) / src.dts,
                        uA, uB, src.lo, sdf, slo, sh, SCALE, OFF, KILL_M, dom_lo, dom_hi, ms, outside)
        tadv += time.time() - t1
        Tn = T + 1
        tfe = STEPS_PER_FRAME * Tn
        uA, uB, tA = src.interval(tfe - dt, tfe)
        u = np.empty_like(pf)
        sample(pf, uA, uB, src.lo, (tfe - tA) / src.dts, u, outside)
        spd = np.linalg.norm(u, axis=1) / U0
        dev = np.sqrt((u[:, 0] - U0) ** 2 + u[:, 1] ** 2 + u[:, 2] ** 2) / U0
        g = smoothstep(DEV_EDGES[0], DEV_EDGES[1], dev).reshape(F, K)
        gate[:] = np.maximum(g, gate * np.exp(-1.0 / GATE_DECAY))
        slow = (spd < SLOW_U).reshape(F, K)
        slowc[:] = np.where(slow, slowc + 1.0, np.maximum(slowc - SLOW_RECOVER, 0.0))
        if Tn < first_out:
            if T % 50 == 0:
                log(f"T={T} alive {alive.mean():.3f} adv {tadv:.1f}s wall {time.time()-tw:.1f}s")
            continue
        rec = {}
        # outrun check: the same particles one frame apart vs the largest speed met along the step x 12 steps
        mv = old_alive[:, :-R] & alive[:, R:]
        disp = np.linalg.norm(pos[:, R:] - old[:, :-R], axis=2)[mv]
        if disp.size:
            ta0 = STEPS_PER_FRAME * T
            uA0, uB0, tA0 = src.interval(ta0, ta0 + dt)
            uo = np.empty((int(mv.sum()), 3))
            sample(np.ascontiguousarray(old[:, :-R][mv]), uA0, uB0, src.lo, (ta0 - tA0) / src.dts, uo, outside[:1].copy())
            un = u.reshape(F, K, 3)[:, R:][mv]
            mid = np.ascontiguousarray(0.5 * (old[:, :-R][mv] + pos[:, R:][mv]))
            um = np.empty_like(mid)
            uAm, uBm, tAm = src.interval(ta0 + 2 * dt - dt, ta0 + 2 * dt)
            sample(mid, uAm, uBm, src.lo, (ta0 + 2 * dt - tAm) / src.dts, um, outside[:1].copy())
            bound = np.maximum(np.maximum(np.linalg.norm(uo, axis=1), np.linalg.norm(un, axis=1)),
                               np.linalg.norm(um, axis=1)) * STEPS_PER_FRAME
            ok = bound > 1e-9
            ratio = disp[ok] / bound[ok]
            rec.update(outrun_ratio_max=float(ratio.max()), outrun_ratio_p99=float(np.percentile(ratio, 99)),
                       disp_max_m=float(disp.max() * CELL), disp_max_free_stream=float(disp.max() / (U0 * STEPS_PER_FRAME)))
        line_density(pos, alive, s0, lam)
        ll = np.where(alive, np.log(np.maximum(lam, 1e-6)), 0.0)
        ww = alive.astype(np.float64)
        num = uniform_filter1d(ll, LAM_SMOOTH, axis=1, mode="constant")
        den = uniform_filter1d(ww, LAM_SMOOTH, axis=1, mode="constant")
        lam_s = np.where(alive, np.minimum(lam, np.exp(num / np.maximum(den, 1e-9))), 0.0)   # fix2: min(local, smoothed)
        pm = q_to_m(pf).reshape(F, K, 3)
        d = np.empty(F * K)
        sdf_at(pf, sdf, slo, sh, SCALE, OFF, d)
        age = np.arange(K)[None, :] / R
        dye = (mod * gate * smoothstep(SDF_FADE[0], SDF_FADE[1], d.reshape(F, K))
               * smoothstep(X_FADE[1], X_FADE[0], pm[..., 0]) * smoothstep(ROAD_FADE[0], ROAD_FADE[1], pm[..., 1])
               * smoothstep(Y_FADE[1], Y_FADE[0], pm[..., 1]) * smoothstep(Z_FADE[1], Z_FADE[0], np.abs(pm[..., 2]))
               * (slow_floor + (1.0 - slow_floor) * smoothstep(SLOW_FADE[1], SLOW_FADE[0], slowc))
               * smoothstep(0.0, AGE_FADE_IN, age) * smoothstep(A, A - AGE_FADE_OUT, age))
        dye[~alive] = 0.0
        # exact-SDF check on every output frame: no dye mass inside the car (zeroed and counted if any)
        vis = dye > 0.0
        P = pm[vis]
        ex = mtc.car_sdf(P[:, 0], P[:, 1], P[:, 2]) if len(P) else np.array([9.0])
        inside = ex < 0
        if inside.any():
            dd = dye[vis]
            dd[inside] = 0.0
            dye[vis] = dd
        segv = (dye[:, :-1] > 0.003) & (dye[:, 1:] > 0.003)
        M = 0.5 * (pm[:, :-1][segv] + pm[:, 1:][segv])
        exm = mtc.car_sdf(M[:, 0], M[:, 1], M[:, 2]) if len(M) else np.array([9.0])
        cut, n_cut_tested = cut_flags(pm, dye, mtc)
        rec.update(cut_tested=int(n_cut_tested), cut=int(cut.sum()),
                   cut_dyed=int((cut[:, :-1] > 0)[(dye[:, :-1] > 0) & (dye[:, 1:] > 0)].sum()),
                   cut_half_dyed=int((cut[:, :-1] > 0)[(dye[:, :-1] > 0) ^ (dye[:, 1:] > 0)].sum()))
        rec.update(alive=int(alive.sum()), visible=int((dye > 0.003).sum()), exact_min_mm=float(ex.min() * 1000),
                   inside_zeroed=int(inside.sum()), seg_mid_min_mm=float(exm.min() * 1000), seg_mid_inside=int((exm < 0).sum()),
                   slow_faded=int(((slowc > SLOW_FADE[0]) & alive).sum()), lam_p99=float(np.percentile(lam_s[alive], 99)),
                   outside_crop_lookups=int(outside.sum()))
        if Tn in dump:
            np.savez_compressed(os.path.join(args.out, f"_dump_{Tn:04d}.npz"), pm=pm, alive=alive, dye=dye, lam=lam_s, cut=cut,
                                slowc=slowc, spd=spd.reshape(F, K), dev=dev.reshape(F, K), gate=gate, mod=mod)
        if Tn < 0:
            held[Tn] = (pm.copy(), dye.copy(), lam_s.copy(), cut.copy())
        else:
            w = xfade_weight(Tn, KX)
            rec["xfade_w"] = w
            if only is None or Tn in only:
                with open(os.path.join(args.out, f"f{Tn:04d}.bin"), "wb") as fh:
                    if w > 0.0:
                        pB, dB, lB, cB = held[Tn - VIDEO_FRAMES]
                        cA_w, _ = cut_flags(pm, dye * (1 - w), mtc)     # on the dye as written (float16 zeros)
                        cB_w, _ = cut_flags(pB, dB * w, mtc)
                        rec["cut_xfade"] = int(cA_w.sum() + cB_w.sum())
                        fh.write(quantise(np.concatenate([pm, pB])).tobytes())
                        fh.write(np.stack([np.concatenate([dye * (1 - w), dB * w]), np.concatenate([lam_s, lB]),
                                           np.concatenate([cA_w, cB_w])], axis=-1).astype("<f2").tobytes())
                    else:
                        fh.write(quantise(pm).tobytes())
                        fh.write(np.stack([dye, lam_s, cut], axis=-1).astype("<f2").tobytes())
        flog[str(Tn)] = rec
        if Tn % 30 == 0 or Tn == first_out:
            log(f"frame {Tn}: alive {alive.mean():.3f} vis {rec['visible']} outrun max {rec.get('outrun_ratio_max', 0):.3f} "
                f"inside {rec['inside_zeroed']} seg_in {rec['seg_mid_inside']} exact min {rec['exact_min_mm']:.1f} mm "
                f"outside {rec['outside_crop_lookups']} slow {rec['slow_faded']} cut {rec['cut']}/{rec['cut_tested']} adv {tadv:.1f}s wall {time.time()-tw:.1f}s")
    vals = [r for k, r in flog.items() if int(k) >= 0]
    summ = dict(frames=len(vals), wall_s=time.time() - tw, advect_s=tadv, snapshots_loaded=src.loaded,
                outrun_ratio_max=max(r.get("outrun_ratio_max", 0) for r in vals),
                outrun_ratio_p99_max=max(r.get("outrun_ratio_p99", 0) for r in vals),
                disp_max_m=max(r.get("disp_max_m", 0) for r in vals),
                inside_zeroed_total=sum(r["inside_zeroed"] for r in vals),
                seg_mid_inside_total=sum(r["seg_mid_inside"] for r in vals),
                cut_total=sum(r["cut"] for r in vals), cut_dyed_total=sum(r["cut_dyed"] for r in vals),
                cut_half_dyed_total=sum(r["cut_half_dyed"] for r in vals),
                exact_min_mm=min(r["exact_min_mm"] for r in vals),
                outside_crop_lookups=int(outside.sum()), bytes_per_frame=F * K * 12)
    json.dump(dict(summary=summ, frames=flog), open(os.path.join(args.out, "gen_log.json"), "w"), indent=0)
    log(json.dumps(summ))


if __name__ == "__main__":
    main()
