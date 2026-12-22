"""
Build ``tunnel_car.stl``: an F1-style open-wheel race car made for this tunnel.

Why not a downloaded model: a real car's wing elements, endplates, halo and
suspension arms are a few to a few tens of millimetres thick, and the web UI
puts the car's 2 m width over the tyres across ~40 cells, 50 mm a cell, so
they fall between the cell centres and vanish, and the gaps between them
close up.  This one keeps the layout and proportions of a 2022-on car --
5.5 m long, 2.0 m wide over the tyres, 0.95 m to the top of the airbox and
rear wing, 3.6 m wheelbase, 720 mm wheels -- but every part is at least
100 mm (two cells) thick and every gap meant to carry flow at least 100 mm:

- front wing: one cambered element, 500 mm chord and 22% thick, between two
  110 mm endplates 1.82 m apart, its lowest surface 125 mm off the ground.
  A flap would need its own 100 mm and a 100 mm slot above that, too tall a
  stack for a front wing;
- nose, monocoque, cockpit with a helmet, a 110 mm halo, sidepods with an
  undercut, an airbox above the driver's head (a solid bump: no ducts) and
  an engine cover sweeping down to the gearbox;
- a flat floor 120 mm thick, its underside 150 mm off the ground (three
  cells; real cars run a few tens of millimetres), and a diffuser kicking up
  at 13 degrees between the rear wheels;
- rear wing: main plane and flap, each over 100 mm thick with a 116 mm slot
  and 530 mm of chord between them, two 110 mm endplates, a central pylon;
- tyres as rounded cylinders cut flat at the ground, a 90 mm contact patch
  each, so the car meets a rolling road along a line of cells rather than at
  a point; two 110 mm suspension arms each, and otherwise at least 120 mm
  from the body.

The wings make downforce: they are inverted aerofoils, cambered with the
curved suction side facing down, and pitched with the leading edge below the
trailing edge -- front wing 7 degrees, rear main plane 10, rear flap 28.

It is built as one signed-distance field -- the parts smoothly blended, so
the surface is a single closed shell with no overlapping bodies, which a
parity voxelizer would read as holes where parts overlap -- and meshed with
marching cubes.  Axes are the tunnel's: x downstream (the front of the car
at x = 0), y up (the ground at y = 0, which only the contact patches touch),
z across (symmetric about z = 0); use Orientation "as in the file".  Units
are millimetres; the web UI scales it anyway.

Needs scikit-image to regenerate (not a dependency of the package):

    pip install scikit-image
    python3 samples/stl/make_tunnel_car.py
"""

from pathlib import Path

import numpy as np
from skimage.measure import marching_cubes

H = 0.0225                      # sampling step, m: 22.5 mm, under half a cell at 40 cells across
SCALE_MM = 1000.0

FRONT_AXLE, REAR_AXLE = 1.05, 4.65          # 3.6 m wheelbase
WHEEL_R, WHEEL_Y = 0.3628, 0.36             # 726 mm tyre whose bottom is cut flat at y = 0: 90 mm patch
FRONT_TYRE = (0.84, 0.16)                   # (centre z, half width): 320 mm wide, outer face at 1.0 m
REAR_TYRE = (0.80, 0.20)                    # 400 mm wide, outer face at 1.0 m
ARM_R = 0.055                               # suspension arms and halo: 110 mm thick


def smin(a, b, k):
    """Polynomial smooth minimum: a union with a fillet of about k."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def round_cone(px, py, pz, a, b, r1, r2):
    """Exact distance to the hull of two spheres (a, r1) and (b, r2) (after Quilez)."""
    ba = np.subtract(b, a)
    l2 = float(ba @ ba)
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    qx, qy, qz = px - a[0], py - a[1], pz - a[2]
    y = qx * ba[0] + qy * ba[1] + qz * ba[2]
    z = y - l2
    wx, wy, wz = qx * l2 - ba[0] * y, qy * l2 - ba[1] * y, qz * l2 - ba[2] * y
    x2 = wx * wx + wy * wy + wz * wz
    y2, z2 = y * y * l2, z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d_end = np.sqrt(x2 + z2) * il2 - r2
    d_start = np.sqrt(x2 + y2) * il2 - r1
    d_side = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1
    return np.where(np.sign(z) * a2 * z2 > k, d_end, np.where(np.sign(y) * a2 * y2 < k, d_start, d_side))


def rounded_box(px, py, pz, lo, hi, r):
    """Exact distance to the box from ``lo`` to ``hi`` with its edges rounded by ``r``."""
    c = [(l + h) / 2.0 for l, h in zip(lo, hi)]
    q = [np.abs(p - ci) - ((h - l) / 2.0 - r) for p, ci, l, h in zip((px, py, pz), c, lo, hi)]
    outside = np.sqrt(sum(np.maximum(qi, 0.0) ** 2 for qi in q))
    return outside + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0.0) - r


def loft(x, y, z, xs, bottom, top, half_width, r):
    """
    A body whose cross-section at each x is a rounded rectangle, y from
    ``bottom`` to ``top`` and |z| up to ``half_width``, each a piecewise-
    linear profile over the stations ``xs``; it ends flat at the first and
    last station.  Not an exact distance where the profiles change quickly,
    but signed and continuous, which is all marching cubes needs of it.
    """
    b, t, w = (np.interp(x, xs, p) for p in (bottom, top, half_width))
    rr = np.minimum(np.minimum(r, 0.5 * (t - b)), w)
    dy = np.abs(y - 0.5 * (t + b)) - (0.5 * (t - b) - rr)
    dz = np.abs(z) - (w - rr)
    d2 = np.hypot(np.maximum(dy, 0.0), np.maximum(dz, 0.0)) + np.minimum(np.maximum(dy, dz), 0.0) - rr
    dx = np.maximum(xs[0] - x, x - xs[-1])
    return np.hypot(np.maximum(d2, 0.0), np.maximum(dx, 0.0)) + np.minimum(np.maximum(d2, dx), 0.0)


def inverted_aerofoil(x, y, *, le, chord, pitch_deg, tc, camber, camber_at, te=0.012):
    """
    A wing section in the x-y plane, signed (negative inside): NACA 4-digit
    thickness ``tc`` and camber line, flipped so the camber -- and the more
    curved, suction side -- faces down, then pitched by ``pitch_deg`` about
    the leading edge ``le``, positive raising the trailing edge.  ``te`` is
    the half thickness added by the trailing edge, so it ends blunt rather
    than at nothing.
    """
    a = np.deg2rad(pitch_deg)
    dx, dy = x - le[0], y - le[1]
    u = (dx * np.cos(a) + dy * np.sin(a)) / chord
    v = -dx * np.sin(a) + dy * np.cos(a)
    uc = np.clip(u, 0.0, 1.0)
    p = camber_at
    yc = np.where(uc < p, camber / p ** 2 * (2 * p * uc - uc ** 2),
                  camber / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * uc - uc ** 2))
    half = 5.0 * tc * chord * (0.2969 * np.sqrt(uc) - 0.1260 * uc - 0.3516 * uc ** 2
                               + 0.2843 * uc ** 3 - 0.1036 * uc ** 4) + te * uc
    d_thick = np.abs(v + yc * chord) - half
    d_chord = np.maximum(-u, u - 1.0) * chord
    return np.maximum(d_thick, d_chord)


# The wing sections, (x, y) in metres; the endplates are placed around them.
FRONT_WING = dict(le=(0.02, 0.188), chord=0.50, pitch_deg=7.0, tc=0.22, camber=0.05, camber_at=0.4)
REAR_MAIN = dict(le=(4.92, 0.600), chord=0.34, pitch_deg=10.0, tc=0.32, camber=0.05, camber_at=0.4)
REAR_FLAP = dict(le=(5.21, 0.815), chord=0.27, pitch_deg=28.0, tc=0.40, camber=0.04, camber_at=0.4)


def tyre(x, y, z, axle_x, centre_z, half_width, edge=0.06):
    """A rounded cylinder along z, cut flat at the ground: its contact patch."""
    dr = np.hypot(x - axle_x, y - WHEEL_Y) - (WHEEL_R - edge)
    dz = np.abs(np.abs(z) - centre_z) - (half_width - edge)
    d = np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0)) + np.minimum(np.maximum(dr, dz), 0.0) - edge
    return np.maximum(d, -y)


def arm(x, y, z, a, b):
    """A suspension arm (or halo tube) from ``a`` to ``b``, mirrored to both sides."""
    return round_cone(x, y, np.abs(z), a, b, ARM_R, ARM_R)


def wheels(x, y, z):
    return np.minimum(tyre(x, y, z, FRONT_AXLE, *FRONT_TYRE), tyre(x, y, z, REAR_AXLE, *REAR_TYRE))


def suspension(x, y, z):
    return np.minimum.reduce([
        arm(x, y, z, (FRONT_AXLE - 0.05, 0.56, 0.14), (FRONT_AXLE, 0.50, 0.72)),     # front upper
        arm(x, y, z, (FRONT_AXLE - 0.05, 0.34, 0.14), (FRONT_AXLE, 0.24, 0.72)),     # front lower
        arm(x, y, z, (REAR_AXLE - 0.10, 0.50, 0.12), (REAR_AXLE, 0.52, 0.62)),       # rear upper
        arm(x, y, z, (REAR_AXLE - 0.10, 0.30, 0.25), (REAR_AXLE, 0.24, 0.62)),       # rear lower
    ])


def front_wing(x, y, z):
    element = np.maximum(inverted_aerofoil(x, y, **FRONT_WING), np.abs(z) - 0.86)
    endplate = rounded_box(x, y, np.abs(z), (0.0, 0.11, 0.80), (0.56, 0.40, 0.91), 0.04)
    return smin(element, endplate, 0.02)


def rear_wing(x, y, z):
    span = np.abs(z) - 0.42
    main = np.maximum(inverted_aerofoil(x, y, **REAR_MAIN), span)
    flap = np.maximum(inverted_aerofoil(x, y, **REAR_FLAP), span)
    endplate = rounded_box(x, y, np.abs(z), (4.88, 0.52, 0.36), (5.50, 0.95, 0.47), 0.04)
    pylon = rounded_box(x, y, z, (4.98, 0.36, -0.06), (5.18, 0.64, 0.06), 0.03)
    return smin(smin(np.minimum(main, flap), endplate, 0.02), pylon, 0.03)


def body(x, y, z):
    nose = loft(x, y, z, [0.10, 0.40, 0.80, 1.20], [0.17, 0.20, 0.27, 0.30], [0.29, 0.37, 0.48, 0.57],
                [0.07, 0.10, 0.14, 0.18], 0.07)
    chassis = loft(x, y, z, [1.15, 1.55, 2.00, 2.30, 3.00, 3.20], [0.30, 0.25, 0.22, 0.22, 0.22, 0.22],
                   [0.56, 0.63, 0.70, 0.72, 0.72, 0.70], [0.18, 0.22, 0.28, 0.32, 0.32, 0.30], 0.08)
    cockpit = rounded_box(x, y, z, (2.20, 0.50, -0.21), (3.00, 0.90, 0.21), 0.10)
    helmet = smin(round_cone(x, y, z, (2.82, 0.48, 0.0), (2.72, 0.70, 0.0), 0.16, 0.14),
                  round_cone(x, y, z, (2.72, 0.70, 0.0), (2.70, 0.74, 0.0), 0.14, 0.13), 0.02)
    halo = np.minimum.reduce([
        arm(x, y, z, (2.17, 0.66, 0.0), (2.32, 0.885, 0.0)),             # centre pillar
        arm(x, y, z, (2.32, 0.885, 0.0), (2.50, 0.895, 0.22)),
        arm(x, y, z, (2.50, 0.895, 0.22), (2.86, 0.885, 0.27)),
        arm(x, y, z, (2.86, 0.885, 0.27), (3.00, 0.68, 0.26)),           # rear mounts
    ])
    sidepod = smin(loft(x, y, z, [2.30, 2.45, 3.00, 3.50, 3.90, 4.20], [0.46, 0.41, 0.40, 0.40, 0.38, 0.36],
                        [0.58, 0.66, 0.67, 0.61, 0.53, 0.46], [0.50, 0.72, 0.72, 0.62, 0.45, 0.32], 0.10),
                   loft(x, y, z, [2.30, 3.00, 4.20], [0.24, 0.24, 0.24], [0.46, 0.46, 0.42],
                        [0.40, 0.40, 0.28], 0.06), 0.06)
    cover = loft(x, y, z, [2.90, 3.20, 3.60, 4.10, 4.60, 5.00, 5.22], [0.24, 0.24, 0.26, 0.28, 0.30, 0.32, 0.33],
                 [0.70, 0.74, 0.72, 0.62, 0.52, 0.45, 0.43], [0.30, 0.32, 0.34, 0.26, 0.18, 0.13, 0.08], 0.08)
    airbox = loft(x, y, z, [2.95, 3.05, 3.30, 3.80, 4.40], [0.60, 0.60, 0.60, 0.60, 0.55],
                  [0.84, 0.95, 0.94, 0.80, 0.62], [0.12, 0.15, 0.14, 0.10, 0.07], 0.07)
    # the floor and its diffuser, ramping up from x = 4.05 m, in one piece:
    # a fillet between the two would bulge below the flat underside
    floor = loft(x, y, z, [1.55, 2.10, 3.95, 4.05, 4.12, 4.20, 4.95],
                 [0.15, 0.15, 0.15, 0.15, 0.166, 0.185, 0.36], [0.27, 0.27, 0.27, 0.27, 0.285, 0.302, 0.46],
                 [0.35, 0.75, 0.75, 0.585, 0.47, 0.45, 0.45], 0.05)
    tub = smin(smin(smin(nose, chassis, 0.08), cover, 0.10), sidepod, 0.08)
    tub = smin(tub, floor, 0.04)
    tub = np.maximum(tub, -cockpit)
    tub = smin(tub, airbox, 0.06)
    return smin(smin(tub, helmet, 0.03), halo, 0.03)


def car_sdf(x, y, z):
    d = smin(body(x, y, z), front_wing(x, y, z), 0.03)
    d = smin(d, rear_wing(x, y, z), 0.03)
    d = smin(d, suspension(x, y, z), 0.03)
    return smin(d, wheels(x, y, z), 0.02)


def build():
    # samples off the round numbers the parts are laid out on: a sample
    # exactly on a surface is an exact zero, where marching cubes emits
    # degenerate and non-manifold triangles.  In z the samples sit half a
    # step either side of the centreline, so the two sides are mirror images.
    xs = np.arange(-0.06, 5.56, H) + 0.37 * H
    ys = np.arange(-0.04, 1.02, H) + 0.37 * H
    n_half = int(np.ceil(1.06 / H))
    zs = (np.arange(-n_half, n_half) + 0.5) * H
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    field = car_sdf(X, Y, Z).astype(np.float32)
    verts, faces, _, _ = marching_cubes(field, level=0.0, spacing=(H, H, H), gradient_direction="ascent")
    verts += np.array([xs[0], ys[0], zs[0]])
    # the contact patches: where the flat cut meets the tyre's curve the
    # sampled field leaves their vertices up to a millimetre off the ground;
    # nothing else comes within 100 mm of it
    verts[verts[:, 1] < 1e-3, 1] = 0.0
    tris = (verts[faces] * SCALE_MM).astype(np.float32)
    # a sliver whose corners coincide once stored in float32 has no area;
    # dropping it leaves every edge still shared by two triangles
    same = lambda a, b: np.all(tris[:, a] == tris[:, b], axis=1)
    tris = tris[~(same(0, 1) | same(1, 2) | same(0, 2))].astype(np.float64)
    # outward-facing: the signed volume of a closed surface is positive
    if np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() < 0:
        tris = tris[:, ::-1]
    return tris


def write_binary_stl(path: Path, tris: np.ndarray) -> None:
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    record = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    data = np.zeros(len(tris), dtype=record)
    data["normal"], data["v"] = n, tris
    header = b"tunnel_car: F1-style car for the Aero wind tunnel (x downstream, y up)"
    with path.open("wb") as fh:
        fh.write(header.ljust(80, b" "))
        fh.write(np.uint32(len(tris)).tobytes())
        fh.write(data.tobytes())


if __name__ == "__main__":
    out = Path(__file__).with_name("tunnel_car.stl")
    tris = build()
    write_binary_stl(out, tris)
    ext = np.ptp(tris.reshape(-1, 3), axis=0)
    print(f"{out.name}: {len(tris):,} triangles, {out.stat().st_size / 2**20:.1f} MB, "
          f"extent {ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm (x, y, z)")
