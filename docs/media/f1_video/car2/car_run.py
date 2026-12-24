"""
F1-style car on the rolling road: Bouzidi walls from the generator's analytic
SDF, rotating wheels, per-part forces, regularized + Smagorinsky LES.

Everything here is fixed before any result is seen (pre-registered):
  * geometry  = samples/stl/make_tunnel_car.py car_sdf, placed exactly where
                MeshMask puts samples/stl/tunnel_car.stl (on the ground,
                centred on the vertex mean), sampled at the solver's nodes
  * walls     = Bouzidi interpolated bounce-back, q from that SDF
  * wheels    = rolling without slip: u_w = omega z x (x - axle),
                omega = u0 / R_c, R_c = axle height 0.36 m (contact patch moves
                with the road at +u0)
  * road      = moving floor at u0, slip ceiling, z periodic
  * collision = regularized, Smagorinsky Cs = 0.16
  * Re        = u0 L / nu with L = car length 5.5 m
  * forces    = momentum exchange; Cd = Fx/(q A), Cl = Fy/(q A), A = the
                mask's frontal area (cells), q = 0.5 rho0 u0^2

Usage:
  python3 car_run.py --size 40 --re 5500 --steps 12000 --out DIR [--probe]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, _AERO := next((p for p in (os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * k)) for k in range(1, 8)) if os.path.isfile(os.path.join(p, "aero", "lbm", "solver3d.py"))), "/home/user/Aero"))   # the Aero repo above this file, else the original clone
from aero.geometry3d.mesh_mask import MeshMask          # noqa: E402
from aero.geometry3d.stl_io import load_stl_triangles  # noqa: E402
from aero.lbm.les import macroscopic_3d                # noqa: E402
from aero.lbm.solver3d import Solver3D                 # noqa: E402

STL = os.path.join(_AERO, "samples", "stl", "tunnel_car.stl")
GEN = os.path.join(_AERO, "samples", "stl", "make_tunnel_car.py")
PARTS = ["front_wing", "rear_wing", "suspension", "wheels", "floor+diffuser", "body"]
FLOOR_LOFT = ([1.55, 2.10, 3.95, 4.05, 4.12, 4.20, 4.95],
              [0.15, 0.15, 0.15, 0.15, 0.166, 0.185, 0.36],
              [0.27, 0.27, 0.27, 0.27, 0.285, 0.302, 0.46],
              [0.35, 0.75, 0.75, 0.585, 0.47, 0.45, 0.45], 0.05)
CAR_LENGTH_M = 5.5
R_CONTACT_M = 0.36


def load_generator():
    spec = importlib.util.spec_from_file_location("mtc", GEN)
    mtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mtc)
    return mtc


def grid_dims(size: int):
    k = size / 40.0
    return int(round(384 * k)), int(round(80 * k)), int(round(128 * k))   # nx, ny, nz


def placement(size: int):
    """Scale (grid units per mm) and offset of the STL as MeshMask places it."""
    nx, ny, nz = grid_dims(size)
    tris = load_stl_triangles(STL)
    g = MeshMask(triangles=tris, fit_frac=size / min(ny, nz), mesh_orient="none", on_ground=True)
    tg, _ = g._transform_to_grid(nz, ny, nx)
    s = float(np.ptp(tg[:, :, 2]) / np.ptp(tris[:, :, 2]))
    off = (tg.reshape(-1, 3) - tris.reshape(-1, 3) * s).mean(0)
    stl_mask = g.mark_solid(nz, ny, nx)
    return s, off, stl_mask, tg


def build_geometry(size: int):
    """phi (lattice units, + in fluid), solid, part label per solid cell, placement."""
    mtc = load_generator()
    nx, ny, nz = grid_dims(size)
    s, off, stl_mask, tg = placement(size)
    lo = np.floor(tg.reshape(-1, 3).min(0)).astype(int) - 4
    hi = np.ceil(tg.reshape(-1, 3).max(0)).astype(int) + 4
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [nx, ny, nz])
    I = np.arange(lo[0], hi[0])
    J = np.arange(lo[1], hi[1])
    K = np.arange(lo[2], hi[2])
    KK, JJ, II = np.meshgrid(K, J, I, indexing="ij")
    # a node (i, j, k) is the cell whose centre MeshMask tests: grid point (i+.5, j+.5, k+.5)
    X = ((II + 0.5) - off[0]) / s / 1000.0
    Y = ((JJ + 0.5) - off[1]) / s / 1000.0
    Z = ((KK + 0.5) - off[2]) / s / 1000.0
    sdf = mtc.car_sdf(X, Y, Z)
    phi = np.full((nz, ny, nx), 50.0)
    phi[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]] = sdf * s * 1000.0
    solid = phi <= 0.0

    P = {"front_wing": mtc.front_wing(X, Y, Z), "rear_wing": mtc.rear_wing(X, Y, Z),
         "suspension": mtc.suspension(X, Y, Z), "wheels": mtc.wheels(X, Y, Z),
         "floor+diffuser": mtc.loft(X, Y, Z, *FLOOR_LOFT), "body": mtc.body(X, Y, Z)}
    D = np.stack([P[n] for n in PARTS])
    inside = D < 0
    lab = np.argmax(inside, axis=0)
    none = ~inside.any(0)
    lab[none] = np.argmin(D[:, none], axis=0)
    labels = np.full((nz, ny, nx), -1, dtype=np.int64)
    labels[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]] = lab
    labels[~solid] = -1
    return dict(phi=phi, solid=solid, labels=labels, scale=s, off=off, stl_mask=stl_mask,
                dims=(nx, ny, nz))


def make_solver(geo, size: int, re_L: float, u0: float, les_cs: float = 0.16,
                les_model: str = "smagorinsky"):
    nx, ny, nz = geo["dims"]
    L = CAR_LENGTH_M * 1000.0 * geo["scale"]
    nu = u0 * L / re_L
    omega = 1.0 / (3.0 * nu + 0.5)
    s = Solver3D(nz, ny, nx, geo["solid"], omega=omega, u0=u0, D=float(size),
                 wall_bc="road", collision="regularized", les=True, les_cs=les_cs, les_model=les_model,
                 lattice="d3q19", ref_area=None, outlet_bc="convective",
                 bouzidi=True, phi=geo["phi"], backend="numba")
    links = np.asarray(s.surface_links)
    E = s.lattice.E
    sz = (links[:, 1] + E[links[:, 0], 2]) % nz
    sy = np.clip(links[:, 2] + E[links[:, 0], 1], 0, ny - 1)
    sx = np.clip(links[:, 3] + E[links[:, 0], 0], 0, nx - 1)
    link_lab = geo["labels"][sz, sy, sx]
    if (link_lab < 0).any():
        raise RuntimeError(f"{int((link_lab < 0).sum())} links into unlabelled cells")
    s.set_link_labels(link_lab, PARTS)

    # rolling wheels: u_w = omega z x r, r from the nearer axle, in node units
    mtc = load_generator()
    sc, off = geo["scale"], geo["off"]
    ax_nodes = np.array([mtc.FRONT_AXLE, mtc.REAR_AXLE]) * 1000.0 * sc + off[0] - 0.5
    ay_node = mtc.WHEEL_Y * 1000.0 * sc + off[1] - 0.5
    R_c = R_CONTACT_M * 1000.0 * sc
    w = u0 / R_c
    pts = s.link_wall_points()
    wheel = link_lab == PARTS.index("wheels")
    ax = np.where(np.abs(pts[:, 0] - ax_nodes[0]) < np.abs(pts[:, 0] - ax_nodes[1]),
                  ax_nodes[0], ax_nodes[1])
    u_wall = np.zeros((len(pts), 3))
    u_wall[wheel, 0] = -w * (pts[wheel, 1] - ay_node)
    u_wall[wheel, 1] = w * (pts[wheel, 0] - ax[wheel])
    s.set_wall_velocity(u_wall)
    info = dict(nu=nu, omega=omega, tau=1.0 / omega, L_cells=L, R_contact_cells=R_c,
                wheel_omega=w, n_links=int(len(links)),
                links_per_part={n: int((link_lab == k).sum()) for k, n in enumerate(PARTS)},
                wheel_contact_speed_max=float(np.abs(u_wall[wheel, 0]).max()) if wheel.any() else 0.0,
                frontal_area_cells=float(s.ref_area))
    return s, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=40)
    ap.add_argument("--re", type=float, required=True, help="Re on car length")
    ap.add_argument("--u0", type=float, default=0.1)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--avg-from", type=int, default=None, help="start of the averaging window (default: half)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--probe", action="store_true", help="stability probe: no fields saved")
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--snap-every", type=int, default=0, help="save instantaneous u every N steps in the window")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--les-model", default="smagorinsky_neq")
    ap.add_argument("--noise-max", type=float, default=0.03,
                    help="upstream transverse-velocity rms / u0 above which (after step 1500) the run is invalid")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "run.log"), "a", buffering=1)

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")

    t0 = time.time()
    geo = build_geometry(a.size)
    nx, ny, nz = geo["dims"]
    diff = geo["solid"] ^ geo["stl_mask"]
    say(f"grid {nx}x{ny}x{nz} = {nx*ny*nz/1e6:.2f}M cells; solid {int(geo['solid'].sum())} "
        f"(STL voxels {int(geo['stl_mask'].sum())}, differ {int(diff.sum())}); geometry {time.time()-t0:.1f}s")
    np.savez_compressed(os.path.join(a.out, "geometry.npz"), solid=geo["solid"], stl_mask=geo["stl_mask"],
                        labels=geo["labels"].astype(np.int8), scale=geo["scale"], off=geo["off"])
    s, info = make_solver(geo, a.size, a.re, a.u0, les_model=a.les_model)
    info["les_model"] = a.les_model
    car_x0 = int(np.nonzero(geo["solid"].any(axis=(0, 1)))[0][0])
    noise_box = (slice(4, nz - 4), slice(3, ny - 3), slice(3, car_x0 - 10))
    noise_hist = []
    say("setup " + json.dumps(info))

    step0 = 0
    hist = {"cd": [], "cl": [], "cz": []}
    if a.resume:
        ck = np.load(a.resume)
        s.f = np.ascontiguousarray(ck["f"])
        step0 = int(ck["step"])
        s.step_count = step0
        if hasattr(s, "_f_outlet_prev") and "f_outlet_prev" in ck:
            s._f_outlet_prev[...] = ck["f_outlet_prev"]
        h = np.load(os.path.join(a.out, "history.npz"))
        hist = {"cd": list(h["cd"][:step0]), "cl": list(h["cl"][:step0]), "cz": list(h["cz"][:step0])}
        s.part_force_history = [p for p in h["parts"][:step0]]
        say(f"resumed at step {step0}")

    avg_from = a.avg_from if a.avg_from is not None else a.steps // 2
    acc = None
    n_acc = 0
    snaps = []
    qA = 0.5 * s.rho0 * s.u0 ** 2 * s.ref_area
    t_run = time.time()
    status = "ok"
    for n in range(step0 + 1, a.steps + 1):
        cd, cl, cz = s._step()
        hist["cd"].append(cd)
        hist["cl"].append(cl)
        hist["cz"].append(cz)
        if not np.isfinite(cd) or abs(cl) > 50:
            status = f"diverged at step {n} (Cd={cd}, Cl={cl})"
            say(status)
            break
        if n % 250 == 0:
            rho, ux, uy, uz = macroscopic_3d(s.f)
            umax = float(np.sqrt(ux * ux + uy * uy + uz * uz).max())
            parts = np.mean(s.part_force_history[-250:], axis=0) / qA
            noise = float(np.sqrt(uy[noise_box].var() + uz[noise_box].var()) / a.u0)
            noise_hist.append((n, noise))
            el = time.time() - t_run
            say(f"step {n:6d}  Cd {np.mean(hist['cd'][-250:]):+.4f}  Cl {np.mean(hist['cl'][-250:]):+.4f}  "
                f"|u|max/u0 {umax/a.u0:.2f}  noise {noise:.3f}  rho [{rho[~s.solid].min():.4f},{rho[~s.solid].max():.4f}]  "
                f"Cl parts " + " ".join(f"{p}:{parts[k,1]:+.3f}" for k, p in enumerate(PARTS))
                + f"  {el/(n-step0):.3f} s/step")
            if not np.isfinite(umax) or umax > 4.0 * a.u0:
                status = f"diverged at step {n} (|u|max/u0 {umax/a.u0:.2f})"
                say(status)
                break
            if n >= 1500 and noise > a.noise_max:
                status = f"invalid at step {n}: upstream noise {noise:.3f} u0 > {a.noise_max}"
                say(status)
                break
        if not a.probe and n > avg_from and n % 10 == 0:
            rho, ux, uy, uz = macroscopic_3d(s.f)
            if acc is None:
                acc = [np.zeros_like(rho) for _ in range(4)]
            for k, v in enumerate((rho, ux, uy, uz)):
                acc[k] += v
            n_acc += 1
            if a.snap_every and n % a.snap_every == 0:
                snaps.append((n, np.stack([ux, uy, uz]).astype(np.float16)))
        if n % 1000 == 0 or n == a.steps:
            np.savez(os.path.join(a.out, "history.npz"), cd=np.array(hist["cd"]), cl=np.array(hist["cl"]),
                     cz=np.array(hist["cz"]), parts=np.array(s.part_force_history), qA=qA, parts_names=PARTS)
        if not a.probe and a.ckpt_every and n % a.ckpt_every == 0:
            tmp = os.path.join(a.out, "ckpt_tmp.npz")
            np.savez(tmp, f=s.f, step=n, f_outlet_prev=getattr(s, "_f_outlet_prev", np.zeros(1)))
            os.replace(tmp, os.path.join(a.out, "ckpt.npz"))
    wall = time.time() - t_run
    np.savez(os.path.join(a.out, "history.npz"), cd=np.array(hist["cd"]), cl=np.array(hist["cl"]),
             cz=np.array(hist["cz"]), parts=np.array(s.part_force_history), qA=qA, parts_names=PARTS)
    if acc is not None and n_acc:
        np.savez(os.path.join(a.out, "mean_fields.npz"), rho=(acc[0] / n_acc).astype(np.float32),
                 ux=(acc[1] / n_acc).astype(np.float32), uy=(acc[2] / n_acc).astype(np.float32),
                 uz=(acc[3] / n_acc).astype(np.float32), n_samples=n_acc, window=(avg_from, a.steps))
    if snaps:
        np.savez(os.path.join(a.out, "snapshots.npz"), steps=np.array([t for t, _ in snaps]),
                 u=np.stack([u for _, u in snaps]))
    summary = dict(status=status, size=a.size, dims=[nx, ny, nz], cells=nx * ny * nz, re_L=a.re,
                   re_D=a.re * a.size / info["L_cells"], u0=a.u0, steps_done=len(hist["cd"]),
                   wall_s=wall, s_per_step=wall / max(1, len(hist["cd"]) - step0), info=info,
                   avg_from=avg_from, host=dict(cores=os.cpu_count()),
                   upstream_noise=noise_hist)
    w0 = min(avg_from, len(hist["cd"]) // 2)
    if len(hist["cd"]) > w0 + 10:
        P = np.array(s.part_force_history[w0:]) / qA
        summary.update(cd_mean=float(np.mean(hist["cd"][w0:])), cl_mean=float(np.mean(hist["cl"][w0:])),
                       parts_cd={p: float(P[:, k, 0].mean()) for k, p in enumerate(PARTS)},
                       parts_cl={p: float(P[:, k, 1].mean()) for k, p in enumerate(PARTS)})
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    say("summary " + json.dumps(summary))


if __name__ == "__main__":
    main()
