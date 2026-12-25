"""
Continuation of the Size 40, Re 2,750 car run that streams instantaneous velocity snapshots to disk
for the smoke visual.  It never touches the original run: it reads a COPY of its final checkpoint
and writes only into --out (refuses the frozen run folders).

Solver: built exactly as car_run.py builds it (build_geometry / make_solver imported from
car_run.py, les_model smagorinsky_neq as in the original run), then the distribution f,
f_outlet_prev and the step counter are restored from the checkpoint copy.

Output (in --out):
  snaps/u_%06d.npy   float16 (3, nz_c, ny_c, nx_c) = (ux, uy, uz) in lattice units (cells/step),
                     axis order (z, y, x) like the solver's arrays, cropped to --crop
                     (half-open lattice index box k0:k1, j0:j1, i0:i1); velocity set to exactly 0
                     in solid cells.  Snapshot n is the state after step step0 + n * every
                     (n = 0 is the loaded checkpoint itself).  One file per snapshot, written by a
                     background thread (nothing accumulates in RAM).
  history.npz        cd, cl, cz per continuation step (steps step0+1 ..), parts (n, 6, 3) / qA
  sums_crop.npz      running sum and sum of squares of the cropped velocity over the snapshots
                     (float64), for the mean / rms checks
  run.log            Cd/Cl every 250 steps, timings
  progress.json      last logged step, snapshots written, s/step, ETA
  ckpt_cont.npz      rolling checkpoint (f, step, f_outlet_prev) every --ckpt-every steps and at
                     the end, so the run can be resumed (--resume) or extended
  run_info.json      arguments, crop, solver info, timings (rewritten at the end)

Usage:
  NUMBA_NUM_THREADS=4 python3 smoke_run.py --src-ckpt COPY.npz --out DIR --n-snaps N [--crop k0,k1,j0,j1,i0,i1]
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, next((p for p in (os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * k)) for k in range(1, 8)) if os.path.isfile(os.path.join(p, "aero", "lbm", "solver3d.py"))), "/home/user/Aero"))   # the Aero repo above this file, else the original clone
from car_run import PARTS, build_geometry, make_solver  # noqa: E402
from aero.lbm.les import macroscopic_3d                  # noqa: E402

FROZEN = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "s40_re2750"),   # never written: the posted runs next to this script
          os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "s30_re2750"),
          os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "video_ref")]   # the frozen reference of the layout the video was made in (absent in the repo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-ckpt", required=True, help="a COPY of the original run's ckpt.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-snaps", type=int, required=True, help="snapshots after snapshot 0")
    ap.add_argument("--every", type=int, default=12, help="lattice steps per snapshot (= per video frame)")
    ap.add_argument("--crop", default=None, help="k0,k1,j0,j1,i0,i1 (half-open); default full domain")
    ap.add_argument("--size", type=int, default=40)
    ap.add_argument("--re", type=float, default=2750.0)
    ap.add_argument("--u0", type=float, default=0.1)
    ap.add_argument("--les-model", default="smagorinsky_neq")
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--ckpt-every", type=int, default=1200)
    ap.add_argument("--resume", action="store_true", help="continue from DIR/ckpt_cont.npz")
    a = ap.parse_args()

    out = os.path.realpath(a.out)
    for fz in FROZEN:
        fz = os.path.realpath(fz)
        if out == fz or out.startswith(fz + os.sep):
            raise SystemExit(f"refusing to write into frozen folder {fz}")
    if os.path.realpath(a.src_ckpt).startswith(os.path.realpath(FROZEN[0]) + os.sep):
        raise SystemExit("--src-ckpt must be a copy, not the original run's file")
    os.makedirs(os.path.join(out, "snaps"), exist_ok=True)
    log = open(os.path.join(out, "run.log"), "a", buffering=1)

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")

    t0 = time.time()
    geo = build_geometry(a.size)
    nx, ny, nz = geo["dims"]
    s, info = make_solver(geo, a.size, a.re, a.u0, les_model=a.les_model)
    info["les_model"] = a.les_model
    say(f"[{time.strftime('%H:%M:%S')}] setup {time.time() - t0:.1f}s grid {nx}x{ny}x{nz} " + json.dumps(info))

    if a.crop:
        k0, k1, j0, j1, i0, i1 = [int(v) for v in a.crop.split(",")]
    else:
        k0, k1, j0, j1, i0, i1 = 0, nz, 0, ny, 0, nx
    assert 0 <= k0 < k1 <= nz and 0 <= j0 < j1 <= ny and 0 <= i0 < i1 <= nx
    crop = (slice(k0, k1), slice(j0, j1), slice(i0, i1))
    solid_c = np.asarray(geo["solid"])[crop]
    shape_c = solid_c.shape

    # ---- state -------------------------------------------------------------------------------
    hist = {"cd": [], "cl": [], "cz": [], "parts": []}
    if a.resume:
        ck = np.load(os.path.join(out, "ckpt_cont.npz"))
        h = np.load(os.path.join(out, "history.npz"))
        sums = np.load(os.path.join(out, "sums_crop.npz"))
        ri = json.load(open(os.path.join(out, "run_info.json")))
        step0 = int(ri["step0"])
        n_done = int(ck["step"]) - step0
        hist = {k: list(h[k][:n_done]) for k in ("cd", "cl", "cz", "parts")}
        acc, acc2, n_acc = sums["sum"], sums["sum2"], int(sums["n"])
        snap_next = int(sums["next_snap"])
        if snap_next != n_done // a.every + 1:
            raise SystemExit(f"sums ({snap_next}) and checkpoint (step {ck['step']}) disagree")
    else:
        ck = np.load(a.src_ckpt)
        step0 = int(ck["step"])
        acc = np.zeros((3,) + shape_c)
        acc2 = np.zeros((3,) + shape_c)
        n_acc = 0
        snap_next = 0
    s.f = np.ascontiguousarray(ck["f"])
    s.step_count = int(ck["step"])
    if hasattr(s, "_f_outlet_prev") and "f_outlet_prev" in ck:
        s._f_outlet_prev[...] = ck["f_outlet_prev"]
    s.part_force_history = []
    del ck
    step_start = s.step_count
    n_total = a.n_snaps * a.every
    step_end = step0 + n_total
    say(f"[{time.strftime('%H:%M:%S')}] state at step {step_start} (continuation origin {step0}); "
        f"target step {step_end}: snapshots {snap_next}..{a.n_snaps}, every {a.every} steps; "
        f"crop k {k0}:{k1} j {j0}:{j1} i {i0}:{i1} -> {shape_c}, {3 * np.prod(shape_c) * 2 / 1e6:.2f} MB each")

    run_info = dict(src_ckpt=os.path.realpath(a.src_ckpt), step0=step0, every=a.every, n_snaps=a.n_snaps,
                    crop=dict(k=[k0, k1], j=[j0, j1], i=[i0, i1]), shape_crop_zyx=list(shape_c),
                    dims_xyz=[nx, ny, nz], size=a.size, re_L=a.re, u0=a.u0, info=info,
                    numba_threads=os.environ.get("NUMBA_NUM_THREADS"), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    if not a.resume:
        json.dump(run_info, open(os.path.join(out, "run_info.json"), "w"), indent=1)

    # ---- background writer ---------------------------------------------------------------------
    q: queue.Queue = queue.Queue(maxsize=6)
    werr = []
    wtime = [0.0]

    def writer():
        while True:
            item = q.get()
            if item is None:
                q.task_done()
                return
            n, arr = item
            try:
                tw = time.time()
                path = os.path.join(out, "snaps", f"u_{n:06d}.npy")
                np.save(path + ".tmp.npy", arr)
                os.replace(path + ".tmp.npy", path)
                wtime[0] += time.time() - tw
            except Exception as e:  # noqa: BLE001
                werr.append(repr(e))
            q.task_done()

    th = threading.Thread(target=writer, daemon=True)
    th.start()
    tsnap = [0.0]

    def snapshot(n):
        ts = time.time()
        _, ux, uy, uz = macroscopic_3d(s.f)
        u = np.stack([ux[crop], uy[crop], uz[crop]])
        u[:, solid_c] = 0.0
        acc[...] += u
        acc2[...] += u * u
        q.put((n, u.astype(np.float16)))
        tsnap[0] += time.time() - ts

    def save_sums(next_snap):
        np.savez(os.path.join(out, "sums_crop.npz.tmp.npz"), sum=acc, sum2=acc2, n=n_acc, next_snap=next_snap)
        os.replace(os.path.join(out, "sums_crop.npz.tmp.npz"), os.path.join(out, "sums_crop.npz"))

    def save_hist():
        np.savez(os.path.join(out, "history.npz.tmp.npz"), cd=np.array(hist["cd"]), cl=np.array(hist["cl"]),
                 cz=np.array(hist["cz"]), parts=np.array(hist["parts"]).reshape(-1, len(PARTS), 3), qA=qA,
                 parts_names=PARTS, step_first=step0 + 1)
        os.replace(os.path.join(out, "history.npz.tmp.npz"), os.path.join(out, "history.npz"))

    def save_ckpt(n):
        tmp = os.path.join(out, "ckpt_cont_tmp.npz")
        np.savez(tmp, f=s.f, step=n, f_outlet_prev=getattr(s, "_f_outlet_prev", np.zeros(1)))
        os.replace(tmp, os.path.join(out, "ckpt_cont.npz"))

    qA = 0.5 * s.rho0 * s.u0 ** 2 * s.ref_area
    car_x0 = int(np.nonzero(geo["solid"].any(axis=(0, 1)))[0][0])
    noise_box = (slice(4, nz - 4), slice(3, ny - 3), slice(3, car_x0 - 10))

    if snap_next == 0:
        snapshot(0)
        n_acc += 1
        snap_next = 1
    t_run = time.time()
    status = "ok"
    n_steps_here = 0
    for n in range(step_start + 1, step_end + 1):
        cd, cl, cz = s._step()
        n_steps_here += 1
        hist["cd"].append(cd)
        hist["cl"].append(cl)
        hist["cz"].append(cz)
        hist["parts"].append(s.part_force_history[-1])
        s.part_force_history.clear()
        if not np.isfinite(cd) or abs(cl) > 50:
            status = f"diverged at step {n} (Cd={cd}, Cl={cl})"
            say(status)
            break
        if (n - step0) % a.every == 0:
            snapshot(snap_next)
            n_acc += 1
            snap_next += 1
        if (n - step0) % a.log_every == 0:
            rho, ux, uy, uz = macroscopic_3d(s.f)
            umax = float(np.sqrt(ux * ux + uy * uy + uz * uz)[~s.solid].max())
            noise = float(np.sqrt(uy[noise_box].var() + uz[noise_box].var()) / a.u0)
            P = np.mean(hist["parts"][-a.log_every:], axis=0) / qA
            el = time.time() - t_run
            sps = el / n_steps_here
            say(f"step {n:6d} (+{n - step0:5d})  Cd {np.mean(hist['cd'][-a.log_every:]):+.4f}  "
                f"Cl {np.mean(hist['cl'][-a.log_every:]):+.4f}  |u|max/u0 {umax / a.u0:.2f}  noise {noise:.3f}  "
                f"rho [{rho[~s.solid].min():.4f},{rho[~s.solid].max():.4f}]  Cl parts "
                + " ".join(f"{p}:{P[k, 1]:+.3f}" for k, p in enumerate(PARTS))
                + f"  {sps:.3f} s/step (snap {tsnap[0] / n_steps_here:.3f}, write {wtime[0] / n_steps_here:.3f} bg)  "
                f"snaps {snap_next}  [{time.strftime('%H:%M:%S')}]")
            json.dump(dict(step=n, steps_done=n - step0, steps_total=n_total, snaps_written=snap_next,
                           snaps_total=a.n_snaps + 1, s_per_step=sps, eta_min=(step_end - n) * sps / 60,
                           time=time.strftime("%Y-%m-%d %H:%M:%S")),
                      open(os.path.join(out, "progress.json"), "w"))
            if not np.isfinite(umax) or umax > 4.0 * a.u0:
                status = f"diverged at step {n} (|u|max/u0 {umax / a.u0:.2f})"
                say(status)
                break
            if werr:
                status = f"writer error {werr[0]}"
                say(status)
                break
        if a.ckpt_every and (n - step0) % a.ckpt_every == 0 and n < step_end:
            q.join()
            save_hist()
            save_sums(snap_next)
            save_ckpt(n)
    q.put(None)
    q.join()
    wall = time.time() - t_run
    save_hist()
    save_sums(snap_next)
    save_ckpt(s.step_count)
    run_info.update(status=status, steps_this_session=n_steps_here, wall_s_this_session=wall,
                    s_per_step=wall / max(1, n_steps_here), snap_s_per_step=tsnap[0] / max(1, n_steps_here),
                    write_s_total=wtime[0], snaps_written=snap_next, final_step=int(s.step_count),
                    writer_errors=werr, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    sessions = run_info.get("sessions", [])
    if a.resume:
        old = json.load(open(os.path.join(out, "run_info.json")))
        sessions = old.get("sessions", [])
        for k in ("started",):
            run_info[k] = old.get(k, run_info[k])
    sessions.append(dict(from_step=step_start, to_step=int(s.step_count), wall_s=wall, steps=n_steps_here))
    run_info["sessions"] = sessions
    json.dump(run_info, open(os.path.join(out, "run_info.json"), "w"), indent=1)
    say(f"[{time.strftime('%H:%M:%S')}] done: {status}; {n_steps_here} steps in {wall:.0f} s "
        f"({wall / max(1, n_steps_here):.3f} s/step); snapshots 0..{snap_next - 1}")


if __name__ == "__main__":
    main()
