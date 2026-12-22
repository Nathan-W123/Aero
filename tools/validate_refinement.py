"""
Reproduce the local-refinement validation in aero/lbm/refine3d.py.

A sphere at Re = 100 in the web UI's default tunnel (96 x 48 x 48, 14 cells
across, regularized collision), run three ways:

  plain     the tunnel grid alone
  refined   the tunnel with a 2x block around the body (RefinedSolver3D)
  all-fine  the whole tunnel at twice the resolution (192 x 96 x 96)

Each runs the same physical time (``--steps`` tunnel steps; the all-fine grid
takes two steps for each) and Cd is the mean over the second half.  The table
gives Cd against the all-fine value and the time per tunnel step against the
plain grid's.  Times are this machine's and only mean something when nothing
else is running.

    python3 tools/validate_refinement.py              # ~20 min on 4 cores
    python3 tools/validate_refinement.py --steps 1000 # a quick look
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aero.geometry3d.sphere import Sphere                                     # noqa: E402
from aero.lbm.refine3d import RefinedSolver3D, fine_body_mask, refinement_box  # noqa: E402
from aero.lbm.solver3d import Solver3D                                        # noqa: E402

GRID = (48, 48, 96)          # (Nz, Ny, Nx), the web UI's default 3D tunnel
RADIUS = 7.0                 # 14 cells across
U0 = 0.05


def omega_for(re: float, d: float) -> float:
    return 1.0 / (3.0 * U0 * d / re + 0.5)


def second_half_mean(history) -> float:
    h = np.asarray(history, dtype=float)
    return float(h[len(h) // 2:].mean())


def timed(solver, steps: int, chunk: int = 250) -> float:
    """Run ``steps`` steps; return seconds per step."""
    t0, done = time.perf_counter(), 0
    while done < steps:
        n = min(chunk, steps - done)
        solver.run(n, check_every=10 ** 9, verbose=False)
        done += n
    return (time.perf_counter() - t0) / steps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--steps", type=int, default=3000, help="tunnel steps (the all-fine grid runs twice as many)")
    ap.add_argument("--re", type=float, default=100.0)
    ap.add_argument("--collision", default="regularized")
    ap.add_argument("--skip-fine", action="store_true", help="skip the all-fine run (the slow one)")
    ap.add_argument("--json", help="also write the results here")
    args = ap.parse_args()

    nz, ny, nx = GRID
    d = 2.0 * RADIUS
    geom = Sphere(radius=RADIUS)
    solid = geom.mark_solid(nz, ny, nx)
    kw = dict(u0=U0, collision=args.collision)
    rows = {}

    plain = Solver3D(Nz=nz, Ny=ny, Nx=nx, solid=solid, omega=omega_for(args.re, d), D=d,
                     ref_area=np.pi * RADIUS ** 2, **kw)
    sec = timed(plain, args.steps)
    rows["plain"] = {"grid": f"{nx}x{ny}x{nz}", "across": d, "cd": second_half_mean(plain.Cd_history), "sec": sec}
    print(f"plain     Cd {rows['plain']['cd']:.4f}  {sec * 1e3:.1f} ms/step", flush=True)

    box = refinement_box(solid, d)
    fine = fine_body_mask(geom, (nz, ny, nx), box)
    ref = RefinedSolver3D(nz, ny, nx, solid, box, fine, omega=omega_for(args.re, d), D=d,
                          ref_area=np.pi * RADIUS ** 2, **kw)
    sec = timed(ref, args.steps)
    rows["refined"] = {"grid": f"{nx}x{ny}x{nz} + 2x block {box}", "across": 2 * d,
                       "cd": second_half_mean(ref.Cd_history), "sec": sec}
    print(f"refined   Cd {rows['refined']['cd']:.4f}  {sec * 1e3:.1f} ms/step", flush=True)

    if not args.skip_fine:
        big = Sphere(radius=2 * RADIUS)
        allfine = Solver3D(Nz=2 * nz, Ny=2 * ny, Nx=2 * nx, solid=big.mark_solid(2 * nz, 2 * ny, 2 * nx),
                           omega=omega_for(args.re, 2 * d), D=2 * d, ref_area=np.pi * (2 * RADIUS) ** 2, **kw)
        sec = 2.0 * timed(allfine, 2 * args.steps)                   # two fine steps per tunnel step
        rows["all-fine"] = {"grid": f"{2 * nx}x{2 * ny}x{2 * nz}", "across": 2 * d,
                            "cd": second_half_mean(allfine.Cd_history), "sec": sec}
        print(f"all-fine  Cd {rows['all-fine']['cd']:.4f}  {sec * 1e3:.1f} ms per tunnel step", flush=True)

    ref_cd = rows.get("all-fine", {}).get("cd")
    print(f"\nSphere, Re {args.re:g}, {args.collision}, {args.steps} tunnel steps, Cd over the second half")
    print(f"{'run':<10}{'cells across':>13}{'Cd':>9}{'vs all-fine':>13}{'time/step':>11}")
    for name, r in rows.items():
        vs = f"{100 * (r['cd'] / ref_cd - 1):+.1f}%" if ref_cd else "--"
        print(f"{name:<10}{r['across']:>13.0f}{r['cd']:>9.4f}{vs:>13}{r['sec'] / rows['plain']['sec']:>10.1f}x")
    if args.json:
        Path(args.json).write_text(json.dumps({"re": args.re, "collision": args.collision,
                                               "steps": args.steps, "runs": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
