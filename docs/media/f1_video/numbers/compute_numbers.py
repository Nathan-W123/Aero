#!/usr/bin/env python3
"""Numbers, text and style for the Aero F1 LinkedIn video (4:5, 1080x1350, 30 fps, 690 frames).

    python3 compute_numbers.py                 # re-runnable; writes everything next to this file
    python3 compute_numbers.py --wording-only  # after a wording change in ../edit/copy.json: keep every
                                               # computed number (numbers.json, style.json as they are) and
                                               # only refill the words, re-measure the boxes, re-check the
                                               # layout; needs only numbers.json, style.json, the run's
                                               # summary.json + history.npz (B4 readout) and the font
    --force    write the outputs even if a layout check fails (otherwise they go to check/failed/ and
               numbers.json, text.json, readout.json, ... are left as they were)

Every number that appears on screen is computed here from the run's own files:
  car2/runs/s40_re2750/{summary.json, history.npz, mean_fields.npz, geometry.npz, run.log}
  car2/runs/s30_re2750/summary.json      (second-grid check; "pending" until it exists)
  car2/runs/s40_re5500, s40_re11000      (rejected higher-Re attempts)
  validate_refinement.json / .log        (sphere check)
  car2/car_run.py, samples/stl/make_tunnel_car.py (constants the run used, parsed, not retyped)
  /proc/cpuinfo                          (CPU model)
The only typed inputs are the stated assumptions for the real-car comparison (air at 20 C,
1 atm, Sutherland's law, two road speeds) and presentation choices (frame ranges, rounding).
Style values are parsed from the galaxy LinkedIn cut's source and config.

Outputs: numbers.json, readout.json, text.json, style.json, equation.png, numbers.md,
headlines.md, fonts/Inter-Bold.otf, check/text_preview.png, ../edit/copy_status.md (every copy.json
entry with its filled text, layer, frames and size now).  The DONE marker is written by hand after
review.  Paths in the outputs ('source' columns) are relative to the pipeline folder (assets/...) or
the run-data root (car2/..., validate_refinement.*), so they read the same in the scratch layout and
in the repo copy.

Wording: every on-screen string is a template in ../edit/copy.json (python3 compute_numbers.py
--copy <file> reads another one).  This script fills the templates with the computed displays;
it holds no on-screen wording of its own.  See ../edit/HOW_TO_EDIT_TEXT.md.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parent if (HERE.parent / "car2").is_dir() else HERE.parents[1]   # data root (car2/, validate_refinement.*): repo layout = this pipeline folder; scratch layout = <scratchpad>
RUNS = SCRATCH / "car2" / "runs"
RUN = RUNS / "s40_re2750"
RUN30 = RUNS / "s30_re2750"
CAR_RUN = SCRATCH / "car2" / "car_run.py"
GEN = next((p / "samples/stl/make_tunnel_car.py" for p in HERE.parents if (p / "samples/stl/make_tunnel_car.py").is_file()), Path("/home/user/Aero/samples/stl/make_tunnel_car.py"))   # the Aero repo above this folder, else the original clone
VAL_JSON = SCRATCH / "validate_refinement.json"
VAL_LOG = SCRATCH / "validate_refinement.log"
ASSETS = HERE.parent / "assets"               # = SCRATCH / "video" / "assets" in the scratch layout
GAL = Path("/home/user/nathan-w123/galaxy-collision-sim/render")
FONT = next((p for p in (Path("/usr/share/fonts/opentype/inter/Inter-Bold.otf"), HERE / "fonts" / "Inter-Bold.otf")
             if p.is_file()), Path("/usr/share/fonts/opentype/inter/Inter-Bold.otf"))   # fonts-inter, else numbers/fonts/

W, H, FPS, NFRAMES = 1080, 1350, 30, 690
MINUS = "\u2212"
BEATS = {"B1": (0, 89), "B2": (90, 179), "B3": (180, 269), "B4": (270, 419),
         "B5": (420, 547), "B6": (548, 615), "B7": (616, 689)}   # review fixes: B5 +8 frames, B6/B7 later

N = {}                                         # key -> entry (numbers.json)

# ---- on-screen wording: ../edit/copy.json (templates; numbers are filled in here) -----------------
sys.path.insert(0, str(HERE.parent / "edit"))
import copytext  # noqa: E402

COPY_PATH = Path(sys.argv[sys.argv.index("--copy") + 1]) if "--copy" in sys.argv else HERE.parent / "edit" / "copy.json"
COPY = copytext.load(COPY_PATH)
COPY_USED = set()


def ct(key, **local):
    """The filled on-screen string of copy.json entry `key`: numbers.json displays (as {key}, and
    {key.display_x}) plus the local values given here."""
    COPY_USED.add(key)
    return copytext.text(COPY, key, copytext.number_values(N), **local)


def ct_keys(key):
    """numbers.json keys a copy entry's template refers to (for the element's number_keys)."""
    out = []
    for p in copytext.placeholders(copytext.raw(COPY, key)):
        k = p if p in N else p.rsplit(".", 1)[0]
        if k in N and k not in out:
            out.append(k)
    return out


AIR_T_K = 293.15                               # stated assumption: air at 20 C (real-car comparison)


def rel(p):
    """A source path as written into the outputs: relative to the pipeline folder (assets/...), else to
    the run-data root (car2/..., validate_refinement.*), so it is the same text in both layouts."""
    p = Path(p)
    for base in (HERE.parent, SCRATCH):
        try:
            return str(p.relative_to(base))
        except ValueError:
            pass
    return str(p)


# ---- displays that carry a word: the word comes from copy.json (unit.* / word.*), so every on-screen
#      word is in that one file.  Used when the value is computed and again by --wording-only.
def unit(k):
    return ct("unit." + k)


WORD_DISPLAYS = {
    "cells": lambda v: f"{v / 1e6:.1f} {unit('million')}",
    "car_length": lambda v: f"{v:g} {unit('m')}",
    "cl_word": lambda v: (lambda up, down: up if N["cl"]["value"] > 0 else down)(ct("word.lift"), ct("word.downforce")),
    "real_f1.re_200kmh": lambda v: f"{v / 1e6:.0f} {unit('million')}",
    "real_f1.re_300kmh": lambda v: f"{v / 1e6:.0f} {unit('million')}",
    "real_f1.speeds_kmh": lambda v: f"{v[0]:.0f}\u2013{v[1]:.0f} {unit('km_h')}",
    "real_f1.re_range": lambda v: f"{v[0] / 1e6:.0f}\u2013{v[1] / 1e6:.0f} {unit('million')}",
    "voxel.cell_mm": lambda v: f"{v:.0f} {unit('mm')}",
    "voxel.mesh_mm": lambda v: f"{v:.0f} {unit('mm')}",
    "voxel.wall_point_median_mm": lambda v: f"{v:.2f} {unit('mm')}",
}


def wd(key, value):
    """The display of a word-carrying entry (WORD_DISPLAYS)."""
    return WORD_DISPLAYS[key](value)


def put(key, value, display, source, how, **extra):
    N[key] = {"value": value, "display": display, "source": source, "how": how, **extra}
    return display


def sgn(v, nd=2):
    """Signed with a true minus sign; a value that rounds to zero has no sign."""
    s = f"{abs(v):.{nd}f}"
    if float(s) == 0.0:
        return s
    return ("+" if v > 0 else MINUS) + s


def pct(v, nd=1):
    return sgn(100.0 * v, nd) + "%"


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ----------------------------------------------------------------------------- sources
def parse_car_run():
    src = CAR_RUN.read_text()
    tree = ast.parse(src)
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    kw = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Solver3D":
            for k in node.keywords:
                try:
                    kw[k.arg] = ast.literal_eval(k.value)
                except Exception:
                    pass
    m = re.search(r'"--noise-max", type=float, default=([0-9.]+)', src)
    consts["noise_max"] = float(m.group(1))
    m = re.search(r"les_cs: float = ([0-9.]+)", src)
    consts["les_cs"] = float(m.group(1))
    return consts, kw


def load_generator():
    spec = importlib.util.spec_from_file_location("mtc_numbers", GEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cpu_model():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def first_log_line(path):
    return Path(path).read_text().splitlines()[0]


def last_step_line(path):
    lines = [l for l in Path(path).read_text().splitlines() if l.startswith("step")]
    return lines[-1] if lines else None


def running_cmdline(out_fragment):
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            c = (p / "cmdline").read_bytes().split(b"\0")
        except Exception:
            continue
        args = [a.decode(errors="replace") for a in c if a]
        if any(a.endswith("car_run.py") for a in args) and any(out_fragment in a for a in args):
            return args
    return None


# ----------------------------------------------------------------------------- the run
def run_numbers():
    S = json.loads((RUN / "summary.json").read_text())
    info = S["info"]
    consts, kw = parse_car_run()
    src_sum = rel(RUN / "summary.json")
    assert S["status"] == "ok"

    re_L = float(S["re_L"])
    put("re", re_L, f"{re_L:,.0f}", src_sum, "summary.re_L (Re = u0 L / nu on the car length L)")
    u0 = float(S["u0"])
    put("u0_lattice", u0, f"{u0:g}", src_sum, "summary.u0 (lattice units)")
    mach = u0 * math.sqrt(3.0)
    put("mach_lattice", mach, f"{mach:.2f}", src_sum,
        "u0 / c_s with the lattice sound speed c_s = 1/sqrt(3): u0*sqrt(3)")
    nx, ny, nz = S["dims"]
    put("grid", [nx, ny, nz], f"{nx} \u00d7 {ny} \u00d7 {nz}", src_sum, "summary.dims (nx, ny, nz)")
    cells = int(S["cells"])
    assert cells == nx * ny * nz
    put("cells", cells, wd("cells", cells), src_sum, "summary.cells = nx*ny*nz",
        display_exact=f"{cells:,}")
    steps = int(S["steps_done"])
    put("steps", steps, f"{steps:,}", src_sum, "summary.steps_done")
    wall = float(S["wall_s"])
    put("wall_time", wall, f"{wall / 60:.0f}", src_sum, "summary.wall_s / 60, rounded to minutes",
        unit="minutes", display_seconds=f"{wall:,.0f} s")
    sps = float(S["s_per_step"])
    put("s_per_step", sps, f"{sps:.2f} s", src_sum, "summary.s_per_step")
    mlups = cells / sps / 1e6
    put("mlups", mlups, f"{mlups:.1f} million cell updates/s", src_sum, "cells / s_per_step / 1e6")
    cores = int(S["host"]["cores"])
    put("cores", cores, f"{cores}", src_sum, "summary.host.cores (os.cpu_count() in the run)")
    cpu = cpu_model()
    put("cpu_model", cpu, cpu, "/proc/cpuinfo", "first 'model name' line of the CURRENT VM (not on screen). The run "
        "recorded only its core count (summary.host.cores); it finished before this VM booted, so the CPU model is "
        "probably the same VM type but not recorded")
    L_cells = float(info["L_cells"])
    car_len = float(consts["CAR_LENGTH_M"])
    cell_m = car_len / L_cells
    put("cell_size", cell_m * 1000, f"{cell_m * 1000:.0f} mm", src_sum + " + car_run.py",
        "CAR_LENGTH_M / info.L_cells (= 1 / scale, scale 0.02 cells per mm)")
    put("car_length", car_len, wd("car_length", car_len), rel(CAR_RUN), "CAR_LENGTH_M (the Re length)",
        cells=f"{L_cells:.0f} cells")
    a0, a1 = int(S["avg_from"]), steps
    put("avg_window", [a0, a1], f"{a0:,}\u2013{a1:,}", src_sum, "summary.avg_from to steps_done")
    ftt = steps * u0 / L_cells
    put("flow_throughs", ftt, f"{ftt:.1f}", src_sum, "steps * u0 / L_cells: car lengths of air passed the car")
    put("flow_throughs_avg", (a1 - a0) * u0 / L_cells, f"{(a1 - a0) * u0 / L_cells:.1f}", src_sum,
        "averaging window in car lengths of air")
    lat = str(kw.get("lattice", "")).lower()
    q = int(re.fullmatch(r"d3q(\d+)", lat).group(1))
    put("lattice", lat.upper(), lat.upper(), rel(CAR_RUN), "Solver3D(lattice=...) in make_solver")
    put("q_velocities", q, f"{q}", rel(CAR_RUN), "the Q of D3Q19: discrete velocities c_i per cell (one at rest)")
    put("distributions_per_step", q * cells, f"{q * cells / 1e6:.0f} million", rel(CAR_RUN) + " + " + src_sum,
        "Q * cells: f_i values updated every step")
    put("collision", kw.get("collision"), str(kw.get("collision")), rel(CAR_RUN), "Solver3D(collision=...)")
    put("les_model", info["les_model"], info["les_model"], src_sum,
        f"summary.info.les_model (Smagorinsky Cs = {consts['les_cs']} from make_solver's default)")
    put("bouzidi", bool(kw.get("bouzidi")), "Bouzidi interpolated bounce-back", rel(CAR_RUN), "Solver3D(bouzidi=True)")
    put("tau", float(info["tau"]), f"{info['tau']:.3f}", src_sum, "summary.info.tau (molecular relaxation time)")
    put("nu_lattice", float(info["nu"]), f"{info['nu']:.4f}", src_sum, "summary.info.nu = u0 L_cells / Re")
    A_cells = float(info["frontal_area_cells"])
    put("frontal_area", A_cells * cell_m ** 2, f"{A_cells * cell_m ** 2:.2f} m\u00b2", src_sum,
        "info.frontal_area_cells * cell_size^2 (the Cd/Cl reference area)", cells=A_cells)
    put("road_speed", float(info["wheel_contact_speed_max"]) / u0,
        f"{info['wheel_contact_speed_max'] / u0:.3f} u0", src_sum,
        "info.wheel_contact_speed_max / u0 (tyre contact patch moves with the road at u0; wall_bc='road')")
    put("n_links", int(info["n_links"]), f"{info['n_links']:,}", src_sum, "Bouzidi wall links")
    noise = S["upstream_noise"]
    put("upstream_noise_final", noise[-1][1], f"{100 * noise[-1][1]:.1f}% of u0", src_sum,
        f"upstream transverse rms / u0 at step {noise[-1][0]} (limit {consts['noise_max']} = "
        f"{100 * consts['noise_max']:.0f}%, car_run.py --noise-max)")
    put("upstream_noise_max_after_1500", max(v for s, v in noise if s >= 1500),
        f"{100 * max(v for s, v in noise if s >= 1500):.1f}% of u0", src_sum,
        "max upstream noise from step 1500 on (the validity check starts at 1500)")
    return S, consts


def force_numbers(S):
    h = np.load(RUN / "history.npz")
    cd, cl, parts, qA = h["cd"], h["cl"], h["parts"], float(h["qA"])
    names = [str(n) for n in h["parts_names"]]
    src = rel(RUN / "history.npz")
    a0 = int(S["avg_from"])
    n = len(cd)
    assert n == S["steps_done"]
    P = parts / qA
    assert np.abs(P[:, :, 0].sum(1) - cd).max() < 1e-9 and np.abs(P[:, :, 1].sum(1) - cl).max() < 1e-9
    cd_m, cl_m = float(cd[a0:].mean()), float(cl[a0:].mean())
    assert abs(cd_m - S["cd_mean"]) < 1e-12 and abs(cl_m - S["cl_mean"]) < 1e-12
    how = f"mean of history cd/cl[{a0}:{n}] (steps {a0 + 1}-{n}); equals summary.cd_mean/cl_mean"
    put("cd", cd_m, f"{cd_m:.2f}", src, how, display3=f"{cd_m:.3f}")
    put("cl", cl_m, sgn(cl_m), src, how + "; positive = lift", display3=sgn(cl_m, 3))
    put("cl_word", "lift" if cl_m > 0 else "downforce", wd("cl_word", None), src,
        "sign of the mean Cl (y up: positive = lift)")
    # batch-means 95 % interval (6 batches of 1000 steps)
    from scipy import stats
    nb = 6
    for key, arr in (("cd", cd), ("cl", cl)):
        b = arr[a0:].reshape(nb, -1).mean(1)
        hw = float(stats.t.ppf(0.975, nb - 1) * b.std(ddof=1) / math.sqrt(nb))
        put(key + "_ci95", hw, f"\u00b1{hw:.3f}", src, f"95% half-width, batch means of {nb} x "
            f"{(n - a0) // nb} steps, Student t (not on screen)")
    mid = (a0 + n) // 2
    halves = {}
    for key, arr in (("cd", cd), ("cl", cl)):
        h1, h2 = float(arr[a0:mid].mean()), float(arr[mid:].mean())
        halves[key] = (h1, h2)
        d = (lambda v: f"{v:.3f}") if key == "cd" else (lambda v: sgn(v, 3))
        put(key + "_halves", [h1, h2], f"{d(h1)} / {d(h2)}", src,
            f"means over steps {a0 + 1}-{mid} and {mid + 1}-{n}")
    put("converged_cl_halves_equal_3dp", sgn(halves["cl"][0], 3) == sgn(halves["cl"][1], 3),
        "yes" if sgn(halves["cl"][0], 3) == sgn(halves["cl"][1], 3) else "no", src,
        "both halves give the same Cl to 3 decimals")
    pcd = {nm: float(P[a0:, k, 0].mean()) for k, nm in enumerate(names)}
    pcl = {nm: float(P[a0:, k, 1].mean()) for k, nm in enumerate(names)}
    for nm in names:
        assert abs(pcd[nm] - S["parts_cd"][nm]) < 1e-12 and abs(pcl[nm] - S["parts_cl"][nm]) < 1e-12
        put(f"part_cl.{nm}", pcl[nm], sgn(pcl[nm]), src, f"parts[{a0}:, {names.index(nm)}, 1] / qA, mean",
            display3=sgn(pcl[nm], 3),
            halves=[float(P[a0:mid, names.index(nm), 1].mean()), float(P[mid:, names.index(nm), 1].mean())])
        put(f"part_cd.{nm}", pcd[nm], f"{pcd[nm]:.2f}", src, f"parts[{a0}:, {names.index(nm)}, 0] / qA, mean",
            display3=f"{pcd[nm]:.3f}")
    down = {k: v for k, v in pcl.items() if v < 0}
    floor_share = pcl["floor+diffuser"] / sum(down.values())
    put("floor_share_of_downforce", floor_share, f"{100 * floor_share:.0f}%", src,
        "Cl_floor / (sum of Cl over the parts with Cl < 0: " + ", ".join(sorted(down)) + ")")
    wings = pcl["front_wing"] + pcl["rear_wing"]
    put("wings_net_cl", wings, sgn(wings), src, "Cl_front_wing + Cl_rear_wing (positive: the pair lifts)",
        display3=sgn(wings, 3))
    lifters = pcl["wheels"] + pcl["body"]
    put("body_plus_wheels_cl", lifters, sgn(lifters), src, "Cl_wheels + Cl_body")
    put("downforce_parts_cl", sum(down.values()), sgn(sum(down.values())), src, "sum of the negative part Cl")
    ws = pcd["wheels"] / cd_m
    put("wheels_share_of_drag", ws, f"{100 * ws:.0f}%", src, "Cd_wheels / Cd")
    rounded_sum = sum(float(sgn(v).replace(MINUS, "-")) for v in pcl.values())
    put("part_cl_rounded_sum", rounded_sum, sgn(rounded_sum), src,
        "sum of the six 2-decimal part values as shown (differs from the total by rounding)")
    return dict(cd=cd, cl=cl, P=P, names=names, a0=a0, n=n, pcl=pcl, pcd=pcd, cd_m=cd_m, cl_m=cl_m)


F_NAMES = ["front_wing", "rear_wing", "suspension", "wheels", "floor+diffuser", "body"]
FF_DEFS = {   # far-field regions for the local static pressure p_ff(x) (metres; the first is the primary)
    "corner": ("|z| > 2.6 m and 2.75 < y < 3.75 m (next to the periodic sides, under the slip ceiling)",
               lambda Z, Y: (np.abs(Z) > 2.6) & (Y > 2.75) & (Y < 3.75)),
    "ceiling": ("y > 3.5 m, all z", lambda Z, Y: (Y > 3.5) & np.ones_like(Z, bool)),
    "sides_all_y": ("|z| > 2.0 m, all y", lambda Z, Y: (np.abs(Z) > 2.0) & np.ones_like(Y, bool)),
    "outside_box": ("|z| > 1.6 m or y > 2.0 m", lambda Z, Y: (np.abs(Z) > 1.6) | (Y > 2.0)),
    "sides_low": ("|z| > 2.6 m and 0.5 < y < 1.5 m (car height)", lambda Z, Y: (np.abs(Z) > 2.6) & (Y > 0.5) & (Y < 1.5)),
}
BAR_GROUPS = [("whole_car", None), ("floor", ["floor+diffuser"]), ("wings", ["front_wing", "rear_wing"]),
              ("wheels_susp", ["wheels", "suspension"]), ("body", ["body"])]     # labels: copy.json b5.bar_label.*


def part_reference_numbers(F):
    """PHYS-1: the solver's per-part forces (summary.json parts_cl) are referenced to the inlet plane's
    pressure (solver3d._rho_inf, x index 1).  The confined tunnel leaves the air around the car 0.07-0.20 q
    below that, and the parts are open surfaces (the floor's top is partly covered by the body), so a part's
    Cl contains -(1/A_ref) * integral of Cp_ff(x) n_y dA over its wetted surface.  Re-referenced to the local
    far-field static p_ff(x):  Cl_k' = Cl_k(solver) + (1/A_ref) sum_faces Cp_ff(x_face) (n dA)_y  (wetted faces;
    the flat tyre-road contact caps carry no fluid links and are left out).  Mesh = assets/car_pos/idx/part
    (the zero level of the solver's own SDF, CCW = outward).  Both grids, five far-field definitions."""
    pos = np.fromfile(ASSETS / "car_pos.f32", "<f4").reshape(-1, 3).astype(np.float64)
    idx = np.fromfile(ASSETS / "car_idx.u32", "<u4").reshape(-1, 3)
    part = np.fromfile(ASSETS / "car_part.u8", "u1")
    a, b, c = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    fa = 0.5 * np.cross(b - a, c - a)
    cx = (a[:, 0] + b[:, 0] + c[:, 0]) / 3.0
    pl = part[idx]
    flab = np.where((pl[:, 0] == pl[:, 1]) | (pl[:, 0] == pl[:, 2]), pl[:, 0], pl[:, 1])
    cap = np.stack([a[:, 1], b[:, 1], c[:, 1]], 1).max(1) < 1e-3          # flat contact caps on the road
    closure = float(np.abs(fa.sum(0)).max())
    names = F["names"]
    out = {}
    for run in ("s40_re2750", "s30_re2750"):
        rd = RUNS / run
        if not (rd / "summary.json").exists():
            continue
        S = json.loads((rd / "summary.json").read_text())
        g = np.load(rd / "geometry.npz")
        m = np.load(rd / "mean_fields.npz")
        sc, off = float(g["scale"]), np.asarray(g["off"], float)
        solid = g["solid"]
        rho = m["rho"].astype(np.float64)
        nz, ny, nx = rho.shape
        u0 = float(S["u0"])
        q = 0.5 * u0 ** 2
        rin = float(rho[:, :, 1][~solid[:, :, 1]].mean())
        xc = (np.arange(nx) + 0.5 - off[0]) / (1000 * sc)
        yc = (np.arange(ny) + 0.5 - off[1]) / (1000 * sc)
        zc = (np.arange(nz) + 0.5 - off[2]) / (1000 * sc)
        Z, Y = np.meshgrid(zc, yc, indexing="ij")
        A_ref = float(S["info"]["frontal_area_cells"]) / (1000 * sc) ** 2
        res = {"A_ref_m2": A_ref, "solver_parts_cl": S["parts_cl"], "solver_cl": S["cl_mean"], "defs": {}}
        for key, (desc, fn) in FF_DEFS.items():
            msk = fn(Z, Y)
            prof = np.array([((rho[:, :, i][msk & ~solid[:, :, i]].mean() - rin) / 3.0) / q for i in range(nx)])
            ff = np.interp(cx, xc, prof)
            loc = {}
            for k, nm in enumerate(names):
                sel = (flab == k) & ~cap
                loc[nm] = float(S["parts_cl"][nm] + (ff[sel] * fa[sel, 1]).sum() / A_ref)
            cap_d = float((ff[cap] * fa[cap, 1]).sum() / A_ref)
            res["defs"][key] = {"desc": desc, "cp_ff_at_x": {str(x): float(np.interp(x, xc, prof)) for x in (0.0, 2.75, 5.5)},
                                "parts_cl_local": loc, "sum_local": float(sum(loc.values())),
                                "contact_cap_share": cap_d}
        # under-floor flow: fluid nodes between the road and the floor+diffuser underside
        lab = g["labels"]
        fl = lab == names.index("floor+diffuser")
        col = fl.any(1)
        yfl = np.where(fl, np.arange(ny)[None, :, None], ny).min(1)
        under = (np.arange(ny)[None, :, None] < yfl[:, None, :]) & col[:, None, :] & ~solid
        res["under_floor"] = {"nodes": int(under.sum()), "ux_over_u0": float(m["ux"][under].mean() / u0),
                              "cp_inlet": float(((rho[under].mean() - rin) / 3.0) / q),
                              "median_gap_cells": float(np.median(yfl[col]))}
        out[run] = res
    r40 = out["s40_re2750"]
    prim = r40["defs"]["corner"]["parts_cl_local"]
    src = rel(RUN / "mean_fields.npz") + " + assets/car_pos.f32, car_idx.u32, car_part.u8 + " + rel(RUN / "summary.json")
    how = ("solver part Cl (inlet-plane reference) + (1/A_ref) sum over the part's wetted mesh faces of Cp_ff(x) (n dA)_y, "
           "Cp_ff(x) = mean Cp over fluid nodes with " + FF_DEFS["corner"][0] + " at each x; tyre-road contact caps excluded")
    put("ref.closure_m2", closure, f"{closure:.1e}", "assets mesh", "max |sum of n dA| over the whole closed car mesh (0 = closed)")
    put("ref.cp_ff_profile", r40["defs"]["corner"]["cp_ff_at_x"],
        " / ".join(f"{float(k):g} m {sgn(v)}" for k, v in r40["defs"]["corner"]["cp_ff_at_x"].items()),
        rel(RUN / "mean_fields.npz"), "far-field Cp vs the inlet plane at the nose, mid-car and tail (" + FF_DEFS["corner"][0] + ")")
    for k, nm in enumerate(names):
        spread = [r40["defs"][d]["parts_cl_local"][nm] for d in FF_DEFS]
        s30 = [out["s30_re2750"]["defs"][d]["parts_cl_local"][nm] for d in FF_DEFS] if "s30_re2750" in out else []
        put(f"part_cl_local.{nm}", prim[nm], sgn(prim[nm]), src, how,
            solver=F["pcl"][nm], range_all_defs_s40=[min(spread), max(spread)],
            range_all_defs_s30=[min(s30), max(s30)] if s30 else None)
    bars = []
    for key, members in BAR_GROUPS:
        label = ct(f"b5.bar_label.{key}")
        if members is None:
            v, v_inlet = F["cl_m"], F["cl_m"]
            spread = [v, v]
            s30 = [json.loads((RUN30 / "summary.json").read_text())["cl_mean"]] * 2 if (RUN30 / "summary.json").exists() else None
            how_b = "the run's total Cl (summary.cl_mean, history mean); closed surface, so the reference cancels except on the contact caps"
        else:
            v = sum(prim[mm] for mm in members)
            v_inlet = sum(F["pcl"][mm] for mm in members)
            spread = [min(sum(r40["defs"][d]["parts_cl_local"][mm] for mm in members) for d in FF_DEFS),
                      max(sum(r40["defs"][d]["parts_cl_local"][mm] for mm in members) for d in FF_DEFS)]
            s30 = ([min(sum(out["s30_re2750"]["defs"][d]["parts_cl_local"][mm] for mm in members) for d in FF_DEFS),
                    max(sum(out["s30_re2750"]["defs"][d]["parts_cl_local"][mm] for mm in members) for d in FF_DEFS)]
                   if "s30_re2750" in out else None)
            how_b = "sum of part_cl_local over " + ", ".join(members)
        put(f"bar.{key}", v, sgn(v), src, how_b, label=label, members=members, solver_inlet_ref=v_inlet,
            range_s40_all_defs=spread, range_s30_all_defs=s30)
        bars.append({"key": key, "label": label, "cl": v, "members": members, "solver_inlet_ref": v_inlet,
                     "range_s40": spread, "range_s30": s30})
    sy = {nm: float(fa[(flab == k) & ~cap, 1].sum()) for k, nm in enumerate(names)}
    amb = {nm: r40["defs"]["corner"]["parts_cl_local"][nm] - F["pcl"][nm] for nm in names}
    put("ref.net_up_area_m2", sy, f"floor {sy['floor+diffuser']:+.2f} m\u00b2, body {sy['body']:+.2f} m\u00b2", "assets mesh",
        "sum of (n dA)_y over each part's wetted faces (negative = net downward-facing)")
    put("ref.ambient_share", amb, f"floor {sgn(-amb['floor+diffuser'])}, body {sgn(-amb['body'])}", src,
        "solver Cl minus re-referenced Cl: the part of each solver value that is the tunnel's ambient suction (primary def)")
    pi = json.loads((ASSETS / "checks.json").read_text())["cp"]["pressure_integral"]["per_part"]["wheels"]
    put("ref.wheels_surface_integral", [pi["cl_pressure_excl_contact"], pi["cl_pressure"]],
        f"{sgn(pi['cl_pressure_excl_contact'])} / {sgn(pi['cl_pressure'])}", "assets/checks.json cp.pressure_integral",
        "wheels: -sum(Cp n dA)/A_ref without / with the contact patches (inlet ref, pressure only); solver "
        + sgn(F["pcl"]["wheels"]))
    put("ref.sum_local", r40["defs"]["corner"]["sum_local"], sgn(r40["defs"]["corner"]["sum_local"]), src,
        "sum of the six re-referenced parts (wetted surface); the total minus this is the contact caps' share",
        contact_cap_share=r40["defs"]["corner"]["contact_cap_share"])
    uf40, uf30 = r40["under_floor"], out.get("s30_re2750", {}).get("under_floor")
    put("u.under_floor_s40", uf40["ux_over_u0"], f"{uf40['ux_over_u0']:.1f}\u00d7", rel(RUN / "mean_fields.npz"),
        "mean ux / u0 over fluid nodes between the road and the floor+diffuser underside (Size 40)",
        nodes=uf40["nodes"], median_gap_cells=uf40["median_gap_cells"],
        size30=uf30["ux_over_u0"] if uf30 else None)
    ck = json.loads((ASSETS / "checks.json").read_text())["cp"]
    loc = ck.get("local", {})
    if loc:
        put("cp_local.floor_underside_median", loc["floor_underside_median"], sgn(loc["floor_underside_median"]),
            "assets/checks.json cp.local", "median display Cp (vs local far field) of floor vertices facing down (n_y < -0.7)",
            floor_top=loc["floor_topside_median"], body_up=loc["body_upward_median"],
            inlet_ref=dict(floor_underside=ck["floor_underside_median"], floor_top=ck["floor_topside_median"],
                           body_up=ck["body_upward_median"]))
        put("cp_local.range", loc["range_suggested"], f"{sgn(loc['range_suggested'][0], 1)} \u2026 {sgn(loc['range_suggested'][1], 1)}",
            "assets/car_meta.json cp_local_range_suggested", loc["range_rule"] + " (the colour map car.html uses; not on screen)")
    # what the claims rest on (robust across reference and grid)
    wings40 = [sum(r40["defs"][d]["parts_cl_local"][mm] for mm in ("front_wing", "rear_wing")) for d in FF_DEFS]
    wings30 = ([sum(out["s30_re2750"]["defs"][d]["parts_cl_local"][mm] for mm in ("front_wing", "rear_wing")) for d in FF_DEFS]
               if "s30_re2750" in out else [])
    allw = wings40 + wings30 + [F["pcl"]["front_wing"] + F["pcl"]["rear_wing"]]
    if (RUN30 / "summary.json").exists():
        p30 = json.loads((RUN30 / "summary.json").read_text())["parts_cl"]
        allw.append(p30["front_wing"] + p30["rear_wing"])
    put("claim.wings_no_net_downforce", min(allw) >= 0, "yes" if min(allw) >= 0 else "NO", src,
        "front + rear wing Cl >= 0 on both grids, inlet reference and all five local references "
        f"(min {min(allw):+.3f}, max {max(allw):+.3f})", values=allw)
    put("claim.no_ground_effect_suction",
        loc.get("floor_underside_median", 0) >= loc.get("body_upward_median", 0) - 0.02 and
        ck["floor_underside_median"] >= ck["body_upward_median"] - 0.02,
        "supported", "assets/checks.json cp + cp.local",
        "the floor's underside is in no more suction than the top of the car, in either reference "
        f"(local: underside {loc.get('floor_underside_median', float('nan')):+.3f} vs body top {loc.get('body_upward_median', float('nan')):+.3f}; "
        f"inlet: {ck['floor_underside_median']:+.3f} vs {ck['body_upward_median']:+.3f}); under-floor air "
        f"{uf40['ux_over_u0']:.2f} u0 (Size 30: {uf30['ux_over_u0'] if uf30 else float('nan'):.2f}); re-referenced floor Cl "
        f"{min(r40['defs'][d]['parts_cl_local']['floor+diffuser'] for d in FF_DEFS):+.3f} .. "
        f"{max(r40['defs'][d]['parts_cl_local']['floor+diffuser'] for d in FF_DEFS):+.3f} (solver, inlet ref: {F['pcl']['floor+diffuser']:+.3f})")
    return out, bars


def wing_numbers(re_L, car_len, cell_m, nu_air):
    mtc = load_generator()
    out = {}
    for key, d in (("front_wing", mtc.FRONT_WING), ("rear_main", mtc.REAR_MAIN), ("rear_flap", mtc.REAR_FLAP)):
        c = float(d["chord"])
        put(f"chord_re.{key}", re_L * c / car_len, f"{re_L * c / car_len:,.0f}", rel(GEN),
            f"Re * chord / L with chord {c} m ({key.upper()} in make_tunnel_car.py)",
            chord_cells=round(c / cell_m, 1), thickness_cells=round(c * float(d["tc"]) / cell_m, 1))
        out[key] = c
    return out


def real_car_numbers(re_L, car_len, mach):
    # stated assumptions (not results): air at 20 C and 1 atm, Sutherland's law, ideal gas
    T, p, R, gam = AIR_T_K, 101325.0, 287.05, 1.4
    mu = 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)
    rho = p / (R * T)
    nu = mu / rho
    a = math.sqrt(gam * R * T)
    how_nu = ("Sutherland: mu = 1.716e-5 (T/273.15)^1.5 (273.15+110.4)/(T+110.4) Pa s, rho = p/(R T), "
              "T = 293.15 K, p = 101325 Pa, R = 287.05 J/(kg K)")
    put("air.nu", nu, f"{nu:.3e} m\u00b2/s", "assumption", how_nu)
    put("air.sound_speed", a, f"{a:.0f} m/s", "assumption", "sqrt(1.4 R T) at 20 C")
    speeds = [200.0, 300.0]                    # km/h, stated assumption
    res = []
    for v in speeds:
        U = v / 3.6
        r = U * car_len / nu
        res.append(r)
        put(f"real_f1.re_{v:.0f}kmh", r, wd(f"real_f1.re_{v:.0f}kmh", r), "assumption + car_run.py",
            f"U L / nu with U = {v:.0f} km/h, L = {car_len} m (CAR_LENGTH_M), nu = air.nu",
            ratio_to_run=f"{r / re_L:,.0f}x the run's Re")
        put(f"real_f1.mach_{v:.0f}kmh", U / a, f"{U / a:.2f}", "assumption", "U / sound speed")
    put("real_f1.speeds_kmh", speeds, wd("real_f1.speeds_kmh", speeds), "assumption",
        "two stated road speeds for the comparison")
    put("real_f1.re_range", res, wd("real_f1.re_range", res), "assumption",
        "real_f1.re_200kmh to re_300kmh")
    U_eq = re_L * nu / car_len
    put("run_re_as_real_speed", U_eq, f"{U_eq * 1000:.1f} mm/s", "assumption + summary.json",
        "speed at which a 5.5 m car in 20 C air would have the run's Re (Re nu / L); not on screen")
    put("lattice_mach_as_real_speed", mach * a * 3.6, f"{mach * a * 3.6:.0f} km/h", "assumption",
        "lattice Mach * sound speed in air (only the compressibility matches, not Re); not on screen")
    return nu


def cp_numbers(S):
    m = np.load(RUN / "mean_fields.npz")
    g = np.load(RUN / "geometry.npz")
    from scipy import ndimage
    rho = m["rho"].astype(np.float64)
    solid, lab = g["solid"], g["labels"]
    nz, ny, nx = rho.shape
    car_x0 = int(np.nonzero(solid.any(axis=(0, 1)))[0][0])
    box = (slice(4, nz - 4), slice(3, ny - 3), slice(3, car_x0 - 10))     # car_run.py's noise box
    rinf = float(rho[box].mean())
    u0 = float(S["u0"])
    qd = 0.5 * 1.0 * u0 ** 2
    cp = (rho - rinf) / 3.0 / qd                       # p = c_s^2 rho, c_s^2 = 1/3
    st = ndimage.generate_binary_structure(3, 1)
    near = ndimage.binary_dilation(solid, structure=st) & ~solid
    v = cp[near]
    src = rel(RUN / "mean_fields.npz")
    how = (f"Cp = (rho - rho_inf)/3 / (0.5 u0^2), rho_inf = mean rho in car_run.py's upstream box "
           f"({rinf:.5f}); fluid nodes that touch the car (6-neighbour)")
    pc = np.percentile(v, [1, 5, 50, 95, 99])
    put("cp.near_wall_p01_p99", [float(pc[0]), float(pc[4])], f"{sgn(pc[0])} \u2026 {sgn(pc[4])}", src, how,
        p05_p50_p95=[float(pc[1]), float(pc[2]), float(pc[3])])
    put("cp.near_wall_extremes", [float(v.min()), float(v.max())], f"{sgn(v.min(), 1)} / {sgn(v.max(), 1)}", src,
        how + "; the extremes sit at the tyre-road contact (y = 0) and are clipped in any legend")
    fl = lab == 4
    col = fl.any(1)
    yfl = np.where(fl, np.arange(ny)[None, :, None], ny).min(1)
    under = (np.arange(ny)[None, :, None] < yfl[:, None, :]) & col[:, None, :] & ~solid
    put("cp.under_floor_mean", float(cp[under].mean()), sgn(float(cp[under].mean())), src,
        "mean Cp over fluid nodes between the road and the floor+diffuser underside")
    put("u.under_floor_mean", float(m["ux"][under].mean() / u0), f"{m['ux'][under].mean() / u0:.2f} u0", src,
        "mean streamwise velocity under the floor / u0")
    rng = None
    meta = ASSETS / "car_meta.json"
    if meta.exists():
        cm = json.loads(meta.read_text())
        if "cp_range_suggested" in cm:
            rng = [float(x) for x in cm["cp_range_suggested"]]
    if rng is None:
        lo, hi = math.floor(pc[0] * 10) / 10, math.ceil(pc[4] * 10) / 10
        put("cp.legend_range", None, "pending", rel(meta),
            "legend ticks must come from assets/car_meta.json cp_range_suggested (the colour map the renderer "
            f"uses); not written yet. Near-wall 1st/99th percentile rounded out: [{lo:+.1f}, {hi:+.1f}]",
            status="pending", fallback=[lo, hi])
    else:
        put("cp.legend_range", rng, f"{rng[0]:+g} \u2026 {rng[1]:+g}".replace("-", "\u2212"), rel(meta),
            "car_meta.json cp_range_suggested: the inlet-referenced range (car.html ?cpref=inlet). Not on screen: "
            "the video colours by cp_local.range and its legend has words only (fix N6)", status="final")
    return rng


def sphere_numbers():
    J = json.loads(VAL_JSON.read_text())
    r = J["runs"]
    fine, plain, ref = r["all-fine"], r["plain"], r["refined"]
    src = rel(VAL_JSON)
    e_plain = plain["cd"] / fine["cd"] - 1
    e_ref = ref["cd"] / fine["cd"] - 1
    c_ref = ref["sec"] / plain["sec"]
    c_fine = fine["sec"] / plain["sec"]
    put("sphere.re", J["re"], f"{J['re']:.0f}", src, "validate_refinement.json re")
    put("sphere.err_coarse", e_plain, pct(e_plain), src, "Cd_plain / Cd_all-fine - 1",
        cd=plain["cd"], grid=plain["grid"], across=plain["across"])
    put("sphere.err_local", e_ref, pct(e_ref), src, "Cd_refined / Cd_all-fine - 1", cd=ref["cd"], grid=ref["grid"])
    put("sphere.cd_fine", fine["cd"], f"{fine['cd']:.4f}", src, "uniform 2x grid (the reference)", grid=fine["grid"])
    put("sphere.cost_local", c_ref, f"{c_ref:.1f}\u00d7", src,
        "sec_refined / sec_plain, seconds per tunnel step (same simulated time)")
    put("sphere.cost_uniform", c_fine, f"{c_fine:.0f}\u00d7", src,
        "sec_all-fine / sec_plain; the all-fine sec is already 2 fine steps per tunnel step", display1=f"{c_fine:.1f}\u00d7")
    put("sphere.err_coarse_abs", abs(e_plain), f"{100 * abs(e_plain):.1f}%", src, "|Cd_plain / Cd_all-fine - 1| (drag high)")
    put("sphere.err_local_abs", abs(e_ref), f"{100 * abs(e_ref):.1f}%", src, "|Cd_refined / Cd_all-fine - 1| (drag high)")
    rf = float(ref["across"]) / float(plain["across"])
    assert abs(float(fine["across"]) / float(plain["across"]) - rf) < 1e-9
    put("sphere.refine_factor", rf, f"{rf:g}\u00d7", src, "refinement ratio: cells across the sphere, refined block / plain "
        f"({ref['across']:g} / {plain['across']:g}; the all-fine grid has the same {fine['across']:g})",
        across_plain=plain["across"], across_refined=ref["across"], across_fine=fine["across"])
    put("sphere.local_vs_uniform", c_fine / c_ref, f"{c_fine / c_ref:.1f}\u00d7", src,
        "sec_all-fine / sec_refined: how much cheaper local refinement is than refining everywhere (not on screen)")
    # cross-check against the printed table
    log = VAL_LOG.read_text()
    m1 = re.search(r"plain\s+14\s+([0-9.]+)\s+([+\-0-9.]+)%\s+([0-9.]+)x", log)
    m2 = re.search(r"refined\s+28\s+([0-9.]+)\s+([+\-0-9.]+)%\s+([0-9.]+)x", log)
    m3 = re.search(r"all-fine\s+28\s+([0-9.]+)\s+([+\-0-9.]+)%\s+([0-9.]+)x", log)
    assert m1 and m2 and m3
    assert abs(float(m1.group(2)) - 100 * e_plain) < 0.051 and abs(float(m2.group(2)) - 100 * e_ref) < 0.051
    assert abs(float(m2.group(3)) - c_ref) < 0.051 and abs(float(m3.group(3)) - c_fine) < 0.051
    put("sphere.log_table", [m1.group(0), m2.group(0), m3.group(0)], "", rel(VAL_LOG),
        "the printed table rows; the JSON-derived values above agree to the printed rounding")
    put("sphere.earlier_claims", {"user_notes": ["5\u20137x", "20\u201330x"],
                                  "last_video": ["20\u201340x", "4\u20137x cheaper"]},
        "superseded", "task notes / docs/media/f1_car_story.py",
        f"the log says: local block {c_ref:.1f}x the coarse grid per step, uniform 2x {c_fine:.1f}x, "
        f"so local is {c_fine / c_ref:.1f}x cheaper than uniform; use these")
    return e_plain, e_ref, c_ref, c_fine


def size30_numbers(S40, F):
    p = RUN30 / "summary.json"
    if p.exists():
        S = json.loads(p.read_text())
        ok = S.get("status") == "ok"
        e = {"status": "final" if ok else S.get("status"), "dims": S["dims"], "cells": S["cells"],
             "steps": S["steps_done"], "avg_from": S["avg_from"], "wall_s": S["wall_s"]}
        if ok:
            dcd = S["cd_mean"] / F["cd_m"] - 1
            dcl = S["cl_mean"] - F["cl_m"]
            e.update(cd=S["cd_mean"], cl=S["cl_mean"], parts_cl=S["parts_cl"], parts_cd=S["parts_cd"],
                     cd_vs_size40=dcd, cl_minus_size40=dcl, cl_rel_size40=S["cl_mean"] / F["cl_m"] - 1,
                     flow_throughs=S["steps_done"] * S["u0"] / S["info"]["L_cells"],
                     flow_throughs_avg=(S["steps_done"] - S["avg_from"]) * S["u0"] / S["info"]["L_cells"],
                     part_cl_minus_size40={k: S["parts_cl"][k] - F["pcl"][k] for k in F["pcl"]})
            h30 = np.load(RUN30 / "history.npz")
            a0, n30 = int(S["avg_from"]), len(h30["cl"])
            mid = (a0 + n30) // 2
            e["cl_halves"] = [float(h30["cl"][a0:mid].mean()), float(h30["cl"][mid:].mean())]
            e["cd_halves"] = [float(h30["cd"][a0:mid].mean()), float(h30["cd"][mid:].mean())]
            assert abs(float(h30["cl"][a0:].mean()) - S["cl_mean"]) < 1e-12
            put("size30", e, f"Cd {S['cd_mean']:.2f}, Cl {sgn(S['cl_mean'])} ({pct(dcd)} / {sgn(dcl)} vs Size 40)",
                rel(p), "summary.json of the Size-30 run (288x60x96), its own second-half window")
            fl30 = S["parts_cl"]["floor+diffuser"] / sum(v for v in S["parts_cl"].values() if v < 0)
            put("size30.floor_share", fl30, f"{100 * fl30:.0f}%", rel(p), "as floor_share_of_downforce, Size 30")
            put("size30.wings_net_cl", S["parts_cl"]["front_wing"] + S["parts_cl"]["rear_wing"],
                sgn(S["parts_cl"]["front_wing"] + S["parts_cl"]["rear_wing"]), rel(p), "as wings_net_cl, Size 30")
        else:
            put("size30", e, f"invalid: {S.get('status')}", rel(p), "summary.json status")
        return
    line = last_step_line(RUN30 / "run.log") if (RUN30 / "run.log").exists() else None
    args = running_cmdline("s30_re2750")
    target = None
    if args and "--steps" in args:
        target = int(args[args.index("--steps") + 1])
    done = int(re.match(r"step\s+(\d+)", line).group(1)) if line else 0
    sps = float(re.search(r"([0-9.]+) s/step", line).group(1)) if line else None
    eta = (target - done) * sps if (target and sps) else None
    put("size30", {"status": "pending", "last_logged_step": done, "target_steps": target,
                   "s_per_step": sps, "eta_s": eta, "running": bool(args)},
        "PENDING", rel(RUN30 / "run.log"),
        "summary.json not written yet; re-run this script when it appears. Instantaneous log values are "
        "not reported (the run's mean is over its second half)", status="pending")


def tracer_numbers():
    tj = json.loads((ASSETS / "tracers.json").read_text())
    sp = tj["speed_display_suggested"]
    lo, hi = float(sp["slow"]), float(sp["fast"])
    put("tracer_speed_range", [lo, hi], f"{lo:g}\u00d7 \u2026 {hi:g}\u00d7", rel(ASSETS / "tracers.json"),
        "speed_display_suggested slow/fast (|u| / U_inf at the colour map's ends; " + sp["rule"] + ")",
        display_lo=f"{lo:g}\u00d7", display_hi=f"{hi:g}\u00d7")
    put("tracer_trail_frames", tj["trail_frames"], f"{tj['trail_frames']}", rel(ASSETS / "tracers.json"), "trail length, frames")


def voxel_numbers():
    """The voxel-overlay still's numbers (fix N8 / V18): read from the asset files, not typed."""
    sc = json.loads((ASSETS / "scene.json").read_text())
    cm = json.loads((ASSETS / "car_meta.json").read_text())
    ck = json.loads((ASSETS / "checks.json").read_text())
    nvox = (ASSETS / "voxels_surface.f32").stat().st_size // 12
    nwall = (ASSETS / "wall_points.f32").stat().st_size // 12
    put("voxel.cell_mm", sc["cell_m"] * 1000, wd("voxel.cell_mm", sc["cell_m"] * 1000), "assets/scene.json", "cell_m * 1000")
    put("voxel.mesh_mm", cm["mesh_spacing_m"] * 1000, wd("voxel.mesh_mm", cm["mesh_spacing_m"] * 1000), "assets/car_meta.json",
        "mesh_spacing_m * 1000 (marching-cubes spacing of the smooth mesh)")
    put("voxel.surface_cells", nvox, f"{nvox:,}", "assets/voxels_surface.f32", "file size / 12 (whole car): solid cells with a fluid 6-neighbour")
    put("voxel.wall_points", nwall, f"{nwall:,}", "assets/wall_points.f32", "file size / 12 (whole car): Bouzidi wall points = the run's n_links")
    md = ck["voxels"]["abs_sdf_at_wall_points_mm"]["p50"]
    put("voxel.wall_point_median_mm", md, wd("voxel.wall_point_median_mm", md), "assets/checks.json voxels.abs_sdf_at_wall_points_mm.p50",
        "median |car_sdf| at the wall points: how far the solver's wall sits from the smooth surface",
        p99=ck["voxels"]["abs_sdf_at_wall_points_mm"]["p99"])


def rejected_numbers():
    out = {}
    p = RUNS / "s40_re5500" / "summary.json"
    if p.exists():
        S = json.loads(p.read_text())
        out["re5500"] = S["status"]
    ln = last_step_line(RUNS / "s40_re11000" / "run.log")
    um = re.search(r"\|u\|max/u0 ([0-9.]+)", ln)
    out["re11000"] = (RUNS / "LADDER_DONE").read_text().strip()
    out["re11000_last_umax_over_u0"] = float(um.group(1)) if um else None
    put("rejected_higher_re", out, "Re 5,500 and 11,000 rejected", rel(RUNS),
        "s40_re5500/summary.json status; LADDER_DONE; last |u|max/u0 in s40_re11000/run.log")


# ----------------------------------------------------------------------------- style (parsed)
def style_from_galaxy():
    cut = (GAL / "linkedin_cut.py").read_text()
    ann = (GAL / "annotate.py").read_text()
    mth = (GAL / "annotate_math.py").read_text()
    cfg = yaml.safe_load((GAL / "configs" / "linkedin_4x5_math.yaml").read_text())
    cfg1 = yaml.safe_load((GAL / "configs" / "linkedin_4x5.yaml").read_text())
    A = cfg["annotations"]

    def grab(pat, text, cast=float):
        m = re.search(pat, text)
        assert m, pat
        return cast(m.group(1))

    sup_scale = grab(r"SUP_SCALE, SUP_RISE = ([0-9.]+), [0-9.]+", ann)
    sup_rise = grab(r"SUP_SCALE, SUP_RISE = [0-9.]+, ([0-9.]+)", ann)
    lead = grab(r"lead = ([0-9.]+) \* size", ann)
    font_path = grab(r'FONT = "([^"]+)"', ann, str)
    assert font_path == str(FONT)
    stroke = grab(r"stroke_width=(\d+), stroke_fill=\(0, 0, 0, A\)\)\n        b = d\.textbbox", ann, int)
    stroke_sup = grab(r"stroke_width=(\d+), stroke_fill=\(0, 0, 0, A\)\)\n            b = d\.textbbox\(\(xs", ann, int)
    settle_dur = grab(r"e = ease\(\(fr - s0 - k \* 2\) / (\d+)\)", ann, int)
    settle_stagger = grab(r"e = ease\(\(fr - s0 - k \* (\d+)\) / \d+\)", ann, int)
    settle_dy = grab(r"a, dy = out_a, \(1 - e\) \* (\d+)", ann, int)
    reveal_dy = grab(r"a, dy = min\(e, out_a\), \(1 - e\) \* (\d+)", ann, int)
    out_fade = grab(r"out_a = ease\(\(s1 - fr\) / (\d+)\)", ann, int)
    pulse_amp = grab(r"sc = 1\.0 \+ ([0-9.]+) \* \(1\.0 - ease", ann)
    pulse_dur = grab(r"ease\(\(fr - op\[\"pulse_at\"\]\) / (\d+)\)", ann, int)
    track = grab(r"d\.rectangle\(\[x0, y, x1, y \+ h\], fill=\((\d+, \d+, \d+), a\)\)", ann, str)
    grey = grab(r"GREY = \((\d+, \d+, \d+)\)", ann, str)
    stagger_default = grab(r'stagger=(\d+), dur=\d+, pulse_at=None', ann, int)
    dur_default = grab(r'stagger=\d+, dur=(\d+), pulse_at=None', ann, int)
    bar_h = grab(r'"y": bar_y, "h": (\d+)', mth, int)
    h_lead = grab(r"self\.h_lead = ([0-9.]+)", cut)
    c_lead = grab(r"self\.c_lead = ([0-9.]+)", cut)
    tick_half = grab(r"d\.rectangle\(\[xt - (\d+), y - \d+, xt \+ \d+, y \+ h \+ \d+\]", ann, int)
    tick_over = grab(r"d\.rectangle\(\[xt - \d+, y - (\d+), xt \+ \d+, y \+ h \+ \d+\]", ann, int)
    clock_gap = grab(r"clock_base = bar_y - (\d+)", mth, int)
    ctx_gap = grab(r"bq = np\.array\(\[\(W - wq\) / 2, bc\[3\] \+ (\d+)", mth, int)
    M = int(A["margin"])
    bar_y = H - M - bar_h
    clock_base = bar_y - clock_gap
    OS = int(A["readout_px"])
    style = {
        "source": {"files": [str(GAL / "linkedin_cut.py"), str(GAL / "annotate.py"), str(GAL / "annotate_math.py"),
                             str(GAL / "overlay.py"), str(GAL / "configs" / "linkedin_4x5_math.yaml"),
                             str(GAL / "configs" / "linkedin_4x5.yaml")],
                   "note": "values parsed from those files by compute_numbers.py (regex/yaml), not retyped. "
                           "overlay.py is the galaxy's older non-LinkedIn overlay (multi-weight, scrims); the "
                           "LinkedIn cut does not use it, so only the Inter Bold / white / black-stroke look applies."},
        "canvas": {"width": W, "height": H, "fps": FPS, "frames": NFRAMES},
        "font": {"family": "Inter", "weight": "Bold", "file": str(FONT), "copy": f"fonts/{FONT.name} (relative to numbers/)",
                 "layout_engine": "raqm", "tabular_figures": "tnum (counters/readouts only; it also widens "
                 "punctuation in Inter)"},
        "colors": {"text": [255, 255, 255], "stroke": [0, 0, 0], "timeline_track": [int(c) for c in track.split(",")],
                   "timeline_fill": [255, 255, 255], "tick_unlit": [int(c) for c in grey.split(",")],
                   "background_galaxy": cfg["style"]["background"], "background_this_video": "#0d1117 (SparLab)"},
        "stroke": {"text_px": stroke, "superscript_px": stroke_sup, "panels": "none (no boxes, no scrims)"},
        "sizes_px": {"headline": int(A["headline_px"]), "title": int(A["result_px"]), "equation": int(A["equation_px"]),
                     "label": int(A["label_px"]), "clock": int(A["clock_px"]), "readout": OS,
                     "context": int(A["context_px"]), "bar_label_this_video": 32,
                     "bar_label_note": "32 px is this video's own choice (6 bar rows must fit the bottom band); the "
                                       "galaxy cut's smallest text is 38 px"},
        "superscript": {"scale": sup_scale, "rise": sup_rise, "markup": "word^{sup}"},
        "leading": {"block": lead, "galaxy_v1_headline": h_lead, "galaxy_v1_caption": c_lead,
                    "block_height": "(lines-1)*lead*size + ascent + 0.6*descent"},
        "layout": {"margin": M, "top": int(cfg["layout"]["top"]), "gap": int(cfg["layout"]["gap"]),
                   "safe_text_x": [M, W - M], "timeline_bar": {"x0": M, "x1": W - M, "y": bar_y, "h": bar_h},
                   "clock_baseline": clock_base,
                   "readout_rows_baselines": [clock_base - 2 * (OS + 8), clock_base - (OS + 8), clock_base],
                   "context_to_equation_gap": ctx_gap, "headline_top": M, "label_top": M + 4, "title_top": M + 10,
                   "endcard_title_top": M + 30, "endcard_sub_gap": 26,
                   "bands_this_video": {"top": [0, 330], "car": [330, 1000], "bottom": [1000, H - M]}},
        "animation": {
            "ease": "smoothstep x*x*(3-2x), x clipped to [0,1]",
            "galaxy_fade_frames": int(cfg["fade_frames"]),
            "card_fade_frames_this_video": 4,
            "card_rule_this_video": "full opacity from the beat's first frame; fade in over the previous beat's last "
                                    "4 frames; the outgoing card in the same region fades out over the 4 frames "
                                    "before that (sequential, never two cards overlapping in one place)",
            "fade_in_alpha": "a(f) = ease((f - (s - 5)) / 5) for f in [s-4, s-1]; 1 from s",
            "fade_out_alpha": "a(f) = ease((e + 5 - f) / 5) for f in [e+1, e+4]; 0 after",
            "settle": {"per_word_delay_frames": settle_stagger, "duration_frames": settle_dur, "rise_px": settle_dy,
                       "alpha": "1 from the first frame (only position moves)",
                       "formula": "e = ease((f - s0 - k*2)/14); dy = (1-e)*12"},
            "reveal": {"stagger_frames": stagger_default, "duration_frames": dur_default, "rise_px": reveal_dy,
                       "formula": "e = ease((f - s0 - k*stagger)/dur); alpha = min(e, out); dy = (1-e)*14",
                       "label_stagger_used": [2, 1, 0]},
            "static": {"formula": f"alpha = min(ease((f - s0 + 1)/6), ease((s1 - f)/{out_fade}))"},
            "out_fade_frames": out_fade,
            "lock_pulse": {"amplitude": pulse_amp, "duration_frames": pulse_dur,
                           "formula": "scale = 1 + 0.14*(1 - ease((f - lock)/9)) about the block centre"},
            "hero_headline": "frame 0 is the poster frame: draw the headline fully settled at frame 0 (no settle "
                             "offset); the galaxy 'settle' mode would leave words 12 px low at frame 0",
        },
        "timeline": {"height_px": bar_h, "track": "timeline_track", "fill": "white",
                     "ticks": {"w_px": 2 * tick_half, "overhang_px": tick_over}},
        "galaxy_v1_layout": cfg1["layout"],
    }
    return style


# ----------------------------------------------------------------------------- text tools
_D = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
_FONTS = {}


def font(size):
    if size not in _FONTS:
        _FONTS[size] = ImageFont.truetype(str(FONT), int(size), layout_engine=ImageFont.Layout.RAQM)
    return _FONTS[size]


_SEG = re.compile(r"\^\{([^}]*)\}")


def segments(line):
    """'f^{eq}(x)' -> [('f', False), ('eq', True), ('(x)', False)]"""
    out, pos = [], 0
    for m in _SEG.finditer(line):
        if m.start() > pos:
            out.append((line[pos:m.start()], False))
        out.append((m.group(1), True))
        pos = m.end()
    if pos < len(line):
        out.append((line[pos:], False))
    return out


def line_width(line, size, sup_scale, tnum=False):
    feats = ["tnum"] if tnum else None
    w = 0.0
    for txt, sup in segments(line):
        w += _D.textlength(txt, font=font(round(size * sup_scale) if sup else size), features=feats)
    return w


def measure(text, size, sup_scale=0.68, lead=1.18, tnum=False, stroke=3):
    f = font(size)
    asc, desc = f.getmetrics()
    lines = text.split("\n")
    w = max(line_width(l, size, sup_scale, tnum) for l in lines) + 2 * stroke
    h = (len(lines) - 1) * lead * size + asc + desc * 0.6 + 2 * stroke
    return float(w), float(h)


def draw_rich(d, x, base, line, size, sup_scale, sup_rise, stroke, stroke_sup, alpha=255, tnum=False):
    feats = ["tnum"] if tnum else None
    for txt, sup in segments(line):
        if sup:
            fs = font(round(size * sup_scale))
            d.text((x, base - sup_rise * size), txt, font=fs, fill=(255, 255, 255, alpha), anchor="ls",
                   features=feats, stroke_width=stroke_sup, stroke_fill=(0, 0, 0, alpha))
            x += _D.textlength(txt, font=fs, features=feats)
        else:
            f = font(size)
            d.text((x, base), txt, font=f, fill=(255, 255, 255, alpha), anchor="ls", features=feats,
                   stroke_width=stroke, stroke_fill=(0, 0, 0, alpha))
            x += _D.textlength(txt, font=f, features=feats)


def render_block(text, size, st, align="center", pad=8, tnum=False):
    sup_scale, sup_rise = st["superscript"]["scale"], st["superscript"]["rise"]
    lead = st["leading"]["block"]
    stroke, stroke_sup = st["stroke"]["text_px"], st["stroke"]["superscript_px"]
    f = font(size)
    asc, desc = f.getmetrics()
    lines = text.split("\n")
    widths = [line_width(l, size, sup_scale, tnum) for l in lines]
    Wb = int(math.ceil(max(widths))) + 2 * (pad + stroke)
    top_extra = int(math.ceil(max(0.0, sup_rise * size + font(round(size * sup_scale)).getmetrics()[0] - asc)))
    Hb = int(math.ceil((len(lines) - 1) * lead * size + asc + desc)) + 2 * (pad + stroke) + top_extra
    im = Image.new("RGBA", (Wb, Hb), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    bases = []
    for k, (l, w) in enumerate(zip(lines, widths)):
        x = pad + stroke + ((max(widths) - w) / 2 if align == "center" else 0.0)
        base = pad + stroke + top_extra + asc + k * lead * size
        bases.append(base)
        draw_rich(d, x, base, l, size, sup_scale, sup_rise, stroke, stroke_sup, tnum=tnum)
    bb = im.getbbox()
    return im, {"size_px": size, "lines": lines, "png_w": Wb, "png_h": Hb, "pad_px": pad,
                "baselines_px": [round(b, 2) for b in bases], "ink_bbox": list(bb) if bb else None}


# ----------------------------------------------------------------------------- text.json
# Frame plan (review fixes V1 V4 V5 V7 V9 V16 N13): one card per region at a time; every card >= 60 full frames.
#   top band   : B1 headline 0-81 | B2 90-171 | B3 180-261 | B4 270-411 | B5 420-543 | B6 552-611 | B7 620-681
#   bottom band: B2-B3 tracer legend 90-261, B3 method 180-261 | B4 readout 270-411 | B5 inset 420-479,
#                bars 488-547 | free 552-689 (the hero framing lets the car sit lower over the loop seam)
#   right column: Re tag 180-611 (B3-B6), Cp legend 420-543
FR = {
    "b1": {"fade_in": [686, 689], "full": [0, 81], "fade_out": [82, 85]},
    "b2": {"fade_in": [86, 89], "full": [90, 171], "fade_out": [172, 175]},
    "b3": {"fade_in": [176, 179], "full": [180, 261], "fade_out": [262, 265]},
    "b4": {"fade_in": [266, 269], "full": [270, 411], "fade_out": [412, 415]},
    "b5": {"fade_in": [416, 419], "full": [420, 543], "fade_out": [544, 547]},
    "b5_inset": {"fade_in": [416, 419], "full": [420, 479], "fade_out": [480, 483]},
    "b5_bars": {"fade_in": [484, 487], "full": [488, 547], "fade_out": [548, 551]},
    "b5_legend": {"fade_in": [416, 419], "full": [420, 543], "fade_out": [544, 547]},
    "b6": {"fade_in": [548, 551], "full": [552, 611], "fade_out": [612, 615]},
    "b7": {"fade_in": [616, 619], "full": [620, 681], "fade_out": [682, 685]},
    "re": {"fade_in": [176, 179], "full": [180, 611], "fade_out": [612, 615]},
    "legend": {"fade_in": [86, 89], "full": [90, 261], "fade_out": [262, 265]},
}
# Cp on the car (car.html): ramps in over CP_IN so it is fully on at B5's first frame, out over CP_OUT
CP_MIX = {"in": [408, 420], "out": [540, 552]}
# the underside inset and the bars block (bottom band, left); Cp legend (right column) -- shared with car.html
INSET_RECT = {"x": 64, "y": 1004, "w": 726, "h": 210}
BARS = {"label_x": 64, "zero_x": 520, "lift_px": 270, "header_top": 1004, "total_top": 1056, "sep_y": 1105,
        "row0_top": 1110, "row_pitch": 42, "bar_half_h": 8, "value_gap": 12}
# camera fit box for the car (car.html): normal = the middle band; around the loop seam (B7 -> B1, bottom band
# free) the box extends down so the hero car is larger and sits lower (fix V7).  Weight 1 on 'full' (wrapping),
# eased ramps either side.
CAR_BOX = {"normal": {"x0": 80, "x1": 1000, "y0": 362, "y1": 970},
           "hero": {"x0": 40, "x1": 1040, "y1": 1150, "zoom_relax": 0.30, "ramp_in": [580, 640], "full_from": 640, "full_to": 40, "ramp_out": [40, 110]}}
CP_LEGEND = {"bar_x": 818, "bar_w": 12, "y0": 1110, "y1": 1206, "word_x": 840, "word_px": 38}


def build_text(st, F, bars):
    d = {k: v["display"] for k, v in N.items()}
    sz = st["sizes_px"]
    M = st["layout"]["margin"]
    clock_base = st["layout"]["clock_baseline"]
    els = []

    def el(id_, beat, text, size, band, align, x, y, frames, keys=(), mode="static", tnum=False, note=None):
        w, h = measure(text, size, tnum=tnum)
        if align == "center":
            x = (W - w) / 2
        if align == "right":
            x = W - M - w
        keys = list(keys) + ([k for k in ct_keys(id_) if k not in keys] if id_ in COPY else [])
        e = {"id": id_, "beat": beat, "text": text, "size_px": size, "band": band, "align": align,
             "box": [round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1)], "frames": frames,
             "mode": mode, "tnum": tnum, "number_keys": keys}
        if note:
            e["note"] = note
        els.append(e)
        return e

    re_s = d["re"]
    # ---- B1 hero (static: frame 0 is the poster frame, fully settled)
    head = ct("b1.headline")
    verbatim = head.replace("\n", " ")
    el("b1.headline", "B1", head, sz["headline"], "top", "left", M, M, FR["b1"], mode="static",
       note="the user's headline verbatim, 3 lines (2 lines need 1,020 px even at 64 px > 952); no line ends on 'and' "
            "(fix V17). Fully settled at frame 0 (poster frame); fades in over 686-689 so the loop is seamless.")
    # ---- B2 setup (fix N2: no 'Mach 0.17' next to Re; fix V19/N10: state the air)
    e1 = el("b2.caption", "B2", ct("b2.caption"), sz["label"], "top", "left", M, M + 4, FR["b2"], mode="settle",
            keys=["re", "car_length", "road_speed"],
            note="the road moves at u0 (summary info.wheel_contact_speed_max / u0 = " + d["road_speed"] + "); the lattice "
                 f"Mach {d['mach_lattice']} is not shown (it would contradict Re {re_s} for real air)")
    t3 = ct("b2.compare", air_temp_c=f"{AIR_T_K - 273.15:.0f}")
    el("b2.compare", "B2", t3, sz["readout"], "top", "left", M, e1["box"][3] + 12, FR["b2"], mode="settle",
       keys=["real_f1.speeds_kmh", "real_f1.re_range", "air.nu"],
       note="assumptions: L = 5.5 m, air at 20 C and 1 atm (nu from Sutherland), 200 and 300 km/h; see numbers.json")
    el("b2.air_label", "B2", ct("b2.air_label"), sz["label"], "scene", "left", 0, 0, FR["b2"],
       note="in the scene, next to the 3D inflow arrow ahead of the nose; position by the renderer (not over the car)")
    # ---- B3 method (fix N11: say BGK form)
    ctx = ct("b3.context")
    ec = el("b3.context", "B3", ctx, sz["context"], "top", "center", 0, M + 4, FR["b3"], keys=["q_velocities"], mode="settle",
            note=f"the run itself uses {d['collision']} collision with a per-cell relaxation time (LES {d['les_model']}); "
                 "the equation is the textbook BGK form of the same update")
    eq_text = ct("b3.equation")
    eq_im, eq_meta = render_block(eq_text, sz["equation"], st)
    eq_y = ec["box"][3] + st["layout"]["context_to_equation_gap"]
    e = el("b3.equation", "B3", eq_text, sz["equation"], "top", "center", 0, eq_y, FR["b3"], mode="settle",
           note="drawn from equation.png (same layout); BGK form of the lattice Boltzmann update; settles as one block")
    e["png"] = "equation.png"
    e["png_meta"] = eq_meta
    e["png_xy"] = [round((W - eq_meta["png_w"]) / 2), round(eq_y - eq_meta["pad_px"])]
    meth = ct("b3.method")
    wm, hm = measure(meth, sz["label"])
    el("b3.method", "B3", meth, sz["label"], "bottom", "left", M, 1222 - hm - 20 - 12 - 30, FR["b3"], mode="settle",
       note="the storyboard line verbatim, 3 lines; bottom band (the top band holds the equation)")
    # ---- B4 readout
    el("b4.caption", "B4", ct("b4.caption"), sz["label"], "top", "left", M, M + 4, FR["b4"],
       keys=["cells", "steps", "wall_time", "cores"], mode="settle")
    # ---- B5 reveal (fixes PHYS-1/2/3, N1, N3, N4, N9, V2, V3, V4)
    et = el("b5.title", "B5", ct("b5.title"), sz["label"], "top", "left", M, M + 4, FR["b5"],
            mode="settle", keys=["ref.cp_ff_profile"],
            note="the colours are Cp relative to the tunnel's own static pressure at the same x (assets car_cp_local.f32)")
    c1 = el("b5.claim1", "B5", ct("b5.claim1"), sz["title"], "top", "left", M, et["box"][3] + 14, FR["b5"],
            mode="settle", keys=["claim.no_ground_effect_suction", "cp_local.floor_underside_median", "u.under_floor_s40"],
            note=N["claim.no_ground_effect_suction"]["how"])
    el("b5.claim2", "B5", ct("b5.claim2"), sz["label"], "top", "left", M, c1["box"][3] + 4, FR["b5"],
       mode="settle", keys=["claim.wings_no_net_downforce"], note=N["claim.wings_no_net_downforce"]["how"])
    el("b5.inset_label", "B5", ct("b5.inset_label"), sz["context"], "bottom", "right", 0, INSET_RECT["y"], FR["b5_inset"],
       note="label of the underside inset (camera below the hidden road, looking up), right of the inset")
    cl = CP_LEGEND
    w_high, w_low = ct("b5.cp_legend.high"), ct("b5.cp_legend.low")
    el("b5.cp_legend.high", "B5", w_high, cl["word_px"], "bottom", "left", cl["word_x"], cl["y0"] - 6, FR["b5_legend"],
       note="vertical colour bar at x %d: top = pressure (warm), bottom = suction (cool), middle = the surrounding air" % cl["bar_x"])
    wl, hl = measure(w_low, cl["word_px"])
    el("b5.cp_legend.low", "B5", w_low, cl["word_px"], "bottom", "left", cl["word_x"], cl["y1"] - hl + 8, FR["b5_legend"])
    # bars: no per-row numbers (reference-dependent, PHYS-1); the total (reference-independent) is printed
    B = BARS
    el("b5.bars_title", "B5", ct("b5.bars_title"), sz["context"], "bottom", "left", B["label_x"], B["header_top"], FR["b5_bars"])
    ax_down, ax_lift = ct("b5.bars_axis.down"), ct("b5.bars_axis.lift")
    wd, _ = measure(ax_down, 32)
    el("b5.bars_axis.down", "B5", ax_down, 32, "bottom", "left", B["zero_x"] - 10 - wd, B["header_top"] + 6, FR["b5_bars"])
    el("b5.bars_axis.lift", "B5", ax_lift, 32, "bottom", "left", B["zero_x"] + 10, B["header_top"] + 6, FR["b5_bars"])
    rows = []
    for k, bar in enumerate(bars):
        top = B["total_top"] if bar["key"] == "whole_car" else B["row0_top"] + (k - 1) * B["row_pitch"]
        el(f"b5.bar_label.{bar['key']}", "B5", bar["label"], sz["context"], "bottom", "left", B["label_x"], top, FR["b5_bars"],
           keys=[f"bar.{bar['key']}"])
        rows.append({**bar, "row_top_px": top})
    tot = next(r for r in rows if r["key"] == "whole_car")
    vt = ct("b5.bar_value.whole_car")
    wv, _ = measure(vt, sz["context"])
    el("b5.bar_value.whole_car", "B5", vt, sz["context"], "bottom", "left",
       B["zero_x"] - 2 * B["value_gap"] - wv, tot["row_top_px"], FR["b5_bars"], keys=["cl", "cl_word"], tnum=False,
       note="the only number in the bars: the run's total Cl (reference-independent), right-aligned in the label column")
    # ---- B6 validation (fix V5, N5: two lines, 'grid error', abs values)
    el("b6.check", "B6", ct("b6.check"), sz["label"], "top", "left", M, M + 4, FR["b6"], mode="settle",
       keys=["sphere.refine_factor", "sphere.err_coarse_abs", "sphere.err_local_abs", "sphere.cost_local"],
       note="errors vs the uniformly refined (2x) grid at Re 100 (validate_refinement.json); uniform refinement costs "
            f"{d['sphere.cost_uniform']} (in numbers.md / the post, not on screen)")
    # ---- B7 end card (bottom band)
    t_end1 = el("b7.end_title", "B7", ct("b7.end_title"), sz["title"], "top", "center", 0, M + 4, FR["b7"], mode="settle",
                note="storyboard string 'Aero \u00b7 a wind tunnel written from scratch' set as galaxy end_1/end_2; "
                     "top band so the car can sit low over the loop seam (V7)")
    el("b7.end_sub", "B7", ct("b7.end_sub"), sz["label"], "top", "center", 0,
       t_end1["box"][3] + st["layout"]["endcard_sub_gap"] - 12, FR["b7"], mode="settle")
    # ---- persistent + legends
    el("persist.re", "B3-B6", ct("persist.re"), sz["readout"], "bottom", "right", 0,
       clock_base - font(sz["readout"]).getmetrics()[0] - 3, FR["re"], keys=["re"], tnum=True,
       note="bottom-right, baseline on the clock row; from B3 (B2's caption already says Re 2,750), out before B7")
    sp = N["tracer_speed_range"]["value"]
    lg_text = ct("legend.tracers")
    el("legend.tracers", "B2-B3", lg_text, 32, "bottom", "left", M,
       clock_base - font(32).getmetrics()[0] - 3 - 34, FR["legend"],
       note="small, bottom-left; gradient bar under it with the end speeds (fix REN-2)")
    lw = line_width(lg_text, 32, 0.68)
    lg = next(e for e in els if e["id"] == "legend.tracers")
    tick_y = lg["box"][3] + 16
    el("legend.tracers.lo", "B2-B3", ct("legend.tracers.lo"), 28, "bottom", "left", M, tick_y, FR["legend"],
       keys=["tracer_speed_range"])
    t_hi = ct("legend.tracers.hi")
    whi, _ = measure(t_hi, 28)
    el("legend.tracers.hi", "B2-B3", t_hi, 28, "bottom", "left", M + lw - whi + 6, tick_y,
       FR["legend"], keys=["tracer_speed_range"])
    beats = {k: {"frames": list(v), "seconds": [v[0] / FPS, (v[1] + 1) / FPS]} for k, v in BEATS.items()}
    return {"canvas": [W, H], "fps": FPS, "frames": NFRAMES, "beats": beats,
            "headline_verbatim": verbatim, "elements": els,
            "cp_legend": {"words": [w_high, w_low], "layout": CP_LEGEND, "range": N["cp_local.range"]["value"],
                          "range_source": "assets/car_meta.json cp_local_range_suggested (not on screen)",
                          "frames": FR["b5_legend"]},
            "cp_mix": CP_MIX, "inset": {"rect": INSET_RECT, "frames": FR["b5_inset"]}, "car_box": CAR_BOX,
            "bars": rows, "bars_layout": BARS,
            "bars_axis": {"zero": "centre line", "left": "downforce (Cl < 0)", "right": "lift (Cl > 0)",
                          "scale_max_abs": max(abs(r["cl"]) for r in rows),
                          "reference": "re-referenced to the local far-field static pressure (numbers.json part_cl_local.*)",
                          "total": {"label": tot["label"], "cl": F["cl_m"], "display": d["cl"]}},
            "tracer_legend": {"lo": sp[0], "hi": sp[1], "neutral": 1.0},
            "end_card_full_string": ct("b7.end_title") + " \u00b7 " + ct("b7.end_sub"),
            "frame_plan": FR,
            "frame_rule": "fade_in/full/fade_out are inclusive frame ranges; alpha per style.json animation; "
                          "mode 'settle' = galaxy settle (alpha as the card, words rise 12 px with a 2-frame stagger "
                          "over 14 frames from 'full'[0])"}, eq_im


# ----------------------------------------------------------------------------- readout.json
def build_readout(F, st):
    cd, cl = F["cd"], F["cl"]
    n, a0 = F["n"], F["a0"]
    f0, f_count_end, f1 = 270, 340, 411          # fix V1: the count ends at 340; the result holds 341-411 (2.4 s)
    k_min = 100
    cs_cd = np.concatenate([[0.0], np.cumsum(cd)])
    cs_cl = np.concatenate([[0.0], np.cumsum(cl)])

    def est(k):                                    # mean over history[k//2 : k] = steps k//2+1 .. k
        lo = k // 2
        return (cs_cd[k] - cs_cd[lo]) / (k - lo), (cs_cl[k] - cs_cl[lo]) / (k - lo)

    e_cd, e_cl = est(n)
    assert abs(e_cd - F["cd_m"]) < 1e-12 and abs(e_cl - F["cl_m"]) < 1e-12
    pts = list(range(k_min, n + 1, 50))
    if pts[-1] != n:
        pts.append(n)
    spark_cl = [[k, round(float(est(k)[1]), 5)] for k in pts]
    spark_cd = [[k, round(float(est(k)[0]), 5)] for k in pts]
    blocks = [[(b + 1) * 100, round(float(cl[b * 100:(b + 1) * 100].mean()), 5)] for b in range(n // 100)]
    lo = math.floor(min(p[1] for p in spark_cl) * 10) / 10
    hi = math.ceil(max(p[1] for p in spark_cl) * 10) / 10
    frames = []
    for f in range(f0, f1 + 1):
        if f <= f_count_end:
            k = int(round(n * ease((f - f0) / (f_count_end - f0))))
            phase = "counting"
        else:
            k = n
            phase = "final"
        if k >= k_min:
            vcd, vcl = est(k)
            cd_t, cl_t = ct("b4.readout.cd", cd=f"{vcd:.2f}"), ct("b4.readout.cl", cl=sgn(vcl))
        else:
            vcd = vcl = None
            hid = ct("b4.readout.hidden")
            cd_t, cl_t = ct("b4.readout.cd", cd=hid), ct("b4.readout.cl", cl=hid)
        row = {"frame": f, "phase": phase, "step": k, "step_text": ct("b4.readout.step", step=f"{k:,}"),
               "cd": None if vcd is None else round(float(vcd), 6), "cl": None if vcl is None else round(float(vcl), 6),
               "cd_text": cd_t, "cl_text": cl_t, "spark_n": sum(1 for p in pts if p <= k),
               "progress": k / n, "pulse_at": f_count_end + 1 if phase == "final" else None}
        if phase == "final":
            row["cd_text"] = ct("b4.readout.cd", cd=N["cd"]["display"])
            row["cl_text"] = ct("b4.readout.cl_final", cl=N["cl"]["display"], cl_word=N["cl_word"]["display"])
            row["note_text"] = ct("b4.readout.note_final")
        else:
            row["note_text"] = ct("b4.readout.note_counting")      # fix N12: the counter is a replay
        row["line_text"] = ct("b4.readout.line", cd_text=row["cd_text"], cl_text=row["cl_text"])
        frames.append(row)
    ks = [r["step"] for r in frames]
    assert ks[0] == 0 and ks[f_count_end - f0] == n and all(b >= a for a, b in zip(ks, ks[1:]))
    fin = frames[-1]
    assert fin["cd_text"] == ct("b4.readout.cd", cd=N["cd"]["display"]) and N["cl"]["display"] in fin["cl_text"]
    # no jump into the final frames: the last counting frame shows the reported numbers
    assert frames[f_count_end - f0]["cd_text"] == ct("b4.readout.cd", cd=N["cd"]["display"])
    assert frames[f_count_end - f0]["cl_text"] == ct("b4.readout.cl", cl=N["cl"]["display"])
    sizes = st["sizes_px"]
    rows = st["layout"]["readout_rows_baselines"]
    return {
        "frames_range": [f0, f1], "count_frames": [f0, f_count_end], "final_frames": [f_count_end + 1, f1],
        "fade_in": [f0 - 4, f0 - 1], "fade_out": [f1 + 1, f1 + 4],
        "fade_note": f"frames {f0 - 4}-{f0 - 1} show frame {f0}'s state fading in; {f1 + 1}-{f1 + 4} show frame {f1}'s state fading out",
        "step_easing": f"step = round({n} * ease((f - {f0}) / {f_count_end - f0})), ease = smoothstep",
        "estimate_rule": ("Cd/Cl at step k = mean of history cd/cl over steps k//2+1 .. k (the second half of the "
                          "steps done so far): the same rule that gives the reported number (steps 6,001-12,000 of "
                          "12,000), so the counter lands exactly on Cd 1.95 / Cl +0.39 with no jump"),
        "window_note": f"values hidden ('\u2013') for k < {k_min}: the impulsive start (Cd {cd[0]:.0f} at step 1)",
        "source": rel(RUN / "history.npz"),
        "layout_suggestion": {"line_text": {"size_px": sizes["clock"], "x": st["layout"]["margin"],
                                            "baseline": st["layout"]["clock_baseline"] - sizes["clock"] - 22,
                                            "tnum": True},
                              "step_text": {"size_px": sizes["clock"], "x": st["layout"]["margin"],
                                            "baseline": st["layout"]["clock_baseline"], "tnum": True,
                                            "role": "the galaxy clock position"},
                              "note_text": {"size_px": sizes["readout"], "x": st["layout"]["margin"],
                                            "baseline": st["layout"]["clock_baseline"] - 2 * sizes["clock"] - 40,
                                            "role": "final frames only, on its own row above the Cd/Cl line"},
                              "timeline_bar": "progress = step / 12,000 (galaxy bar under the clock)",
                              "sparkline_box": [700, 1040, W - st["layout"]["margin"], 1190]},
        "sparkline": {"series": "cl", "rule": "same running estimate as the number", "points": spark_cl,
                      "y_range": [lo, hi], "zero_line": True, "final_value": F["cl_m"],
                      "reveal": "draw points[:spark_n] of the current frame"},
        "sparkline_cd": {"points": spark_cd},
        "sparkline_raw_blocks_cl": {"points": blocks, "note": "100-step block means of the raw Cl, for reference"},
        "frames": frames,
    }


# ----------------------------------------------------------------------------- checks
def check_layout(text, st):
    M = st["layout"]["margin"]
    bands = st["layout"]["bands_this_video"]
    res = []
    for e in text["elements"]:
        x0, y0, x1, y1 = e["box"]
        if e["band"] == "scene" or (e["box"][0] == 0 and e["box"][1] == 0):
            ok_w = (x1 - x0) <= W - 2 * M
            res.append((e["id"], ok_w, f"w {x1 - x0:.0f} (position by renderer)"))
            continue
        ok = x0 >= M - 0.5 and x1 <= W - M + 0.5
        if e["band"] == "top":
            ok &= y1 <= bands["top"][1]
        if e["band"] == "bottom":
            ok &= y0 >= bands["bottom"][0] and y1 <= bands["bottom"][1]
        res.append((e["id"], bool(ok), f"box {[round(v) for v in e['box']]}"))
    # timing: every card fully visible >= 2 s
    for e in text["elements"]:
        a, b = e["frames"]["full"]
        res.append((e["id"] + " full>=2s", (b - a + 1) >= 60, f"full {a}-{b} = {(b - a + 1) / FPS:.2f} s"))
    # no two elements of the same band overlap on screen while both are visible
    def vis(e):
        fr = e["frames"]
        s = set(range(fr["fade_in"][0], fr["fade_out"][1] + 1)) if fr["fade_in"][0] <= fr["fade_out"][1] else set()
        if fr["fade_in"][0] > fr["fade_out"][1]:                 # wraps the loop (headline)
            s = set(range(fr["fade_in"][0], NFRAMES)) | set(range(0, fr["fade_out"][1] + 1))
        return s
    pos = [e for e in text["elements"] if not (e["box"][0] == 0 and e["box"][1] == 0) and e["band"] != "scene"]
    bad = []
    for i, a in enumerate(pos):
        for b in pos[i + 1:]:
            ax0, ay0, ax1, ay1 = a["box"]
            bx0, by0, bx1, by1 = b["box"]
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1 and (vis(a) & vis(b)):
                if a["id"].startswith("b5.bar_") and b["id"].startswith("b5.bar_"):
                    continue                                      # label/value pairs share a row by design
                bad.append(f"{a['id']} x {b['id']}")
    res.append(("no same-place overlap", not bad, "; ".join(bad) if bad else "none"))
    return res


def check_readout(readout, text, st):
    """Widest readout strings vs the persistent Re label, the sparkline box and the bottom band."""
    L = readout["layout_suggestion"]
    M = st["layout"]["margin"]
    re_box = next(e["box"] for e in text["elements"] if e["id"] == "persist.re")
    boxes = {}
    for key in ("line_text", "step_text", "note_text"):
        spec = L[key]
        size = spec["size_px"]
        asc, desc = font(size).getmetrics()
        wmax = max(line_width(r[key], size, 0.68, spec.get("tnum", False)) for r in readout["frames"]) + 6
        boxes[key] = [spec["x"] - 3, spec["baseline"] - asc - 3, spec["x"] + wmax, spec["baseline"] + desc + 3]
    boxes["sparkline"] = list(L["sparkline_box"])
    res = []
    keys = list(boxes)
    for i, a in enumerate(keys):
        A = boxes[a]
        hit_re = A[0] < re_box[2] and re_box[0] < A[2] and A[1] < re_box[3] and re_box[1] < A[3]
        res.append((f"readout.{a} clear of persist.re", not hit_re, f"box {[round(v) for v in A]}"))
        res.append((f"readout.{a} in bottom band", A[1] >= 1000 and A[3] <= H - M + 4 and A[2] <= W - M + 1,
                    f"box {[round(v) for v in A]}"))
        for b in keys[i + 1:]:
            B = boxes[b]
            ov = A[0] < B[2] and B[0] < A[2] and A[1] < B[3] and B[1] < A[3]
            res.append((f"readout.{a} x {b}", not ov, f"{[round(v) for v in A]} / {[round(v) for v in B]}"))
    return res


def alpha_at(e, f):
    fr = e["frames"]
    (a, b), (s, t), (c, d) = fr["fade_in"], fr["full"], fr["fade_out"]
    if s <= f <= t:
        return 1.0
    if a <= f <= b:
        return ease((f - (s - 5 if s > 0 else NFRAMES - 5)) / 5)
    if c <= f <= d:
        return ease((t + 5 - f) / 5)
    return 0.0


def draw_element(im, d, e, a, eq_im):
    if a <= 0.003 or (e["box"][0] == 0 and e["box"][1] == 0):
        return
    A = int(round(255 * a))
    if e["id"] == "b3.equation":
        layer = eq_im.copy()
        layer.putalpha(layer.getchannel("A").point(lambda v: v * A // 255))
        im.alpha_composite(layer, tuple(e["png_xy"]))
        return
    x0, y0 = e["box"][0] + 3, e["box"][1] + 3
    f = font(e["size_px"])
    asc = f.getmetrics()[0]
    for k, l in enumerate(e["text"].split("\n")):
        wl = line_width(l, e["size_px"], 0.68, e["tnum"])
        xx = x0 + ((e["box"][2] - e["box"][0] - 6 - wl) / 2 if e["align"] == "center" else 0)
        draw_rich(d, xx, y0 + asc + k * 1.18 * e["size_px"], l, e["size_px"], 0.68, 0.40, 3, 2, alpha=A, tnum=e["tnum"])


def preview(text, eq_im, st, path, readout=None):
    """Contact sheet: one frame per beat (all text at its real alpha), 1/2 scale, bands shaded."""
    picks = [0, 84, 130, 220, 330, 410, 500, 570, 640, 688]
    tiles = []
    for f in picks:
        im = Image.new("RGBA", (W, H), (13, 17, 23, 255))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 330, W, 1000], fill=(40, 46, 56, 255))
        d.text((W // 2, 660), f"frame {f}", font=font(60), fill=(90, 98, 110, 255), anchor="mm")
        for e in text["elements"]:
            draw_element(im, d, e, alpha_at(e, f), eq_im)
        if readout and 270 <= f <= 419:
            r = readout["frames"][f - 270]
            L = readout["layout_suggestion"]
            draw_rich(d, L["line_text"]["x"], L["line_text"]["baseline"], r["line_text"], L["line_text"]["size_px"],
                      0.68, 0.4, 3, 2, tnum=True)
            draw_rich(d, L["step_text"]["x"], L["step_text"]["baseline"], r["step_text"], L["step_text"]["size_px"],
                      0.68, 0.4, 3, 2, tnum=True)
            if r["note_text"]:
                draw_rich(d, L["note_text"]["x"], L["note_text"]["baseline"], r["note_text"], L["note_text"]["size_px"],
                          0.68, 0.4, 3, 2)
            tb = st["layout"]["timeline_bar"]
            d.rectangle([tb["x0"], tb["y"], tb["x1"], tb["y"] + tb["h"]], fill=tuple(st["colors"]["timeline_track"]) + (255,))
            d.rectangle([tb["x0"], tb["y"], tb["x0"] + (tb["x1"] - tb["x0"]) * r["progress"], tb["y"] + tb["h"]],
                        fill=(255, 255, 255, 255))
            bx = L["sparkline_box"]
            sp = readout["sparkline"]
            lo, hi = sp["y_range"]
            pts = sp["points"][:r["spark_n"]]
            X = lambda k: bx[0] + (bx[2] - bx[0]) * k / sp["points"][-1][0]
            Y = lambda v: bx[3] - (bx[3] - bx[1]) * (v - lo) / (hi - lo)
            d.line([(bx[0], Y(0)), (bx[2], Y(0))], fill=(110, 110, 110, 255), width=1)
            if len(pts) > 1:
                d.line([(X(k), Y(v)) for k, v in pts], fill=(255, 255, 255, 255), width=3)
        tiles.append(im.convert("RGB").resize((W // 2, H // 2), Image.LANCZOS))
    cols = 5
    sheet = Image.new("RGB", (cols * W // 2, ((len(tiles) + cols - 1) // cols) * H // 2), (0, 0, 0))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * W // 2, (i // cols) * H // 2))
    sheet.save(path)


# ----------------------------------------------------------------------------- markdown
def size30_md():
    e = N["size30"]
    v = e["value"]
    if v.get("status") != "final":
        return [f"- {e['display']}: " + json.dumps(v)]
    return [f"- {e['display']}",
            f"- Cd {v['cd']:.3f}, Cl {sgn(v['cl'], 3)} over steps {v['avg_from']:,}-{v['steps']:,} "
            f"({v['wall_s'] / 60:.0f} min wall); Size 40: Cd {N['cd']['display3']}, Cl {N['cl']['display3']}",
            f"- Floor share {N['size30.floor_share']['display']} (Size 40: {N['floor_share_of_downforce']['display']}), "
            f"wings net {N['size30.wings_net_cl']['display']} (Size 40: {N['wings_net_cl']['display']})",
            "- Part Cl: " + ", ".join(f"{k} {sgn(x, 3)} ({sgn(v['part_cl_minus_size40'][k], 3)} vs Size 40)"
                                      for k, x in sorted(v["parts_cl"].items(), key=lambda t: t[1])),
            f"- Same simulated time: {v['flow_throughs']:.1f} car lengths of air ({v['flow_throughs_avg']:.1f} averaged); "
            f"Size-30 halves Cl {sgn(v['cl_halves'][0], 3)} / {sgn(v['cl_halves'][1], 3)}, "
            f"Cd {v['cd_halves'][0]:.3f} / {v['cd_halves'][1]:.3f}",
            f"- Reading: Cd agrees to {pct(v['cd_vs_size40'])}; Cl differs by {sgn(v['cl_minus_size40'], 2)} "
            f"({pct(v['cl_rel_size40'], 0)}), mostly the front wing and the body; the lift sign, 'the wings make no net "
            "downforce' and 'no ground-effect suction' hold on both grids, the exact Cl does not"]


def write_md(text, readout, st, dest=HERE):
    d = lambda k: N[k]["display"]
    on_screen = []
    for e in text["elements"]:
        for k in e["number_keys"]:
            on_screen.append((e["id"], k))
    rej = N["rejected_higher_re"]["value"]
    bars = text["bars"]
    lines = ["# Aero F1 video: numbers (draft)", "",
             "Generated by `compute_numbers.py` (re-runnable). Every value below is read or computed from the files "
             "named; nothing is typed by hand except the stated assumptions for the real-car comparison.", "",
             "## The run", "",
             f"- Grid {d('grid')} = {N['cells']['display_exact']} cells ({d('cells')}), 1 cell = {d('cell_size')}, "
             f"car length {d('car_length')} = {N['car_length']['cells']}",
             f"- {d('lattice')}, {d('collision')} collision, LES `{d('les_model')}`, {d('bouzidi')} on the car, "
             f"rolling road and rotating wheels (contact patch at {d('road_speed')})",
             f"- Re {d('re')} on the car length; u0 = {d('u0_lattice')} lattice units = lattice Mach {d('mach_lattice')} "
             "(not on screen: real air at that Mach past a 5.5 m car would be Re ~21.7 million)",
             f"- {d('steps')} steps (air passes the car {d('flow_throughs')} times), averaged over steps "
             f"{d('avg_window')} ({d('flow_throughs_avg')} car lengths)",
             f"- Wall time {N['wall_time']['display_seconds']} = {d('wall_time')} minutes, {d('s_per_step')} per step, "
             f"{d('mlups')}",
             f"- Hardware: {d('cores')} CPU cores, as the run recorded (summary.host). The CPU model was not recorded; the "
             f"current VM reports {d('cpu_model')}, probably the same VM type (the run finished before this VM booted).",
             f"- Upstream noise at the end {d('upstream_noise_final')} (limit 3%)",
             f"- Higher Re was tried and rejected: Re 5,500 ({rej.get('re5500')}) and Re 11,000 ({rej.get('re11000')}; "
             f"last |u|max/u0 {rej.get('re11000_last_umax_over_u0')}): numerical noise in the incoming air.", "",
             "## Forces (steps " + d("avg_window") + ")", "",
             f"- Cd {d('cd')} ({N['cd']['display3']}, {d('cd_ci95')} 95%), Cl {d('cl')} ({N['cl']['display3']}, "
             f"{d('cl_ci95')} 95%): **{d('cl_word')}**",
             f"- Halves: Cl {d('cl_halves')}, Cd {d('cd_halves')}",
             "", "### Per-part split: two pressure references", "",
             "The solver's per-part forces (summary.json `parts_cl`) measure pressure against the inlet plane (x index 1, "
             "`solver3d._rho_inf`). The tunnel is confined (4 m slip ceiling, 6.4 m periodic span, 5.7% blockage) and its "
             f"static pressure falls along x: far-field Cp vs the inlet = {d('ref.cp_ff_profile')} (nose / mid-car / tail; "
             f"{FF_DEFS['corner'][0]}). The parts are open surfaces (the floor's top is partly covered by the body: "
             f"wetted (n dA)_y: {d('ref.net_up_area_m2')}), so that ambient suction alone puts "
             f"{d('ref.ambient_share')} into the solver's values. Re-referenced to the local far-field static "
             "pressure (what a part would feel on an open road), each part's Cl changes by (1/A_ref) * sum of "
             "Cp_ff(x) (n dA)_y over its wetted mesh faces. The whole car is a closed surface, so its total does not "
             f"change except for the flat tyre-road contact caps (no fluid; share {N['ref.sum_local']['contact_cap_share']:+.3f}).",
             "", "| part | solver (inlet ref) | local far field (primary) | range, 5 far-field definitions (Size 40) | Size 30, 5 definitions |",
             "|---|---|---|---|---|"]
    for nm in sorted(F_NAMES, key=lambda k: N["part_cl." + k]["value"]):
        e = N["part_cl_local." + nm]
        r30 = e.get("range_all_defs_s30")
        lines.append(f"| {nm} | {N['part_cl.' + nm]['display3']} | {sgn(e['value'], 3)} | {sgn(e['range_all_defs_s40'][0], 3)} .. "
                     f"{sgn(e['range_all_defs_s40'][1], 3)} | " + (f"{sgn(r30[0], 3)} .. {sgn(r30[1], 3)}" if r30 else "n/a") + " |")
    lines += ["", "On-screen bars (no per-row numbers; lengths only, plus the whole car's printed total):", "",
              "| bar | local ref (drawn) | solver, inlet ref | Size 40 range | Size 30 range |", "|---|---|---|---|---|"]
    for b in bars:
        lines.append(f"| {b['label']} | {sgn(b['cl'], 3)} | {sgn(b['solver_inlet_ref'], 3)} | {sgn(b['range_s40'][0], 3)} .. "
                     f"{sgn(b['range_s40'][1], 3)} | " + (f"{sgn(b['range_s30'][0], 3)} .. {sgn(b['range_s30'][1], 3)}" if b['range_s30'] else "n/a") + " |")
    lines += ["",
              f"- What survives every reference and both grids: the car lifts; the wings make no net downforce "
              f"({N['claim.wings_no_net_downforce']['how'].split('(')[1].rstrip(')')}); the body and the wheels lift; "
              "the floor's underside is in no more suction than the top of the car "
              f"({N['claim.no_ground_effect_suction']['how']}).",
              f"- What does not: the floor's size ({d('floor_share_of_downforce')} of the downforce with the inlet reference, "
              f"but {sgn(max(N['part_cl_local.floor+diffuser']['range_all_defs_s40'][1], N['part_cl_local.floor+diffuser']['range_all_defs_s30'][1]))} to "
              f"{sgn(min(N['part_cl_local.floor+diffuser']['range_all_defs_s40'][0], N['part_cl_local.floor+diffuser']['range_all_defs_s30'][0]))} "
              "against the local far field on the two grids, comparable to the suspension and the rear wing), the body's "
              f"{d('part_cl.body')} as the main source of lift, and the 2nd decimal of every part. Not shown on screen: "
              f"'{d('floor_share_of_downforce')}', 'wings net {d('wings_net_cl')}'.",
              "- Wheels (+ suspension): the wheels' lift hangs on the tyre-road contact wedge (|Cp| up to 17 over 1-3 cells): "
              f"integrating the surface Cp gives {d('ref.wheels_surface_integral')} without / with the contact patches, against "
              f"the solver's {d('part_cl.wheels')}. The bar is drawn; no claim rests on it.",
              f"- Wings: front {N['part_cl.front_wing']['display3']} (lift), rear {N['part_cl.rear_wing']['display3']}; "
              f"wing chord Re: front {d('chord_re.front_wing')}, rear main {d('chord_re.rear_main')}, flap "
              f"{d('chord_re.rear_flap')} (chord {N['chord_re.front_wing']['chord_cells']}, "
              f"{N['chord_re.rear_main']['chord_cells']}, {N['chord_re.rear_flap']['chord_cells']} cells; "
              f"about {N['chord_re.front_wing']['thickness_cells']} cells thick). The front wing's lift triples from Size 40 "
              "to Size 30, so it is limited by the grid; the video does not say whether by grid or by Re.",
              f"- Wheels make {d('wheels_share_of_drag')} of the drag",
              "", "## Surface pressure (mean field)", "",
              f"- Near-wall Cp (inlet ref) 1st/99th percentile {d('cp.near_wall_p01_p99')}; extremes {d('cp.near_wall_extremes')} at "
              "the tyre-road contact (a numerical feature of the wedge)",
              f"- The colours on the car are `assets/car_cp_local.f32`: Cp minus the local far-field Cp_ff(x), the tyre wedge "
              f"faded out; range {d('cp_local.range')} (not on screen; legend words only: pressure / suction).",
              f"- Floor underside median {d('cp_local.floor_underside_median')} vs the local far field (exposed floor top "
              f"{sgn(N['cp_local.floor_underside_median']['floor_top'])}, body top {sgn(N['cp_local.floor_underside_median']['body_up'])}); "
              f"vs the inlet: {sgn(N['cp_local.floor_underside_median']['inlet_ref']['floor_underside'])} / "
              f"{sgn(N['cp_local.floor_underside_median']['inlet_ref']['floor_top'])} / "
              f"{sgn(N['cp_local.floor_underside_median']['inlet_ref']['body_up'])}.",
              f"- Under the floor (fluid nodes between road and floor, median {N['u.under_floor_s40']['median_gap_cells']:.0f} cells tall): "
              f"mean speed {N['u.under_floor_s40']['value']:.2f} u0 (Size 30: {N['u.under_floor_s40']['size30']:.2f}), mean Cp (inlet) "
              f"{d('cp.under_floor_mean')}: slow air, no venturi.",
              "", "## Comparison with a real car (assumptions stated)", "",
              f"- Air at 20 C, 1 atm: nu = {d('air.nu')} (Sutherland), sound speed {d('air.sound_speed')}",
              f"- 5.5 m car at 200 km/h: Re {d('real_f1.re_200kmh')} ({N['real_f1.re_200kmh']['ratio_to_run']}); "
              f"at 300 km/h: Re {d('real_f1.re_300kmh')} ({N['real_f1.re_300kmh']['ratio_to_run']})",
              f"- Re {d('re')} would be that car at {d('run_re_as_real_speed')} (not on screen)",
              "", "## Sphere check (validate_refinement.json / .log)", "",
              f"- Re {d('sphere.re')}: coarse {d('sphere.err_coarse')}, local {d('sphere.refine_factor')} block {d('sphere.err_local')} vs the "
              f"uniform {d('sphere.refine_factor')} grid (Cd {d('sphere.cd_fine')}); on screen as 'grid error {d('sphere.err_coarse_abs')} -> "
              f"{d('sphere.err_local_abs')}'",
              f"- Cost per tunnel step vs coarse: local {d('sphere.cost_local')}, uniform {N['sphere.cost_uniform']['display1']} "
              f"({d('sphere.cost_uniform')}, for the post); local is {d('sphere.local_vs_uniform')} cheaper than uniform",
              "- 'grid error' = difference from the uniformly refined grid, not from the true sphere drag: all three grids give "
              "Cd 1.28-1.36, about 18-25% above the unconfined Re-100 value (~1.09), plausibly the 14/48 tunnel blockage.",
              "- The check ran on 2026-12-21 with plain bounce-back and no LES (the multiblock solver refuses Bouzidi); it tests the "
              "refinement, not the car run's boundary or turbulence model. The car run itself is a uniform grid.",
              "", "## Second grid (Size 30, 288 x 60 x 96)", ""] + size30_md() + [
              "", "## Wording notes (for review)", "",
              f"- The equation is the textbook BGK form (the context line says so); the run uses {d('collision')} collision with a "
              f"local Smagorinsky relaxation time ({d('les_model')}), i.e. tau varies per cell.",
              f"- B2 no longer shows 'Mach {d('mach_lattice')}' (lattice Mach; real air at that Mach is "
              f"{d('lattice_mach_as_real_speed')}, which would contradict Re {d('re')}).",
              f"- B5 claims: '{ct('b5.claim1')}' (underside no lower than the top, both references) and '{ct('b5.claim2')}' "
              "(both grids, every reference). '82%' and 'wings net +0.02' were dropped (reference / grid dependent).",
              "- Cl " + d("cl") + " is not grid-converged (Size 30: +0.49); the claims hold on both grids, the second decimal does not."
              if N["size30"]["value"].get("status") == "final" else "- Size-30 check pending.",
              "- B4's counter replays the force history (running mean of steps k/2..k) over a time-averaged flow; the note line "
              f"says '{ct('b4.readout.note_counting')}' while it counts.",
              "", "## On-screen numbers", "", "| element | key | shown | source | how |", "|---|---|---|---|---|"]
    for eid, k in on_screen:
        lines.append(f"| {eid} | {k} | {N[k]['display']} | {N[k]['source']} | {N[k]['how']} |")
    lines += [f"| b4 readout | cd, cl, steps | per frame | {readout['source']} | {readout['estimate_rule']} |",
              f"| b4 readout note (final frames) | avg_window | mean of steps {d('avg_window')} | {N['avg_window']['source']} | {N['avg_window']['how']} |",
              f"| b5 bars (lengths) | bar.* | no numbers | {N['bar.floor']['source']} | {N['bar.floor']['how']} (local reference) |",
              f"| voxel still | voxel.cell_mm | {d('voxel.cell_mm')} | {N['voxel.cell_mm']['source']} | {N['voxel.cell_mm']['how']} |",
              f"| voxel still | voxel.mesh_mm | {d('voxel.mesh_mm')} | {N['voxel.mesh_mm']['source']} | {N['voxel.mesh_mm']['how']} |",
              f"| voxel still | voxel.surface_cells | {d('voxel.surface_cells')} | {N['voxel.surface_cells']['source']} | {N['voxel.surface_cells']['how']} |",
              f"| voxel still | voxel.wall_points | {d('voxel.wall_points')} | {N['voxel.wall_points']['source']} | {N['voxel.wall_points']['how']} |",
              f"| voxel still | voxel.wall_point_median_mm | {d('voxel.wall_point_median_mm')} | {N['voxel.wall_point_median_mm']['source']} | {N['voxel.wall_point_median_mm']['how']} |",
              ""]
    (dest / "numbers.md").write_text("\n".join(lines))

    hl = ["# Headline options (each supported by numbers.json)", "",
          "None claims downforce for the whole car (it lifts: Cl " + d("cl") + ") or a match to a real F1 car.", "",
          f"1. **{text['headline_verbatim']}** (the user's; used on screen)",
          f"   - claims nothing numeric.",
          f"2. **I wrote a wind tunnel from scratch: {d('cells')} cells, {d('steps')} steps, {d('wall_time')} minutes "
          f"on {d('cores')} CPU cores.**",
          "   - cells, steps, wall_time, cores (summary.json).",
          f"3. **My F1 car lifts at Re {d('re')}: no ground-effect suction, and its wings make no net downforce.**",
          "   - cl, re, claim.no_ground_effect_suction, claim.wings_no_net_downforce (both grids, both pressure references).",
          ""]
    (dest / "headlines.md").write_text("\n".join(hl))


# ----------------------------------------------------------------------------- copy status
def write_copy_status(text, readout, path):
    """../edit/copy_status.md: every copy.json entry with what it shows NOW (filled text, layer, frames,
    size, the values its placeholders have).  Regenerated on every run, so it cannot go stale; copy.json
    itself holds only the words and stable comments."""
    vals = copytext.number_values(N)
    els = {e["id"]: e for e in text["elements"]}
    ro = readout["layout_suggestion"]

    def frames_of(fr):
        a, b = fr["fade_in"][0], fr["fade_out"][1]
        span = f"{a}-{b}" if a <= b else f"0-{b} and {a}-{NFRAMES - 1}"     # fades in at the end, before the loop
        return f"{span} (fully on {fr['full'][0]}-{fr['full'][1]})"

    ro_fr = {"fade_in": readout["fade_in"], "full": readout["frames_range"], "fade_out": readout["fade_out"]}
    rows = []
    for k, e in COPY.items():
        filled, shown = "", ""
        try:
            filled = copytext.text(COPY, k, vals, **({"air_temp_c": f"{AIR_T_K - 273.15:.0f}"} if k == "b2.compare" else {}))
        except (KeyError, TypeError):
            filled = "(filled per frame: " + ", ".join(copytext.placeholders(copytext.raw(COPY, k))) + ")"
        el = els.get(k)
        if el is not None:
            shown = f"frames {frames_of(el['frames'])}, {el['size_px']} px"
        elif k.startswith("b4.readout."):
            shown = f"frames {frames_of(ro_fr)}, {ro['line_text']['size_px']} px (line, step), {ro['note_text']['size_px']} px (note)"
        elif k.startswith("b5.bar_label."):
            shown = f"frames {frames_of(els['b5.bar_label.whole_car']['frames'])}"
        used = [p for p in copytext.placeholders(copytext.raw(COPY, k)) if p in vals]
        vnow = ", ".join(f"{{{p}}} = '{vals[p]}'" for p in used)
        rows.append(f"| `{k}` | {e.get('layer', '')} | {shown} | {filled.replace(chr(10), ' / ')} | {vnow} |")
    lines = ["# copy.json: what each entry shows now", "",
             "Generated by `numbers/compute_numbers.py` on every run (do not edit; edit `copy.json`). Frames are video",
             "frames (fade in to fade out); sizes are the font size in px. Entries without frames are drawn elsewhere",
             "(the sparkline label by render/compose.py, `unit.*` / `word.*` inside other entries' values, `voxel.*`",
             "on the voxel still).", "",
             "| entry | layer | on screen | text now | values now |", "|---|---|---|---|---|"] + rows + [""]
    path.write_text("\n".join(lines))


# ----------------------------------------------------------------------------- main
def numbers_for_wording():
    """--wording-only: every computed value as numbers.json holds it; the force history is re-read for the
    B4 readout (its put()s are discarded), the bar rows come from numbers.json bar.*, and the word-carrying
    displays (WORD_DISPLAYS) and bar labels are refilled from copy.json."""
    saved = json.loads((HERE / "numbers.json").read_text())
    S = json.loads((RUN / "summary.json").read_text())
    F = force_numbers(S)
    N.clear()
    N.update(saved)
    for k in WORD_DISPLAYS:
        if k in N:
            N[k]["display"] = wd(k, N[k]["value"])
    bars = []
    for key, members in BAR_GROUPS:
        e = N[f"bar.{key}"]
        e["label"] = ct(f"b5.bar_label.{key}")
        bars.append({"key": key, "label": e["label"], "cl": e["value"], "members": e["members"],
                     "solver_inlet_ref": e["solver_inlet_ref"], "range_s40": e["range_s40_all_defs"],
                     "range_s30": e["range_s30_all_defs"]})
    return F, bars


def main():
    wording_only = "--wording-only" in sys.argv
    if not FONT.is_file():
        raise SystemExit(f"font not found: {FONT} (Inter Bold; Debian/Ubuntu package fonts-inter)")
    if wording_only:
        F, bars = numbers_for_wording()
        st = json.loads((HERE / "style.json").read_text())
    else:
        S, consts = run_numbers()
        F = force_numbers(S)
        cell_m = float(consts["CAR_LENGTH_M"]) / float(S["info"]["L_cells"])
        nu_air = real_car_numbers(float(S["re_L"]), float(consts["CAR_LENGTH_M"]), N["mach_lattice"]["value"])
        wing_numbers(float(S["re_L"]), float(consts["CAR_LENGTH_M"]), cell_m, nu_air)
        cp_numbers(S)
        sphere_numbers()
        size30_numbers(S, F)
        rejected_numbers()
        _, bars = part_reference_numbers(F)
        tracer_numbers()
        voxel_numbers()
        st = style_from_galaxy()
        (HERE / "fonts").mkdir(exist_ok=True)
        if FONT.resolve() != (HERE / "fonts" / FONT.name).resolve():
            shutil.copy2(FONT, HERE / "fonts" / FONT.name)
    text, eq_im = build_text(st, F, bars)
    readout = build_readout(F, st)
    checks = check_layout(text, st) + check_readout(readout, text, st)
    (HERE / "check").mkdir(exist_ok=True)
    preview(text, eq_im, st, HERE / "check" / "text_preview.png", readout)
    text["layout_checks"] = [{"id": i, "ok": ok, "detail": dt} for i, ok, dt in checks]
    fails = [c for c in checks if not c[1]]
    force = "--force" in sys.argv
    # a failing layout is not written over the working outputs unless --force: it goes to check/failed/
    dest = HERE if (not fails or force) else HERE / "check" / "failed"
    dest.mkdir(parents=True, exist_ok=True)
    if dest == HERE and (HERE / "check" / "failed").is_dir():
        shutil.rmtree(HERE / "check" / "failed")             # outputs of an earlier failed run
    eq_im.save(dest / "equation.png")
    (dest / "numbers.json").write_text(json.dumps(N, indent=1, ensure_ascii=False))
    (dest / "readout.json").write_text(json.dumps(readout, indent=1, ensure_ascii=False))
    (dest / "text.json").write_text(json.dumps(text, indent=1, ensure_ascii=False))
    if not wording_only or dest != HERE:          # --wording-only reads style.json and leaves it as it is
        (dest / "style.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
    write_md(text, readout, st, dest)
    status = (HERE.parent / "edit" / "copy_status.md") if dest == HERE else dest / "copy_status.md"
    if COPY_PATH.resolve() == (HERE.parent / "edit" / "copy.json").resolve() or dest != HERE:
        write_copy_status(text, readout, status)
    unused = [k for k, e in COPY.items() if e.get("used_by", "").startswith("compute_numbers") and k not in COPY_USED]
    if unused:
        print("WARN copy.json entries marked compute_numbers.py that nothing used:", ", ".join(unused))
    for i, ok, dt in checks:
        if not ok:
            print("FAIL", i, dt)
    print(f"{len(N)} numbers, {len(text['elements'])} text elements, {len(readout['frames'])} readout frames; "
          f"layout checks {len(checks) - len(fails)}/{len(checks)} ok; size30 {N['size30']['display']}"
          + ("; wording only (numbers.json values and style.json kept)" if wording_only else ""))
    if fails and not force:
        print(f"NOT WRITTEN: the layout checks failed, so numbers/ was left as it was; the new outputs are in {dest} "
              f"(preview: {HERE / 'check' / 'text_preview.png'}). Shorten the text or split it into more lines, "
              "or pass --force to write them anyway.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
