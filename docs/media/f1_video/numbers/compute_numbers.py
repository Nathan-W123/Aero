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
  car2/runs/s40_re5500, s40_re11000      (rejected higher-Re attempts; their wing Cl for the B5 caveats, fix5)
  validate_refinement.json / .log        (sphere check)
  car2/car_run.py, samples/stl/make_tunnel_car.py (constants the run used, parsed, not retyped)
(fix5 TV-1: the CPU model is no longer read: /proc/cpuinfo describes the VM this script runs on, not the run's,
which recorded only its core count.)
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
# fix3b TB-5: the same sphere check re-run on the Aero HEAD that the car run's solver is part of (optional files)
VAL_HEAD_JSON = SCRATCH / "validate_refinement_head.json"
VAL_HEAD_SRC = SCRATCH / "validate_refinement_head_source.json"
# fix3b TB-3: the run whose snapshots move the smoke (a continuation of RUN), not the force run
RUN_SMOKE = RUNS / "s40_re2750_unsteady"
SMOKE_GEN_LOG = HERE.parent / "smoke" / "final" / "data" / "gen_log.json"
ASSETS = HERE.parent / "assets"               # = SCRATCH / "video" / "assets" in the scratch layout
GAL = Path("/home/user/nathan-w123/galaxy-collision-sim/render")
FONT = next((p for p in (Path("/usr/share/fonts/opentype/inter/Inter-Bold.otf"), HERE / "fonts" / "Inter-Bold.otf")
             if p.is_file()), Path("/usr/share/fonts/opentype/inter/Inter-Bold.otf"))   # fonts-inter, else numbers/fonts/

W, H, FPS, NFRAMES = 1080, 1350, 30, 690
MINUS = "\u2212"
# Smoke cut: layer 05 is smoke (dye carried by the solver's unsteady snapshots), white and not coloured by
# speed, so the tracer speed legend (layer 13_tracer_legend: words, end speeds, gradient bar) is not drawn and
# its end speeds (tracer_speed_range.display_lo/hi) leave the screen.  The copy.json entries legend.tracers,
# legend.tracers.lo and legend.tracers.hi are kept but unused.  The one switch is copy.json
# groups.tracer_legend.enabled (false; true brings the legend back for a tracer cut); TRACER_LEGEND, set
# from it below once the groups are loaded, is only a read-only alias of that switch.
BEATS = {"B1": (0, 89), "B2": (90, 179), "B3": (180, 269), "B4": (270, 419),
         "B5": (420, 539), "B6": (540, 615), "B7": (616, 689)}   # review fixes: B5 +8 frames, B6/B7 later; fix3 T11: B6 starts 8 frames earlier (from B5) so its hold is 2.27 s, not 2.00 s

N = {}                                         # key -> entry (numbers.json)

# ---- on-screen wording: ../edit/copy.json (templates; numbers are filled in here) -----------------
sys.path.insert(0, str(HERE.parent / "edit"))
import copytext  # noqa: E402

COPY_PATH = Path(sys.argv[sys.argv.index("--copy") + 1]) if "--copy" in sys.argv else HERE.parent / "edit" / "copy.json"
COPY = copytext.load(COPY_PATH)
COPY_USED = set()

# ---- element groups: copy.json "groups" switches each one on or off ("enabled").  A group that is off
#      draws nothing (its elements are left out of text.json, compose.py skips its graphics) but its copy
#      entries are still filled, so a bad template is caught while it is off.  'default' applies when
#      copy.json has no entry for the group (an older copy.json: the video as posted).
#      elements: text.json element ids; graphics: what compose.py draws itself (layout.json box ids);
#      copy: copy.json entries the group shows ('*' = prefix); layer: the 2D layer they are drawn into.
GROUP_DEFS = {
    "b1.headline": {"layer": "10_b1_headline", "elements": ["b1.headline"], "copy": ["b1.headline"]},
    "b2.caption": {"layer": "11_b2_caption", "elements": ["b2.caption"], "copy": ["b2.caption"]},
    "b2.compare": {"layer": "11_b2_caption", "elements": ["b2.compare"], "copy": ["b2.compare"]},
    "b2.air_label": {"layer": "12_b2_air_label", "elements": ["b2.air_label"], "graphics": ["b2.arrow3d"],
                     "copy": ["b2.air_label"]},
    "tracer_legend": {"layer": "13_tracer_legend", "elements": ["legend.tracers", "legend.tracers.lo", "legend.tracers.hi"],
                      "graphics": ["legend.tracers.bar"], "copy": ["legend.tracers*"]},
    "b3.context": {"layer": "14_b3_equation", "elements": ["b3.context"], "copy": ["b3.context"]},
    "b3.equation": {"layer": "14_b3_equation", "elements": ["b3.equation"], "copy": ["b3.equation"]},
    "b3.method": {"layer": "15_b3_method", "elements": ["b3.method"], "copy": ["b3.method"]},
    "b4.caption": {"layer": "16_b4_caption", "elements": ["b4.caption"], "copy": ["b4.caption"]},
    "b4.readout": {"layer": "17_b4_readout", "graphics": ["b4.readout.line", "b4.readout.step"],
                   "copy": ["b4.readout.cd", "b4.readout.cl", "b4.readout.cl_final", "b4.readout.hidden",
                            "b4.readout.line", "b4.readout.step"]},
    "b4.readout.note": {"layer": "17_b4_readout", "graphics": ["b4.readout.note"], "copy": ["b4.readout.note_*"]},
    "b4.sparkline": {"layer": "18_b4_sparkline", "graphics": ["b4.sparkline", "b4.sparkline.label"],
                     "copy": ["b4.sparkline_label"]},
    "b4.progress": {"layer": "19_b4_progress", "graphics": ["b4.timeline"], "copy": []},
    "persist.re": {"layer": "20_re_tag", "elements": ["persist.re"], "copy": ["persist.re"]},
    "b5.title": {"layer": "21_b5_claims", "elements": ["b5.title"], "copy": ["b5.title"]},
    "b5.claim1": {"layer": "21_b5_claims", "elements": ["b5.claim1"], "copy": ["b5.claim1"]},
    "b5.claim2": {"layer": "21_b5_claims", "elements": ["b5.claim2"], "copy": ["b5.claim2"]},
    "b5.cp_key": {"layer": "21_b5_claims", "elements": ["b5.cp_key.low", "b5.cp_key.high"],
                  "graphics": ["b5.cp_key.chip.low", "b5.cp_key.chip.high"],
                  "copy": ["b5.cp_legend.low", "b5.cp_legend.high"], "default": False},
    "b5.inset": {"layer": "22_b5_inset_frame_label", "layer_3d": "06_inset_underside", "elements": ["b5.inset_label"],
                 "graphics": ["b5.inset"], "copy": ["b5.inset_label"]},
    "b5.cp_legend": {"layer": "23_b5_cp_legend", "elements": ["b5.cp_legend.high", "b5.cp_legend.low"],
                     "graphics": ["b5.cp_legend.bar"], "copy": ["b5.cp_legend.high", "b5.cp_legend.low"]},
    "b5.bars": {"layer": "24_b5_bars", "elements": ["b5.bars_title", "b5.bars_axis.*", "b5.bar_label.*", "b5.bar_value.*"],
                "graphics": ["b5.bar.*", "b5.bars.axis", "b5.bars.sep"],
                "copy": ["b5.bars_title", "b5.bars_axis.*", "b5.bar_label.*", "b5.bar_value.*"]},
    "b6.check": {"layer": "25_b6_sphere", "elements": ["b6.check"], "copy": ["b6.check"]},
    "b6.grid": {"layer": "25_b6_sphere", "elements": ["b6.grid"], "copy": ["b6.grid"]},
    "b7.end_card": {"layer": "26_b7_end_card", "elements": ["b7.end_title", "b7.end_sub"], "copy": ["b7.end_title", "b7.end_sub"]},
}
GROUPS_CFG = copytext.load_groups(COPY_PATH)
_bad = sorted(set(GROUPS_CFG) - set(GROUP_DEFS))
if _bad:
    raise SystemExit(f"copy.json groups: unknown group(s) {_bad}; known: {list(GROUP_DEFS)}")


def _match(pats, eid):
    return any(eid == p or (p.endswith("*") and eid.startswith(p[:-1])) for p in pats)


def on(group):
    """Is element group `group` switched on (copy.json groups.<group>.enabled, else its default)?"""
    if group in GROUPS_CFG:
        return GROUPS_CFG[group]["enabled"]
    return GROUP_DEFS[group].get("default", True)


TRACER_LEGEND = on("tracer_legend")      # the smoke cut's switch: an alias of copy.json groups.tracer_legend (see top)


def group_of(eid):
    """The group a text.json element or compose.py graphic id belongs to."""
    for g, d in GROUP_DEFS.items():
        if _match(d.get("elements", []) + d.get("graphics", []), eid):
            return g
    raise KeyError(f"element {eid!r} is in no GROUP_DEFS group")


def groups_of_entry(key):
    """The groups that show copy.json entry `key` (none for unit.*, word.*, voxel.*)."""
    return [g for g, d in GROUP_DEFS.items() if _match(d.get("copy", []), key)]


def groups_json():
    """text.json 'groups': every group resolved (enabled, layer, ids), for compose.py and check_layout.py."""
    return {g: {"enabled": on(g), "layer": d["layer"], **({"layer_3d": d["layer_3d"]} if "layer_3d" in d else {}),
                "elements": d.get("elements", []), "graphics": d.get("graphics", []), "copy_entries": d.get("copy", []),
                "source": "copy.json groups" if g in GROUPS_CFG else "default"}
            for g, d in GROUP_DEFS.items()}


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
    "size30.cl_word": lambda v: ct("word.lift") if v > 0 else ct("word.downforce"),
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
    # fix5 TV-1: no cpu_model entry any more (it was /proc/cpuinfo of whatever VM ran this script, not the run's VM;
    # the run recorded only its core count)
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
    # fix3 T8: the display follows the test (it was the typed string 'supported' whatever the result), and
    # build_text() refuses to lay out b5.claim1 while it is False.  CLAIM_TIE_TOL is a presentation choice:
    # the two medians count as equal within 0.02 (they are shown to 2 decimals); it is stated in 'how'.
    ok_floor = bool(loc.get("floor_underside_median", 0) >= loc.get("body_upward_median", 0) - CLAIM_TIE_TOL and
                    ck["floor_underside_median"] >= ck["body_upward_median"] - CLAIM_TIE_TOL)
    put("claim.no_ground_effect_suction", ok_floor, claim_display(ok_floor), "assets/checks.json cp + cp.local",
        "the floor's underside is in no more suction than the top of the car, in either reference "
        f"(local: underside {loc.get('floor_underside_median', float('nan')):+.3f} vs body top {loc.get('body_upward_median', float('nan')):+.3f}; "
        f"inlet: {ck['floor_underside_median']:+.3f} vs {ck['body_upward_median']:+.3f}); under-floor air "
        f"{uf40['ux_over_u0']:.2f} u0 (Size 30: {uf30['ux_over_u0'] if uf30 else float('nan'):.2f}); re-referenced floor Cl "
        f"{min(r40['defs'][d]['parts_cl_local']['floor+diffuser'] for d in FF_DEFS):+.3f} .. "
        f"{max(r40['defs'][d]['parts_cl_local']['floor+diffuser'] for d in FF_DEFS):+.3f} (solver, inlet ref: {F['pcl']['floor+diffuser']:+.3f})")
    return out, bars


CLAIM_TIE_TOL = 0.02      # see claim.no_ground_effect_suction


def claim_display(ok):
    """numbers.json display of the floor claim's test (fix3 T8): never 'supported' when it is not."""
    return "supported" if ok else "NOT SUPPORTED"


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


def sphere_head_numbers():
    """fix3b TB-5: validate_refinement.json is from 2026-12-21, before the solver commits the car run used. The
    same script (tools/validate_refinement.py, same arguments) re-run on that HEAD: its Cd values next to the
    ones on screen. Its timings ran next to other jobs and are not used."""
    import datetime as _dt
    t = _dt.datetime.fromtimestamp(VAL_JSON.stat().st_mtime, _dt.timezone.utc)
    put("sphere.run_date", t.strftime("%Y-%m-%d"), t.strftime("%Y-%m-%d"), rel(VAL_JSON),
        "file time (UTC) of validate_refinement.json: the JSON itself has no timestamp (not on screen)")
    if not VAL_HEAD_JSON.exists():
        put("sphere.head_rerun", {"status": "not run"}, "not run", rel(VAL_HEAD_JSON), "no re-run on HEAD found")
        return
    J = json.loads(VAL_HEAD_JSON.read_text())
    src = json.loads(VAL_HEAD_SRC.read_text()) if VAL_HEAD_SRC.exists() else {}
    r, r0 = J["runs"], json.loads(VAL_JSON.read_text())["runs"]
    e_ref = r["refined"]["cd"] / r["all-fine"]["cd"] - 1
    e_plain = r["plain"]["cd"] / r["all-fine"]["cd"] - 1
    same = f"{100 * abs(e_ref):.1f}%" == N["sphere.err_local_abs"]["display"]
    v = {"status": "final", "commit": src.get("commit"), "ran": [src.get("started"), src.get("finished")],
         "solver_last_changed": src.get("lbm_last_change"), "args": {k: J[k] for k in ("re", "collision", "steps")},
         "cd": {k: r[k]["cd"] for k in r}, "cd_on_screen_run": {k: r0[k]["cd"] for k in r0},
         "err_local": e_ref, "err_coarse": e_plain, "max_cd_change": max(abs(r[k]["cd"] / r0[k]["cd"] - 1) for k in r),
         "same_display": same}
    put("sphere.head_rerun", v, f"{100 * abs(e_ref):.1f}% (on screen {N['sphere.err_local_abs']['display']}: "
        + ("same" if same else "DIFFERENT") + ")", rel(VAL_HEAD_JSON),
        "tools/validate_refinement.py re-run on the Aero HEAD in validate_refinement_head_source.json (git archive of "
        "aero/ and tools/, same default arguments): |Cd_refined / Cd_all-fine - 1|; the on-screen value still comes "
        "from validate_refinement.json. Its timings are not used (other jobs ran next to it). Not on screen")


def smoke_run_numbers(S40):
    """fix3b TB-3: the smoke on screen is moved by the snapshots of a continuation run, not by the force run."""
    p = RUN_SMOKE / "run_info.json"
    if not p.exists():
        put("smoke_run", {"status": "missing"}, "missing", rel(p), "run_info.json not found")
        return
    J = json.loads(p.read_text())
    src = rel(p)
    assert J["status"] == "ok" and int(J["step0"]) == int(S40["steps_done"]) and float(J["re_L"]) == float(S40["re_L"])
    wall = sum(float(x["wall_s"]) for x in J["sessions"])
    a, b = int(J["step0"]), int(J["final_step"])
    put("smoke_run.steps", [a, b], f"{a:,}\u2013{b:,}", src,
        "run_info step0 .. final_step: the Size-40 Re-2,750 case continued from the force run's last checkpoint "
        f"({Path(J['src_ckpt']).name}), so its steps follow the force run's", snapshot_every=int(J["every"]),
        snapshots=int(J["snaps_written"]))
    put("smoke_run.wall_time", wall, f"{wall / 60:.0f}", src, "sum of run_info sessions wall_s / 60, minutes",
        unit="minutes", display_seconds=f"{wall:,.0f} s")
    put("smoke_run.threads", int(J["numba_threads"]), f"{int(J['numba_threads'])}", src, "run_info numba_threads")
    tot = wall + float(S40["wall_s"])
    put("compute_total_minutes", tot, f"{tot / 60:.0f}", src + " + " + rel(RUN / "summary.json"),
        "force run wall_s + smoke continuation wall_s, minutes (not on screen; the B4 caption's minutes are the "
        "force run's)")
    if SMOKE_GEN_LOG.exists():
        g = json.loads(SMOKE_GEN_LOG.read_text())["summary"]
        put("smoke_run.snapshots_used", int(g["snapshots_loaded"]), f"{int(g['snapshots_loaded']):,}", rel(SMOKE_GEN_LOG),
            f"gen_log summary.snapshots_loaded: snapshots smoke/final/gen_smoke.py read for the {g['frames']} video "
            "frames and their pre-roll")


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
            # fix3b TB-6: the values of the optional car-grid card (copy.json group b6.grid, off by default)
            put("size30.cd_vs_size40", dcd, pct(dcd, 0), rel(p) + " + " + rel(RUN / "history.npz"),
                f"Cd_Size30 / Cd_Size40 - 1 = {S['cd_mean']:.4f} / {F['cd_m']:.4f} - 1 = {100 * dcd:+.2f}% "
                "(each over its own second half), shown to whole percent")
            put("size30.cl_word", S["cl_mean"], wd("size30.cl_word", S["cl_mean"]), rel(p),
                f"sign of the Size-30 mean Cl ({sgn(S['cl_mean'], 3)}): word.lift if positive, else word.downforce")
            same = (S["cl_mean"] > 0) == (F["cl_m"] > 0)
            put("claim.lift_sign_both_grids", same, "yes" if same else "NO", rel(p) + " + " + rel(RUN / "history.npz"),
                f"the mean Cl has the same sign on both grids (Size 40 {sgn(F['cl_m'], 3)}, Size 30 {sgn(S['cl_mean'], 3)}); "
                "the card's 'still' rests on it. The size does not hold: "
                f"Cl {pct(S['cl_mean'] / F['cl_m'] - 1, 0)} on Size 30")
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


def rejected_wing_numbers():
    """fix5 TV-2 (not on screen; a caveat of the B5 line): front + rear wing Cl of the two rejected higher-Re attempts,
    the solver's only data above Re 2,750. Both fail the run's validity check (noise in the incoming air), so this is
    weak evidence, but both show net wing downforce. The Re 2,750 run over the same early window is given next to them.
    Read from history.npz parts (y force / qA, as car_run.py's parts_cl); run in both modes (--wording-only too)."""
    def wings(run, a0, a1):
        h = np.load(run / "history.npz")
        names = [str(x) for x in h["parts_names"]]
        p = h["parts"][a0:a1, :, 1].mean(0) / float(h["qA"])
        fw, rw = float(p[names.index("front_wing")]), float(p[names.index("rear_wing")])
        return {"front": fw, "rear": rw, "net": fw + rw, "steps": [a0 + 1, a1]}
    out = {}
    r55, r11 = RUNS / "s40_re5500", RUNS / "s40_re11000"
    if (r55 / "history.npz").exists():
        n = len(np.load(r55 / "history.npz")["cl"])
        out["re5500"] = wings(r55, n // 2, n)           # the second half of the steps it ran: its summary's parts_cl window
        if (r55 / "summary.json").exists():
            pc = json.loads((r55 / "summary.json").read_text()).get("parts_cl", {})
            out["re5500"]["same_as_summary_parts_cl"] = bool(
                pc and abs(pc["front_wing"] - out["re5500"]["front"]) < 1e-9 and abs(pc["rear_wing"] - out["re5500"]["rear"]) < 1e-9)
            out["re5500"]["re"] = float(json.loads((r55 / "summary.json").read_text())["re_L"])
        out["re2750_same_window"] = wings(RUN, n // 2, n)
    if (r11 / "history.npz").exists():
        n = len(np.load(r11 / "history.npz")["cl"])
        out["re11000"] = wings(r11, 0, n)               # aborted (free stream corrupted): every step it ran
    if "re5500" not in out:
        return
    r = out["re5500"]
    put("rejected_higher_re.wings_cl", out,
        f"front + rear {sgn(r['net'], 3)} at Re {r.get('re', 5500):,.0f}", rel(RUNS),
        "front_wing + rear_wing Cl = mean of history.npz parts[:, :, 1] / qA: s40_re5500 over the second half of the 3,750 "
        "steps it ran (= its summary.json parts_cl), s40_re2750 over the same steps, s40_re11000 over all its steps. "
        "Not on screen")


def confinement_numbers():
    """fix5 TV-3: how confined the tunnel is (the Cd / Cl caveat): its height (slip ceiling) and span (periodic sides)
    from the grid and the cell size, and the car's frontal area over that cross-section. From numbers.json entries,
    so it runs in both modes. Not on screen."""
    nx, ny, nz = N["grid"]["value"]
    c = N["cell_size"]["value"] / 1000.0
    hgt, span, a = ny * c, nz * c, N["frontal_area"]["value"]
    put("tunnel.blockage", a / (hgt * span), f"{100 * a / (hgt * span):.1f}%", N["grid"]["source"],
        "frontal_area / (ny * cell_size * nz * cell_size): the car's frontal area over the tunnel cross-section "
        "(height to the slip ceiling x periodic span). Not on screen",
        height_m=f"{hgt:.1f} m", span_m=f"{span:.1f} m", cross_section_m2=f"{hgt * span:.1f} m\u00b2",
        frontal_area_m2=N["frontal_area"]["display"])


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
                                       "galaxy cut's smallest text is 38 px",
                     "caption_this_video": CAPTION_PX,
                     "caption_note": "the four short captions of the simplified script (b2.caption, b3.method, b4.caption, "
                                     "b6.check) share one size, a step above 'label' since there are fewer words (chosen "
                                     "when b6.check was one line: 939 px of 952 at 47 px, 959 px at 48; since fix3 the widest "
                                     "line is b3.method's second, 932 px). The B2 Re line (b2.compare) is small text, "
                                     "'readout' size. Without this key they fall back to 'label'"},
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
                       "formula": "e = ease((f - s0 - k*2)/14); dy = (1-e)*12",
                       "max_spread_frames_this_video": SETTLE_SPREAD,
                       "spread_note": "this video's addition (fix3 VC-6): the last word of a card starts at most "
                                      f"{SETTLE_SPREAD} frames after the first, so a card of n > {SETTLE_SPREAD // settle_stagger + 1} words "
                                      f"uses a per-word delay of {SETTLE_SPREAD}/(n-1) frames instead of {settle_stagger}; "
                                      f"every card is settled {SETTLE_SPREAD + settle_dur} frames after its first frame "
                                      "(cards of up to 8 words are unchanged)"},
            "reveal": {"stagger_frames": stagger_default, "duration_frames": dur_default, "rise_px": reveal_dy,
                       "formula": "e = ease((f - s0 - k*stagger)/dur); alpha = min(e, out); dy = (1-e)*14",
                       "label_stagger_used": [2, 1, 0]},
            "static": {"formula": f"alpha = min(ease((f - s0 + 1)/6), ease((s1 - f)/{out_fade}))"},
            "out_fade_frames": out_fade,
            "lock_pulse": {"amplitude": pulse_amp, "duration_frames": pulse_dur,
                           "formula": "scale = 1 + 0.14*(1 - ease((f - lock)/9)) about the block centre",
                           "ramp_in_frames_this_video": PULSE_RAMP_IN,
                           "ramp_note": "this video's addition (fix3 VC-5): the scale rises over the first "
                                        f"{PULSE_RAMP_IN} frames, a = ease((f - lock + 1)/{PULSE_RAMP_IN}), then eases back "
                                        f"over {pulse_dur}: scale = 1 + amp * (a if f < lock + {PULSE_RAMP_IN - 1} else "
                                        f"1 - ease((f - lock - {PULSE_RAMP_IN - 1})/{pulse_dur})); no one-frame jump",
                           "new_words_fade_in_frames_this_video": LOCK_WORD_FADE,
                           "new_words_note": "this video's addition (fix3b TB-9): the words the final line adds to the "
                                             f"counting line (' ({{cl_word}})') fade in over {LOCK_WORD_FADE} frames with the "
                                             f"pulse, alpha = ease((f - lock + 1)/{LOCK_WORD_FADE}); they appeared at full "
                                             "alpha on the lock frame"},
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
#   top band   : B1 headline 0-81 | B2 90-171 | B3 180-261 | B4 270-411 | B5 420-535 | B6 544-611 | B7 620-681
#                (fix3 T11: B6 was 552-611 = 2.00 s, no margin; 8 frames moved from B5 (was 420-543, 4.13 s) to B6.
#                 car.html does not read the B5/B6 windows, only cp_mix: fix3b TB-2 moved the Cp fade-out from
#                 540-552 to 532-544 (CP_MIX below), so 03_car and 05_smoke were re-rendered on 533-551; its 'valid'
#                 camera beat (540) is unchanged)
#   bottom band: B2-B3 tracer legend 90-261, B3 method 180-261 | B4 readout 270-411 | B5 inset 420-479,
#                bars 488-547 | free 552-689 (the hero framing lets the car sit lower over the loop seam)
#   right column: Re tag 180-611 (B3-B6), Cp legend 420-535
FR = {
    "b1": {"fade_in": [686, 689], "full": [0, 81], "fade_out": [82, 85]},
    "b2": {"fade_in": [86, 89], "full": [90, 171], "fade_out": [172, 175]},
    "b3": {"fade_in": [176, 179], "full": [180, 261], "fade_out": [262, 265]},
    "b4": {"fade_in": [266, 269], "full": [270, 411], "fade_out": [412, 415]},
    "b5": {"fade_in": [416, 419], "full": [420, 535], "fade_out": [536, 539]},
    "b5_inset": {"fade_in": [416, 419], "full": [420, 479], "fade_out": [480, 483]},
    "b5_bars": {"fade_in": [484, 487], "full": [488, 547], "fade_out": [548, 551]},
    "b5_legend": {"fade_in": [416, 419], "full": [420, 535], "fade_out": [536, 539]},
    "b6": {"fade_in": [540, 543], "full": [544, 611], "fade_out": [612, 615]},
    "b7": {"fade_in": [616, 619], "full": [620, 681], "fade_out": [682, 685]},
    "re": {"fade_in": [176, 179], "full": [180, 611], "fade_out": [612, 615]},
    "legend": {"fade_in": [86, 89], "full": [90, 261], "fade_out": [262, 265]},
}
# a window that is never on screen: what text.json gives a 3D element whose group is off (car.html reads
# text.json inset.frames, so an unchanged car.html then draws no inset; compose.py skips it too)
FR_NEVER = {"fade_in": [-1, -1], "full": [-1, -1], "fade_out": [-1, -1]}
# Cp on the car (car.html): ramps in over CP_IN so it is fully on at B5's first frame, out over CP_OUT.
# fix3b TB-2: the fade-out was 540-552, so B6 (fade-in 540-543, full from 544) sat over a car still in full
# Cp colours with no key on screen. It now runs 532-544 with B5's own fade-out (536-539): the colours are 74% on
# when the key starts to fade, 26% when B6 starts, 0 when B6 is fully on. car.html reads this (text.json cp_mix).
CP_MIX = {"in": [408, 420], "out": [532, 544]}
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
# B5 colour key under the claim (group b5.cp_key): [chip] suction   [chip] pressure.  Chip colours are the
# renderer's Cp map at t (0 = strongest suction .. 1 = strongest pressure; scene_info.json cp_stops)
# one size for the four captions of the simplified script (style.json sizes_px.caption_this_video): 47 px,
# chosen when b6.check was one line (939 px of the 952 between the margins); since fix3 the widest caption line
# is b3.method's second line (932 px at 47 px)
CAPTION_PX = 47
# B5 top stack (title, claim, second claim, colour key, each switchable): the claim's sizes, largest first.
# The first size (with the copy.json line breaks, else re-flowed onto one line where that fits) at which the
# whole stack ends inside the top band (12 px above it at rest: the settle starts each word 12 px low) is used;
# if no size fits, the same sizes again with the colour key 8 px (not 18) under the text above it. So any of
# the B5 groups can be switched back on with one edit, and all of them together.
CLAIM_SIZES = ("title", "equation", "clock", "label")          # style.json sizes_px keys: 58, 50, 48, 44
# fix3 VC-6 / VC-5: this video's settle spread cap and pulse ramp (style.json animation; compose.py draws them)
SETTLE_SPREAD = 14        # frames from the first word's start to the last word's (7 gaps x 2 frames = an 8-word card)
PULSE_RAMP_IN = 3         # frames over which the B4 lock pulse grows (it jumped to its full 14% in one frame)
LOCK_WORD_FADE = 4        # fix3b TB-9: frames over which the words the final line adds ('(lift)') fade in at the lock
# fix3 T8: a claim is laid out only while the test it rests on is true (numbers.json value True)
CLAIM_TESTS = {"b5.claim1": "claim.no_ground_effect_suction", "b5.claim2": "claim.wings_no_net_downforce",
               "b6.grid": "claim.lift_sign_both_grids"}      # fix3b TB-6: the optional car-grid card
REFUSED = []              # (element id, test key) of claims whose group is on but whose test is false
CP_KEY = {"word_px": 38, "gap_above": 18, "chip_w": 40, "chip_h": 26, "chip_radius": 6, "chip_gap": 12,
          "pair_gap": 40, "t_low": 0.1, "t_high": 0.9, "outline_px": 3}
CP_KEY_GAP_TIGHT = 8      # the key's gap above when no claim size fits with CP_KEY gap_above (B5 fit rule)


def build_text(st, F, bars):
    d = {k: v["display"] for k, v in N.items()}
    sz = st["sizes_px"]
    M = st["layout"]["margin"]
    clock_base = st["layout"]["clock_baseline"]
    els = []

    def el(id_, beat, text, size, band, align, x, y, frames, keys=(), mode="static", tnum=False, note=None,
           backing=(), copy_key=None):
        """One text element.  number_keys: the values it shows (its template's placeholders; a key in `keys`
        that the template no longer uses is dropped) plus `backing` (values the words rest on without
        printing them, e.g. a claim).  Left out of text.json if its group is off (returned all the same,
        so the layout below it can follow; below() tells the two apart)."""
        w, h = measure(text, size, tnum=tnum)
        if align == "center":
            x = (W - w) / 2
        if align == "right":
            x = W - M - w
        ck = copy_key or id_
        tk = ct_keys(ck) if ck in COPY else []
        keys = [k for k in keys if k in tk or k in backing] + [k for k in tk if k not in keys]
        e = {"id": id_, "beat": beat, "text": text, "size_px": size, "band": band, "align": align,
             "box": [round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1)], "frames": frames,
             "mode": mode, "tnum": tnum, "number_keys": keys}
        if copy_key:
            e["copy_key"] = copy_key
        if note:
            e["note"] = note
        test = CLAIM_TESTS.get(id_)
        if test and on(group_of(id_)) and N.get(test, {}).get("value") is not True:
            # fix3 T8: a claim whose test is false is not laid out (and check_layout() fails the run)
            if (id_, test) not in REFUSED:
                REFUSED.append((id_, test))
            return e
        if on(group_of(id_)):
            els.append(e)
        return e

    def below(prev, gap, y_default):
        """Top of the next block: `gap` px under the lowest of `prev` that is on screen, else y_default."""
        ys = [e["box"][3] for e in prev if any(x is e for x in els)]
        return max(ys) + gap if ys else y_default

    re_s = d["re"]
    cap = sz.get("caption_this_video", sz["label"])     # the simplified captions (style.json sizes_px)
    # ---- B1 hero (static: frame 0 is the poster frame, fully settled)
    head = ct("b1.headline")
    verbatim = head.replace("\n", " ")
    el("b1.headline", "B1", head, sz["headline"], "top", "left", M, M, FR["b1"], mode="static",
       note="the user's headline verbatim, 3 lines (2 lines need 1,020 px even at 64 px > 952); no line ends on 'and' "
            "(fix V17). Fully settled at frame 0 (poster frame); fades in over 686-689 so the loop is seamless.")
    # ---- B2 setup (fix N2: no 'Mach 0.17' next to Re; fix V19/N10: state the air)
    e1 = el("b2.caption", "B2", ct("b2.caption"), cap, "top", "left", M, M + 4, FR["b2"], mode="settle",
            keys=["re", "car_length", "road_speed"], backing=["road_speed"],
            note="the road moves at u0 (summary info.wheel_contact_speed_max / u0 = " + d["road_speed"] + "); the lattice "
                 f"Mach {d['mach_lattice']} is not shown (it would contradict Re {re_s} for real air)")
    t3 = ct("b2.compare", air_temp_c=f"{AIR_T_K - 273.15:.0f}")
    el("b2.compare", "B2", t3, sz["readout"], "top", "left", M, below([e1], 12, M + 4), FR["b2"], mode="settle",
       keys=["real_f1.speeds_kmh", "real_f1.re_range", "air.nu"], backing=["air.nu"],
       note="small text (readout size, as the persistent Re tag; fix3 T5/VC-4): the run's Re and the real-car range. "
            "Assumptions: L = 5.5 m, air at 20 C and 1 atm (nu from Sutherland), 200 and 300 km/h; see numbers.json")
    el("b2.air_label", "B2", ct("b2.air_label"), sz["label"], "scene", "left", 0, 0, FR["b2"],
       note="in the scene, next to the 3D inflow arrow ahead of the nose; position by the renderer (not over the car)")
    # ---- B3 method (fix N11: say BGK form)
    ctx = ct("b3.context")
    ec = el("b3.context", "B3", ctx, sz["context"], "top", "center", 0, M + 4, FR["b3"], keys=["q_velocities"], mode="settle",
            note=f"the run itself uses {d['collision']} collision with a per-cell relaxation time (LES {d['les_model']}); "
                 "the equation is the textbook BGK form of the same update")
    eq_text = ct("b3.equation")
    eq_im, eq_meta = render_block(eq_text, sz["equation"], st)
    eq_y = below([ec], st["layout"]["context_to_equation_gap"], M + 4)      # top of the band when the context line is off
    e = el("b3.equation", "B3", eq_text, sz["equation"], "top", "center", 0, eq_y, FR["b3"], mode="settle",
           note="drawn from equation.png (same layout); BGK form of the lattice Boltzmann update; settles as one block")
    e["png"] = "equation.png"
    e["png_meta"] = eq_meta
    e["png_xy"] = [round((W - eq_meta["png_w"]) / 2), round(eq_y - eq_meta["pad_px"])]
    meth = ct("b3.method")
    wm, hm = measure(meth, cap)
    el("b3.method", "B3", meth, cap, "bottom", "left", M, 1222 - hm - 20 - 12 - 30, FR["b3"], mode="settle",
       note="bottom band (the top band holds the equation); lattice Boltzmann streams particle distributions, "
            "not particles (fix3 T3)")
    # ---- B4 readout
    el("b4.caption", "B4", ct("b4.caption"), cap, "top", "left", M, M + 4, FR["b4"],
       keys=["cells", "steps", "wall_time", "cores"], mode="settle")
    # ---- B5 reveal (fixes PHYS-1/2/3, N1, N3, N4, N9, V2, V3, V4)
    et = el("b5.title", "B5", ct("b5.title"), sz["label"], "top", "left", M, M + 4, FR["b5"],
            mode="settle", keys=["ref.cp_ff_profile"], backing=["ref.cp_ff_profile"],
            note="the colours are Cp relative to the tunnel's own static pressure at the same x (assets car_cp_local.f32)")
    c1_keys = ["claim.no_ground_effect_suction", "cp_local.floor_underside_median", "u.under_floor_s40"]
    # the lead claim (the first one on screen) gets the claim sizes: b5.claim1, or b5.claim2 when claim1 is off
    # (fix3: so the wings claim alone is a claim, not a 44 px footnote); the other one stays at 'label' size
    lead = "b5.claim2" if (on("b5.claim2") and not on("b5.claim1")) else "b5.claim1"
    claim_txt = ct(lead)
    top_lim = st["layout"]["bands_this_video"]["top"][1]
    K = CP_KEY
    k_low, k_high = ct("b5.cp_legend.low"), ct("b5.cp_legend.high")
    tries = []
    for key_gap in (K["gap_above"], CP_KEY_GAP_TIGHT):      # all claim sizes first; then the key closer
        for skey in dict.fromkeys(CLAIM_SIZES):
            if measure(claim_txt, sz[skey])[0] <= W - 2 * M:     # a size at which a line is too wide is skipped
                tries.append((sz[skey], claim_txt, key_gap))
            one = " ".join(claim_txt.split("\n"))
            if one != claim_txt and measure(one, sz[skey])[0] <= W - 2 * M:
                tries.append((sz[skey], one, key_gap))
    if not tries:                                            # nothing fits: the layout check reports the overflow
        tries.append((sz[CLAIM_SIZES[-1]], claim_txt, CP_KEY_GAP_TIGHT))
    n0 = len(els)
    for i_try, (c_px, c_txt, key_gap) in enumerate(tries):
        del els[n0:]                                     # a failed try leaves nothing behind
        fit_note = ("" if i_try == 0 else f"; set at {c_px} px" + (" on one line" if c_txt != claim_txt else "")
                    + f" (not {tries[0][0]} px)" + (f", colour key {key_gap} px under it" if key_gap != K["gap_above"]
                                                     else "")
                    + " so that the B5 stack (title / claim / second claim / colour key, "
                    "whichever are on) ends inside the top band, its 12 px settle included")
        lead1 = lead == "b5.claim1"
        c1 = el("b5.claim1", "B5", c_txt if lead1 else ct("b5.claim1"), c_px if lead1 else sz[CLAIM_SIZES[0]], "top", "left",
                M, below([et], 14, M + 4), FR["b5"],
                mode="settle", keys=c1_keys, backing=c1_keys,
                note=N["claim.no_ground_effect_suction"]["how"] + (fit_note if lead1 else ""))
        c2 = el("b5.claim2", "B5", ct("b5.claim2") if lead1 else c_txt, sz["label"] if lead1 else c_px, "top", "left", M,
                below([c1], 4, c1["box"][1]) if lead1 else below([et], 14, M + 4), FR["b5"],
                mode="settle", keys=["claim.wings_no_net_downforce"], backing=["claim.wings_no_net_downforce"],
                note=N["claim.wings_no_net_downforce"]["how"] + ("" if lead1 else
                     "; the lead claim (b5.claim1 is off): claim sizes" + (fit_note or f", {c_px} px")))
        # colour key under the claim(s): [chip] suction   [chip] pressure (chips drawn by compose.py from 'cp_key')
        ky = below([et, c1, c2], key_gap, M + 4)
        kl = el("b5.cp_key.low", "B5", k_low, K["word_px"], "top", "left", M + K["chip_w"] + K["chip_gap"], ky, FR["b5"],
                mode="settle", copy_key="b5.cp_legend.low",
                note="colour key: the cool chip is the car's Cp colour for suction (Cp below the surrounding air)")
        kh = el("b5.cp_key.high", "B5", k_high, K["word_px"], "top", "left",
                kl["box"][2] + K["pair_gap"] + K["chip_w"] + K["chip_gap"], ky, FR["b5"], mode="settle",
                copy_key="b5.cp_legend.high", note="colour key: the warm chip is the car's Cp colour for pressure")
        # a 'settle' word starts rise_px (12) low and rises into place, so the stack must end rise_px above the band
        # edge at rest: render/check_layout.py checks the drawn boxes on every frame, the settle included
        rise = st["animation"]["settle"]["rise_px"]
        bottom = max([e["box"][3] + (rise if e["mode"] == "settle" else 0) for e in els[n0:]]
                     + [et["box"][3] + (rise if et["mode"] == "settle" else 0) if any(x is et for x in els) else 0])
        if bottom <= top_lim:
            break                                        # else: the last try stays and the layout check reports it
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
           keys=[f"bar.{bar['key']}"], backing=[f"bar.{bar['key']}"])
        rows.append({**bar, "row_top_px": top})
    tot = next(r for r in rows if r["key"] == "whole_car")
    vt = ct("b5.bar_value.whole_car")
    wv, _ = measure(vt, sz["context"])
    el("b5.bar_value.whole_car", "B5", vt, sz["context"], "bottom", "left",
       B["zero_x"] - 2 * B["value_gap"] - wv, tot["row_top_px"], FR["b5_bars"], keys=["cl", "cl_word"], tnum=False,
       note="the only number in the bars: the run's total Cl (reference-independent), right-aligned in the label column")
    # ---- B6 validation (fix V5, N5: two lines, 'grid error', abs values)
    b6c = el("b6.check", "B6", ct("b6.check"), cap, "top", "left", M, M + 4, FR["b6"], mode="settle",
       keys=["sphere.refine_factor", "sphere.err_coarse_abs", "sphere.err_local_abs", "sphere.cost_local"],
       note="sphere drag (Cd) with a local 2x block vs the same sphere on a grid refined 2x everywhere, Re 100 "
            "(validate_refinement.json): a test of the local-refinement code (which the car run does not use), not of "
            "the sphere's true drag (all three grids read high: tunnel blockage); fix3 T2 names what was compared. "
            f"Uniform refinement costs {d['sphere.cost_uniform']} (in numbers.md / the post, not on screen)")
    # fix3b TB-6: optional car-grid card (group b6.grid, off by default): the same car on the coarser Size-30 grid.
    # Under the sphere card when both are on; in its place when b6.check is off.
    el("b6.grid", "B6", ct("b6.grid"), cap, "top", "left", M, below([b6c], 18, M + 4), FR["b6"], mode="settle",
       keys=["size30.cd_vs_size40", "size30.cl_word", "claim.lift_sign_both_grids"], backing=["claim.lift_sign_both_grids"],
       note="the car on the coarser Size-30 grid (288x60x96) vs the run (Size 40): Cd "
            f"{d['size30.cd_vs_size40']}, the lift sign holds (claim.lift_sign_both_grids); Cl itself is "
            f"{sgn(N['size30']['value'].get('cl', float('nan')))} on Size 30 vs {d['cl']} (numbers.md), so the card does not "
            "quote it. The car run is a uniform grid")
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
    lg = el("legend.tracers", "B2-B3", lg_text, 32, "bottom", "left", M,
            clock_base - font(32).getmetrics()[0] - 3 - 34, FR["legend"],
            note="small, bottom-left; gradient bar under it with the end speeds (fix REN-2)")
    lw = line_width(lg_text, 32, 0.68)
    tick_y = lg["box"][3] + 16
    el("legend.tracers.lo", "B2-B3", ct("legend.tracers.lo"), 28, "bottom", "left", M, tick_y, FR["legend"],
       keys=["tracer_speed_range"])
    t_hi = ct("legend.tracers.hi")
    whi, _ = measure(t_hi, 28)
    el("legend.tracers.hi", "B2-B3", t_hi, 28, "bottom", "left", M + lw - whi + 6, tick_y,
       FR["legend"], keys=["tracer_speed_range"])
    beats = {k: {"frames": list(v), "seconds": [v[0] / FPS, (v[1] + 1) / FPS]} for k, v in BEATS.items()}
    inset = {"rect": INSET_RECT, "frames": FR["b5_inset"]}
    if not on("b5.inset"):
        inset.update({"frames": FR_NEVER, "enabled": False, "frames_if_enabled": FR["b5_inset"],
                      "note": "group b5.inset is off: 'frames' is a window that is never on screen, so car.html (which reads "
                              "it) draws no inset and compose.py no outline; 'frames_if_enabled' is its window when on"})
    return {"canvas": [W, H], "fps": FPS, "frames": NFRAMES, "beats": beats,
            "headline_verbatim": verbatim, "elements": els,
            "cp_legend": {"words": [w_high, w_low], "layout": CP_LEGEND, "range": N["cp_local.range"]["value"],
                          "range_source": "assets/car_meta.json cp_local_range_suggested (not on screen)",
                          "frames": FR["b5_legend"]},
            "cp_mix": CP_MIX, "inset": inset, "car_box": CAR_BOX,
            "cp_key": {"enabled": on("b5.cp_key"), "words": [k_low, k_high], "word_ids": ["b5.cp_key.low", "b5.cp_key.high"],
                       "layout": CP_KEY, "frames": FR["b5"],
                       "chips": "compose.py draws each chip left of its word: chip_w x chip_h, chip_gap px before the word, "
                                "centred on the word's cap height, filled with the Cp colour at t_low / t_high, "
                                "outline_px black outline; it moves with its word's settle"},
            "groups": groups_json(),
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
                          "over 14 frames from the first visible frame; a card of more than 8 words staggers "
                          "14/(n-1) frames so its last word starts 14 frames after the first: style.json "
                          "animation.settle.max_spread_frames_this_video)"}, eq_im


# ----------------------------------------------------------------------------- readout.json
LAST_STEP = {}          # filled by build_readout: the instantaneous force at the run's last step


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
    # the force at the last step itself (numbers.md: why the readout line says 'mean'); not on screen
    LAST_STEP.update({"step": int(n), "cd": float(cd[n - 1]), "cl": float(cl[n - 1]),
                      "cd_last10": [float(cd[n - 10:n].min()), float(cd[n - 10:n].max())]})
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
        if not on("b4.readout.note"):
            row["note_text"] = None                                 # group b4.readout.note is off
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
    # the Cl graph (group b4.sparkline) starts at x 700, or 50 px right of the widest Cd / Cl line if that
    # reaches further (a longer b4.readout.line, e.g. with 'mean'), so the graph can be switched back on alone
    line_right = st["layout"]["margin"] + max(line_width(r["line_text"], sizes["clock"], 0.68, True) for r in frames) + 6
    spark_x0 = max(700, math.ceil(line_right) + 50)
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
                              "sparkline_box": [spark_x0, 1040, W - st["layout"]["margin"], 1190]},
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
    # fix3 T8: a claim that is on but whose test is false was left out of text.json; that fails the run
    for cid, test in CLAIM_TESTS.items():
        if on(group_of(cid)):
            v = N.get(test, {}).get("value")
            res.append((f"{cid} backed by {test}", v is True and (cid, test) not in REFUSED,
                        f"{test} = {v!r} ({N.get(test, {}).get('display')})"
                        + ("" if v is True else ": the claim is NOT laid out; switch the group off or change the claim")))
    return res


def check_readout(readout, text, st):
    """Widest readout strings vs the persistent Re label, the sparkline box and the bottom band."""
    L = readout["layout_suggestion"]
    M = st["layout"]["margin"]
    re_box = next(e["box"] for e in text["elements"] if e["id"] == "persist.re")
    boxes = {}
    for key in ("line_text", "step_text", "note_text"):
        if not on("b4.readout" if key != "note_text" else "b4.readout.note") or all(r[key] is None for r in readout["frames"]):
            continue                                       # row switched off (copy.json groups)
        spec = L[key]
        size = spec["size_px"]
        asc, desc = font(size).getmetrics()
        wmax = max(line_width(r[key], size, 0.68, spec.get("tnum", False)) for r in readout["frames"]) + 6
        boxes[key] = [spec["x"] - 3, spec["baseline"] - asc - 3, spec["x"] + wmax, spec["baseline"] + desc + 3]
    if on("b4.sparkline"):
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
            if on("b4.readout"):
                draw_rich(d, L["line_text"]["x"], L["line_text"]["baseline"], r["line_text"], L["line_text"]["size_px"],
                          0.68, 0.4, 3, 2, tnum=True)
                draw_rich(d, L["step_text"]["x"], L["step_text"]["baseline"], r["step_text"], L["step_text"]["size_px"],
                          0.68, 0.4, 3, 2, tnum=True)
            if r["note_text"]:
                draw_rich(d, L["note_text"]["x"], L["note_text"]["baseline"], r["note_text"], L["note_text"]["size_px"],
                          0.68, 0.4, 3, 2)
            tb = st["layout"]["timeline_bar"]
            if on("b4.progress"):
                d.rectangle([tb["x0"], tb["y"], tb["x1"], tb["y"] + tb["h"]], fill=tuple(st["colors"]["timeline_track"]) + (255,))
                d.rectangle([tb["x0"], tb["y"], tb["x0"] + (tb["x1"] - tb["x0"]) * r["progress"], tb["y"] + tb["h"]],
                            fill=(255, 255, 255, 255))
            if not on("b4.sparkline"):
                tiles.append(im.convert("RGB").resize((W // 2, H // 2), Image.LANCZOS))
                continue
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
            f"({pct(v['cl_rel_size40'], 0)}), mostly the front wing and the body; the lift sign and 'the wings make no net "
            "downforce' hold on both grids; 'no ground-effect suction' is tested (underside vs top of the car) on Size 40 "
            "only, Size 30 has the under-floor speed and the floor Cl, which agree; the exact Cl does not hold"]


def sphere_head_md():
    e = N.get("sphere.head_rerun")
    if not e or e["value"].get("status") != "final":
        return "- Not re-run on the current solver (validate_refinement_head.json missing)."
    v = e["value"]
    lc = v.get("solver_last_changed") or {}
    return (f"- Re-run of the same script on the Aero HEAD {str(v['commit'])[:7]} ({str(v['ran'][1])[:10]}; aero/ last "
            f"changed in {str(lc.get('commit', '?'))[:7]} on {str(lc.get('date', '?'))[:10]}): Cd plain {v['cd']['plain']:.4f}, refined "
            f"{v['cd']['refined']:.4f}, all-fine {v['cd']['all-fine']:.4f} (largest change vs the on-screen run "
            f"{100 * v['max_cd_change']:.3f}%); local block vs all-fine {e['display']}. Its timings are not used.")


def post_md():
    """fix3b TB-4: every caveat that was moved off screen 'to the post', with its computed value. The post
    drafts from earlier runs (final/post_kit.md, caption_skeleton.md) are superseded (video/SUPERSEDED.md)."""
    d = lambda k: N[k]["display"]
    s30 = N["size30"]["value"]
    fl = N["part_cl_local.floor+diffuser"]
    lines = ["", "## For the post (caveats kept off screen)", "",
             "Each line is a caveat the on-screen text leaves out, with its computed value; the caveats themselves are not "
             "on screen (a line names the on-screen text it qualifies). "
             "Older post drafts (final/post_kit.md, final/deliver/post_kit.md, final/post_kit_template.md, "
             "caption_skeleton.md) describe earlier runs (Re 1,000, Cd 1.70, Cl +0.57, 49 min, fixed wheels) and are "
             "superseded: do not reuse them.", "",
             f"- What it is: a stylised F1-like car at Re {d('re')} on its {d('car_length')} length, not a real car: a real F1 "
             f"car at {d('real_f1.speeds_kmh')} in {AIR_T_K - 273.15:.0f} \u00b0C air (1 atm, Sutherland viscosity) is at Re {d('real_f1.re_range')} "
             f"({N['real_f1.re_200kmh']['value'] / N['re']['value']:,.0f}x to {N['real_f1.re_300kmh']['value'] / N['re']['value']:,.0f}x "
             "the run's Re). On screen the comparison "
             "is only '" + (ct("b2.compare").replace(chr(10), " ") if on("b2.compare") else "(b2.compare is off)") + "'.",
             f"- The result: it lifts. Cd {d('cd')}, Cl {d('cl')} (mean of steps {d('avg_window')}, Size 40). On the coarser "
             f"Size-30 grid: Cd {s30.get('cd', float('nan')):.2f} ({d('size30.cd_vs_size40')}), Cl {sgn(s30.get('cl', float('nan')))}: "
             "the lift sign holds on both grids, the second decimal of Cl does not.",
             f"- Cd {d('cd')} and Cl {d('cl')} are for this confined tunnel ({N['tunnel.blockage']['height_m']} slip "
             f"ceiling, {N['tunnel.blockage']['span_m']} periodic span: {d('tunnel.blockage')} blockage = "
             f"{N['tunnel.blockage']['frontal_area_m2']} frontal area / {N['tunnel.blockage']['cross_section_m2']}) at Re "
             f"{d('re')}: they are not open-road values and not comparable with a real F1 car's figures (the sphere check "
             "below shows the same kind of tunnel reading its sphere's drag high).",
             f"- Compute: {d('wall_time')} min for the forces ({d('steps')} steps on {d('cores')} CPU cores); the smoke is a "
             f"further {d('smoke_run.wall_time')}-min run (steps {d('smoke_run.steps')}, {d('smoke_run.threads')} threads, "
             f"a snapshot every {N['smoke_run.steps']['snapshot_every']} steps), {d('compute_total_minutes')} min in all.",
             f"- The equation on screen is the textbook BGK form with one relaxation time; the run uses {d('collision')} "
             f"collision with a per-cell Smagorinsky relaxation time ({d('les_model')}), plus Bouzidi walls, a rolling road "
             "and rotating wheels.",
             ("- The sphere check (B6) tests" if on("b6.check") else "- The sphere check (not on screen: B6 shows the car-grid "
              "card) tests") + f" the local-refinement code: a sphere at Re {d('sphere.re')} with a local "
             f"{d('sphere.refine_factor')} block vs the same sphere on a grid refined {d('sphere.refine_factor')} everywhere, "
             f"{d('sphere.err_local_abs')} apart (coarse grid {d('sphere.err_coarse_abs')}). It is not a check of the sphere's "
             "true drag (all three grids read high: tunnel blockage), and the car run does not use local refinement: "
             f"it is a uniform {d('grid')} grid. The check ran on {d('sphere.run_date')}; "
             + (f"re-run on the current solver ({str(N['sphere.head_rerun']['value']['commit'])[:7]}): "
                f"{N['sphere.head_rerun']['display']}."
                if N.get("sphere.head_rerun", {}).get("value", {}).get("status") == "final" else "not re-run since."),
             ("- The floor (B5): the underside" if on("b5.claim1") else
              "- The floor (not on screen: the B5 floor line is switched off; usable in the post with these caveats): the underside")
             + " is in no more suction than the top of the car (local far field: "
             f"underside median {sgn(N['cp_local.floor_underside_median']['value'], 3)} vs body top "
             f"{sgn(N['cp_local.floor_underside_median']['body_up'], 3)}), and the air "
             f"under it moves at {N['u.under_floor_s40']['value']:.2f} u0 (Size 30: {N['u.under_floor_s40']['size30']:.2f}), "
             f"so there is no ground-effect venturi. The gap is about {N['u.under_floor_s40']['median_gap_cells']:.0f} cells "
             "tall between a road moving at u0 and a fixed floor, where plain shear alone would average half the road speed. "
             f"The floor still makes a little downforce (re-referenced Cl {sgn(fl['range_all_defs_s40'][0], 3)} .. "
             f"{sgn(fl['range_all_defs_s40'][1], 3)} on Size 40); the comparison is tested on Size 40 only.",
             ("- The wings (B5, on screen: '" + ct("b5.claim2") + "'): " if on("b5.claim2") else "- The wings (not on screen): ")
             + f"front + rear Cl is {N['claim.wings_no_net_downforce']['how'].split('(')[1].rstrip(')')} over both "
             f"grids and every pressure reference: no net downforce. The rear wing alone makes a little "
             f"({N['part_cl.rear_wing']['display3']}). The front wing's lift depends on the grid "
             f"({N['part_cl.front_wing']['display3']} on Size 40, {sgn(s30.get('parts_cl', {}).get('front_wing', float('nan')), 3)} "
             f"on Size 30), so the net is {N['wings_net_cl']['display']} on one grid and {N['size30.wings_net_cl']['display']} on the "
             "other: the sign holds, the size does not. The wings are only about "
             f"{N['chord_re.front_wing']['thickness_cells']} cells thick (chord Re {d('chord_re.rear_flap')}-{d('chord_re.front_wing')})."
             + (f" The claim is for Re {d('re')}: the two rejected higher-Re attempts (numerically invalid) gave net wing "
                f"downforce ({d('rejected_higher_re.wings_cl')}; see the B5 caveats)."
                if "rejected_higher_re.wings_cl" in N else ""),
             "- The colours on the car (B5) are pressure relative to the air around the car (Cp minus the local far-field "
             f"Cp, range {d('cp_local.range')}), not relative to the inlet.",
             ] + ([f"- The smoke is white dye moved by the velocity snapshots of that continuation run (steps "
                   f"{d('smoke_run.steps')}, one every {N['smoke_run.steps']['snapshot_every']} steps; smoke/final/gen_smoke.py "
                   f"read {d('smoke_run.snapshots_used')} of them for the {NFRAMES} frames and their pre-roll). It shows the flow "
                   "of the same case (Size 40, Re " + d("re") + ", continued from the force run's last checkpoint); it is "
                   "not what the forces are computed from."] if "smoke_run.snapshots_used" in N else [])
    return lines


def _span_md(fr):
    """'a-b (fully on c-d)' from a text.json frames dict (the headline wraps round the loop)."""
    a, b = fr["fade_in"][0], fr["fade_out"][1]
    span = f"{a}-{b}" if a <= b else f"0-{b} and {a}-{NFRAMES - 1}"
    return f"{span} (fully on {fr['full'][0]}-{fr['full'][1]})"


def _log_summary(run):
    """The 'summary {...}' line of a car_run.py run.log (None if there is none)."""
    p = run / "run.log"
    if not p.is_file():
        return None
    for ln in p.read_text().splitlines():
        if ln.startswith("summary "):
            return json.loads(ln[len("summary "):])
    return None


def run_sources_md(text, readout):
    """fix4: each run figure the video or the post uses, with the file it is read from, the script that wrote that
    file, and whether the run's own log says the same (read here; nothing typed)."""
    d = lambda k: N[k]["display"]
    car_run, smoke_run = RUNS.parent / "car_run.py", RUNS.parent / "smoke_run.py"
    scr = lambda p: f"`{rel(p)}`" + ("" if p.is_file() else " (not found here)")
    shown = {}
    for e in text["elements"]:
        for k in e["number_keys"]:
            if N[k]["display"] and N[k]["display"] in e["text"]:
                shown.setdefault(k, []).append(e["id"])
    if on("b4.readout") and readout["frames"] and d("steps") in readout["frames"][-1]["step_text"]:
        shown.setdefault("steps", []).append("b4 readout ('" + readout["frames"][-1]["step_text"] + "')")
    os_ = lambda k: ", ".join(shown[k]) if k in shown else "no"
    s40 = _log_summary(RUN)
    same = lambda ok: "same" if ok else "DIFFERS"
    v = lambda k: N[k]["value"]
    chk40 = (lambda f: same(f(s40)) if s40 else "no summary line in run.log")
    rows = [
        ("Re on the car length", d("re"), f"`{rel(RUN / 'summary.json')}` re_L", scr(car_run), os_("re"),
         chk40(lambda s: float(s["re_L"]) == float(v("re")))),
        ("Grid", f"{d('grid')} = {N['cells']['display_exact']} cells ({d('cells')}), 1 cell = {d('cell_size')}",
         "summary.json dims, cells", scr(car_run), os_("cells"),
         chk40(lambda s: list(s["dims"]) == list(v("grid")) and int(s["cells"]) == int(v("cells")))),
        ("Steps (force run)", f"{d('steps')}, forces averaged over steps {d('avg_window')}", "summary.json steps_done, avg_from",
         scr(car_run), os_("steps"),
         chk40(lambda s: int(s["steps_done"]) == int(v("steps")) and int(s["avg_from"]) == int(v("avg_window")[0]))),
        ("Wall time (force run)", f"{N['wall_time']['display_seconds']} = {d('wall_time')} min ({d('s_per_step')} per step)",
         "summary.json wall_s", scr(car_run), os_("wall_time"), chk40(lambda s: float(s["wall_s"]) == float(v("wall_time")))),
        ("Hardware", f"{d('cores')} CPU cores (the CPU model was not recorded)",
         "summary.json host.cores (os.cpu_count() in the run)", scr(car_run), os_("cores"),
         chk40(lambda s: int(s["host"]["cores"]) == int(v("cores"))))]
    if N.get("smoke_run.wall_time"):
        lg = RUN_SMOKE / "run.log"
        m = re.search(r"done: ok; (\d+) steps in (\d+) s", lg.read_text()) if lg.is_file() else None
        a, b = v("smoke_run.steps")
        chk = (same(int(m.group(1)) == b - a and int(m.group(2)) == round(v("smoke_run.wall_time")))
               + f" ('{m.group(0)}')") if m else "no 'done' line in run.log"
        rows.append(("Smoke continuation (moves the smoke on screen)",
                     f"steps {d('smoke_run.steps')}, {N['smoke_run.wall_time']['display_seconds']} = {d('smoke_run.wall_time')} min, "
                     f"{d('smoke_run.threads')} threads, a snapshot every {N['smoke_run.steps']['snapshot_every']} steps",
                     f"`{rel(RUN_SMOKE / 'run_info.json')}` sessions[].wall_s, numba_threads (NUMBA_NUM_THREADS; the script "
                     "records no core count)", scr(smoke_run), "no", chk))
        rows.append(("Both runs", f"{d('compute_total_minutes')} min", "the two rows above", "", "no", ""))
    e30 = N["size30"]["value"]
    if e30.get("status") == "final":
        s30 = _log_summary(RUN30)
        rows.append(("Second grid (Size 30, the grid check)",
                     f"{' × '.join(str(x) for x in e30['dims'])}, {e30['steps']:,} steps, {e30['wall_s'] / 60:.0f} min",
                     f"`{rel(RUN30 / 'summary.json')}`", scr(car_run), "no",
                     (same(int(s30["steps_done"]) == int(e30["steps"]) and float(s30["wall_s"]) == float(e30["wall_s"]))
                      if s30 else "no summary line in run.log")))
    if N.get("sphere.err_local_abs"):
        # fix5 TV-4: the sphere check (the on-screen 0.3%) with the script that wrote validate_refinement.json; the
        # script's name is read from validate_refinement_head_source.json (the re-run of the same script)
        how = json.loads(VAL_HEAD_SRC.read_text()).get("how", "") if VAL_HEAD_SRC.is_file() else ""
        m = re.search(r"(tools/[\w./-]+\.py)", how)
        writer = f"`{m.group(1)}` (Aero repo)" if m else "not recorded"
        rows.append(("Sphere check (local refinement vs refining everywhere)",
                     f"Re {d('sphere.re')}: local {d('sphere.refine_factor')} block vs uniform {d('sphere.refine_factor')} "
                     f"{d('sphere.err_local_abs')} apart (coarse grid {d('sphere.err_coarse_abs')})",
                     f"`{rel(VAL_JSON)}` runs.*.cd", writer, os_("sphere.err_local_abs"),
                     "same (the table in " + f"`{rel(VAL_LOG)}`, to its printed rounding)" if N.get("sphere.log_table")
                     else "not compared"))
    out = ["", "### Where each run figure comes from", "",
           "'read from' is the file compute_numbers.py reads; 'written by' the script that wrote it; 'log' compares it with "
           f"the run's own log (`{rel(RUN / 'run.log')}` summary line, `{rel(RUN_SMOKE / 'run.log')}` last line).", "",
           "| figure | value | read from | written by | on screen | log |", "|---|---|---|---|---|---|"]
    out += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |" for r in rows]
    return out


def onscreen_md(text, readout):
    """fix4: what the video shows, beat by beat, from text.json and readout.json (groups that are off draw nothing)."""
    rows = [(e["frames"]["full"][0], e["beat"], e["id"], _span_md(e["frames"]), f"{e['size_px']} px",
             e["text"].replace("\n", " / ") + (" (drawn as numbers/equation.png)" if e["id"] == "b3.equation" else ""))
            for e in text["elements"]]
    if on("b4.readout") and readout["frames"]:
        fr = {"fade_in": readout["fade_in"], "full": readout["frames_range"], "fade_out": readout["fade_out"]}
        f0, fl = readout["frames"][0], next(f for f in readout["frames"] if f["phase"] == "final")
        rows.append((fr["full"][0], "B4", "b4.readout", _span_md(fr), f"{readout['layout_suggestion']['line_text']['size_px']} px",
                     f"counts from '{f0['line_text']}' / '{f0['step_text']}' (frame {f0['frame']}) to '{fl['line_text']}' / "
                     f"'{fl['step_text']}' (frames {readout['final_frames'][0]}-{readout['final_frames'][1]})"))
    rows.sort(key=lambda r: (r[0], r[2]))
    return (["", "## On screen, beat by beat", "",
             f"Read from text.json and readout.json ({FPS} fps, {NFRAMES} frames). Frames are fade in to fade out. Groups that are "
             "off draw nothing and are not listed. The 3D layers (road, car, the 'Air' arrow, smoke) carry no text.", "",
             "| beat | element | frames | size | text |", "|---|---|---|---|---|"]
            + [f"| {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |" for r in rows])


def rejected_wings_md():
    """fix5 TV-2: the B5 caveat that the wings line is for Re 2,750 (numbers.json rejected_higher_re.wings_cl)."""
    e = N.get("rejected_higher_re.wings_cl")
    if not e:
        return []
    v = e["value"]
    r55, r27, r11 = v["re5500"], v.get("re2750_same_window"), v.get("re11000")
    return [f"- The claim is for Re {N['re']['display']}. The solver's only data at higher Re are the two rejected attempts "
            "(see 'The run': both fail the run's validity check, numerical noise in the incoming air, so they are weak "
            f"evidence), and both show net wing downforce: Re {r55.get('re', 5500):,.0f} front + rear {sgn(r55['net'], 3)} (front "
            f"{sgn(r55['front'], 3)}, rear {sgn(r55['rear'], 3)}; steps {r55['steps'][0]:,}–{r55['steps'][1]:,}, its "
            "summary.json parts_cl)"
            + (f", Re 11,000 {sgn(r11['net'], 3)} (all {r11['steps'][1]:,} steps of the aborted run)" if r11 else "")
            + (f"; the Re {N['re']['display']} run over the same steps {r27['steps'][0]:,}–{r27['steps'][1]:,} gives "
               f"{sgn(r27['net'], 3)}, so the averaging window alone does not flip the sign" if r27 else "")
            + ". Not on screen: the persistent 'Re' tag scopes the line; in the post, say it is for Re "
            f"{N['re']['display']}."]


def b5_md(text):
    """fix4: the B5 line on screen, the values it rests on and its caveats; a B5 claim that is off is marked so."""
    d = lambda k: N[k]["display"]
    els = {e["id"]: e for e in text["elements"]}
    out = ["", "## B5 (from frame 416): the claim on screen and what it rests on", ""]
    w, fw, rw, bw = (N["claim.wings_no_net_downforce"], N["part_cl_local.front_wing"], N["part_cl_local.rear_wing"],
                     N["bar.wings"])
    s30 = N["size30"]["value"].get("parts_cl", {})
    key = (f", with the colour key '{els['b5.cp_key.low']['text']}' / '{els['b5.cp_key.high']['text']}' under it"
           if "b5.cp_key.low" in els else "")
    rng = lambda r: f"{sgn(r[0], 3)} .. {sgn(r[1], 3)}"
    if "b5.claim2" in els:
        e = els["b5.claim2"]
        out += [f"- On screen: '{e['text']}' (b5.claim2, {e['size_px']} px, one line) on frames {_span_md(e['frames'])}{key}.",
                f"- Test: claim.wings_no_net_downforce = {w['display']}: {w['how']}; {len(w['values'])} values in numbers.json. "
                "compute_numbers.py lays the line out only while this test is true (CLAIM_TESTS).", "",
                "| wing Cl | Size 40, inlet ref (solver) | Size 40, 5 local far-field refs | Size 30, inlet ref (solver) | Size 30, 5 local far-field refs |",
                "|---|---|---|---|---|",
                f"| front wing | {N['part_cl.front_wing']['display3']} | {rng(fw['range_all_defs_s40'])} | "
                f"{sgn(s30.get('front_wing', float('nan')), 3)} | {rng(fw['range_all_defs_s30'])} |",
                f"| rear wing | {N['part_cl.rear_wing']['display3']} | {rng(rw['range_all_defs_s40'])} | "
                f"{sgn(s30.get('rear_wing', float('nan')), 3)} | {rng(rw['range_all_defs_s30'])} |",
                f"| front + rear | {N['wings_net_cl']['display3']} | {rng(bw['range_s40_all_defs'])} | "
                f"{sgn(N['size30.wings_net_cl']['value'], 3)} | {rng(bw['range_s30_all_defs'])} |", "",
                "Caveats (none of them on screen):",
                f"- The rear wing alone makes a little downforce: {N['part_cl.rear_wing']['display3']} (Size 40, solver), "
                f"{sgn(rw['value'], 3)} against the local far field; Size 30 {sgn(s30.get('rear_wing', float('nan')), 3)}. The line "
                "is about the net of the two wings, not each wing.",
                f"- The front wing's lift depends on the grid: {N['part_cl.front_wing']['display3']} on Size 40, "
                f"{sgn(s30.get('front_wing', float('nan')), 3)} on Size 30 "
                f"({s30.get('front_wing', float('nan')) / N['part_cl.front_wing']['value']:.1f}x). So the net is "
                f"{N['wings_net_cl']['display']} on one grid and {N['size30.wings_net_cl']['display']} on the other: the sign holds "
                "on both grids, the size does not. The wings are coarse on this grid: chord "
                f"{N['chord_re.front_wing']['chord_cells']} / {N['chord_re.rear_main']['chord_cells']} / "
                f"{N['chord_re.rear_flap']['chord_cells']} cells (front / rear main / flap), about "
                f"{N['chord_re.front_wing']['thickness_cells']} cells thick, chord Re {d('chord_re.front_wing')} / "
                f"{d('chord_re.rear_main')} / {d('chord_re.rear_flap')}. The result is for this car at Re {d('re')} on these "
                "grids, not for a real F1 wing."]
        out += rejected_wings_md()
        out += [f"- The line does not read the colours: they are surface Cp minus the local far-field Cp (range "
                f"{d('cp_local.range')}), shown with the key; the claim is the wings' integrated force (history.npz parts and "
                "the re-referenced sums in the table)."]
    if "b5.claim1" in els:
        e = els["b5.claim1"]
        c = N["claim.no_ground_effect_suction"]
        out += [f"- On screen: '{e['text'].replace(chr(10), ' ')}' (b5.claim1, {e['size_px']} px) on frames {_span_md(e['frames'])}"
                + ("" if "b5.claim2" in els else key) + ".",
                f"- Test: claim.no_ground_effect_suction = {c['display']}: {c['how']}. Tested on Size 40 only."]
    for g, k in (("b5.claim1", "claim.no_ground_effect_suction"), ("b5.claim2", "claim.wings_no_net_downforce")):
        if not on(g):
            c = N[k]
            out.append(f"- Not on screen ({g} is off): the line '{ct(g).replace(chr(10), ' ')}' Its test is still computed: "
                       f"{k} = {c['display']}: {c['how']}."
                       + (" It is tested on Size 40 only and the viewer never sees the floor; for the post only, with the "
                          "caveats in 'For the post'." if g == "b5.claim1" else ""))
    return out


def write_md(text, readout, st, dest=HERE):
    d = lambda k: N[k]["display"]
    on_screen = []
    for e in text["elements"]:
        for k in e["number_keys"]:
            on_screen.append((e["id"], k))
    rej = N["rejected_higher_re"]["value"]
    bars = text["bars"]
    lines = ["# Aero F1 video: numbers", "",
             "Generated by `compute_numbers.py` (re-runnable). Every value below is read or computed from the files "
             "named; nothing is typed by hand except the stated assumptions for the real-car comparison."
             ] + onscreen_md(text, readout) + b5_md(text) + ["",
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
             f"- Hardware: {d('cores')} CPU cores, as the run recorded (summary.host). The CPU model was not recorded.",
             f"- Upstream noise at the end {d('upstream_noise_final')} (limit 3%)",
             f"- Higher Re was tried and rejected: Re 5,500 ({rej.get('re5500')}) and Re 11,000 ({rej.get('re11000')}; "
             f"last |u|max/u0 {rej.get('re11000_last_umax_over_u0')}): numerical noise in the incoming air."
             ] + run_sources_md(text, readout) + ["",
             "## Forces (steps " + d("avg_window") + ")", "",
             f"- Cd {d('cd')} ({N['cd']['display3']}, {d('cd_ci95')} 95%), Cl {d('cl')} ({N['cl']['display3']}, "
             f"{d('cl_ci95')} 95%): **{d('cl_word')}**",
             f"- Halves: Cl {d('cl_halves')}, Cd {d('cd_halves')}",
             "", "### Per-part split: two pressure references", "",
             "The solver's per-part forces (summary.json `parts_cl`) measure pressure against the inlet plane (x index 1, "
             f"`solver3d._rho_inf`). The tunnel is confined ({N['tunnel.blockage']['height_m']} slip ceiling, "
             f"{N['tunnel.blockage']['span_m']} periodic span, {d('tunnel.blockage')} blockage = "
             f"{N['tunnel.blockage']['frontal_area_m2']} / {N['tunnel.blockage']['cross_section_m2']}) and its "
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
              f"({N['claim.wings_no_net_downforce']['how'].split('(')[1].rstrip(')')}"
              + ("; the B5 line on screen" if on("b5.claim2") else "") + "); the body and the wheels lift.",
              f"- What rests on Size 40 only (Size 30: under-floor speed and floor Cl only): the floor claim"
              + ("" if on("b5.claim1") else " (not on screen: b5.claim1 is off)") + ", test "
              f"claim.no_ground_effect_suction = {d('claim.no_ground_effect_suction')}: "
              f"{N['claim.no_ground_effect_suction']['how']}. The surface-pressure comparison exists only for Size 40 "
              "(assets/build_assets.py, from the Size-40 mean_fields); Size 30 has the under-floor speed "
              f"({N['u.under_floor_s40']['size30']:.2f} u0) and the re-referenced floor Cl "
              f"({sgn(N['part_cl_local.floor+diffuser']['range_all_defs_s30'][0], 3)} .. "
              f"{sgn(N['part_cl_local.floor+diffuser']['range_all_defs_s30'][1], 3)}), which agree with it but do not test it.",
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
              f"uniform {d('sphere.refine_factor')} grid (Cd {d('sphere.cd_fine')}); on screen as "
              + (f"'{ct('b6.check').replace(chr(10), ' ')}'" if on("b6.check") else "nothing (group b6.check is off)"),
              f"- Cost per tunnel step vs coarse: local {d('sphere.cost_local')}, uniform {N['sphere.cost_uniform']['display1']} "
              f"({d('sphere.cost_uniform')}, for the post); local is {d('sphere.local_vs_uniform')} cheaper than uniform",
              "- 'grid error' = difference from the uniformly refined grid, not from the true sphere drag: all three grids give "
              "Cd 1.28-1.36, about 18-25% above the unconfined Re-100 value (~1.09), plausibly the 14/48 tunnel blockage.",
              f"- The check ran on {d('sphere.run_date')} (file time) with plain bounce-back and no LES (the multiblock solver "
              "refuses Bouzidi); it tests the refinement, not the car run's boundary or turbulence model. The car run itself "
              "is a uniform grid.",
              sphere_head_md(),
              "", "## Second grid (Size 30, 288 x 60 x 96)", ""] + size30_md() + post_md() + [
              "", "## Wording notes (for review)", "",
              f"- The equation is the textbook BGK form ("
              + ("the context line says so" if on("b3.context") else "the context line that said so is switched off, so on "
                 "screen it stands as the lattice Boltzmann update without the 'BGK form' qualifier")
              + f"); the run uses {d('collision')} collision with a "
              f"local Smagorinsky relaxation time ({d('les_model')}), i.e. tau varies per cell.",
              f"- B2 no longer shows 'Mach {d('mach_lattice')}' (lattice Mach; real air at that Mach is "
              f"{d('lattice_mach_as_real_speed')}, which would contradict Re {d('re')}).",
              "- B5 claims on screen: " + (" and ".join(
                  [f"'{ct('b5.claim1').replace(chr(10), ' ')}' (Size 40: underside no lower than the top, both references; "
                   "Size 30: under-floor speed and floor Cl only)"] * on("b5.claim1")
                  + [f"'{ct('b5.claim2').replace(chr(10), ' ')}' (both grids, every reference)"] * on("b5.claim2")) or "none")
              + ". '82%' and 'wings net +0.02' were dropped (reference / grid dependent)."
              + ("" if on("b5.claim2") else f" Switched off but still true: '{ct('b5.claim2')}' (both grids, every reference).")
              + ("" if on("b5.claim1") else f" Switched off (not on screen): '{ct('b5.claim1').replace(chr(10), ' ')}' "
                 f"(claim.no_ground_effect_suction = {d('claim.no_ground_effect_suction')}; Size 40 only, and the viewer never sees the floor)."),
              "- Cl " + d("cl") + " is not grid-converged (Size 30: +0.49); the lift sign and the wings claim hold on both "
              "grids, the floor claim is tested on Size 40 only, the second decimal does not hold."
              if N["size30"]["value"].get("status") == "final" else "- Size-30 check pending.",
              f"- B4's counter replays the force run's history (running mean of steps k/2..k). The smoke on screen at the "
              f"same time is not that run: it is moved by the snapshots of the continuation {rel(RUN_SMOKE)} (steps "
              f"{d('smoke_run.steps')}, {d('smoke_run.wall_time')} min on {d('smoke_run.threads')} threads), so the B4 "
              f"caption's {d('wall_time')} min is the force run's alone (both: {d('compute_total_minutes')} min). "
              + (f"The note line says '{ct('b4.readout.note_counting')}' while it counts." if on("b4.readout.note") else
                 "The note line that said it replays the history is switched off: on screen the counter only shows the "
                 "running estimate with its step number"
                 + (", and the line says 'mean'." if "mean" in copytext.raw(COPY, "b4.readout.line") else
                    ", so nothing on screen says the values are means.")),
              (f"- The force at step {LAST_STEP['step']:,} itself is not the number shown next to 'step {LAST_STEP['step']:,}': "
               f"Cl {sgn(LAST_STEP['cl'])}, and Cd alternates {LAST_STEP['cd_last10'][0]:.2f}-{LAST_STEP['cd_last10'][1]:.2f} "
               f"over the last 10 steps; the line shows the mean of the second half of the run (Cd {d('cd')}, Cl {d('cl')}).")
              if LAST_STEP else "- (force at the last step: not computed)",
              "- Switched off (copy.json groups, enabled false): " + (", ".join(g for g in GROUP_DEFS if not on(g)) or "none")
              + ". Their entries stay in copy.json; on screen now: " + ", ".join(g for g in GROUP_DEFS if on(g)) + ".",
              "", "## On-screen numbers", "",
              "Every key an on-screen element uses: 'on screen' = its display string is drawn in that element; "
              "'not on screen (backing)' = the words rest on it but it is not printed.", "",
              "| element | key | value | on screen | source | how |", "|---|---|---|---|---|---|"]
    els_by_id = {e["id"]: e for e in text["elements"]}
    # fix4: the values a claim's words rest on beyond its test key (numbers.md only; text.json is unchanged)
    md_backing = {"b5.claim2": ["part_cl.front_wing", "part_cl.rear_wing", "wings_net_cl", "size30.wings_net_cl", "bar.wings"]}
    extra = set()
    for eid in md_backing:
        if eid in els_by_id:
            at = max([i for i, (e2, _) in enumerate(on_screen) if e2 == eid], default=len(on_screen) - 1) + 1
            for k in md_backing[eid]:
                if (eid, k) not in on_screen and k in N:
                    on_screen.insert(at, (eid, k))
                    extra.add((eid, k))
                    at += 1
    for eid, k in on_screen:
        drawn = N[k]["display"] != "" and N[k]["display"] in els_by_id[eid]["text"]
        val = (N[k].get("display3") or sgn(N[k]["value"], 3)) if (eid, k) in extra else N[k]["display"]
        lines.append(f"| {eid} | {k} | {val} | {'on screen' if drawn else 'not on screen (backing)'} | "
                     f"{N[k]['source']} | {N[k]['how']} |")
    lines += ([f"| b4 readout | cd, cl, steps | per frame | on screen | {readout['source']} | {readout['estimate_rule']} |"] * on("b4.readout")
              + [f"| b4 readout note (final frames) | avg_window | mean of steps {d('avg_window')} | on screen | {N['avg_window']['source']} | {N['avg_window']['how']} |"] * on("b4.readout.note")
              + [f"| b5 bars (lengths) | bar.* | no numbers | bar lengths only | {N['bar.floor']['source']} | {N['bar.floor']['how']} (local reference) |"] * on("b5.bars")) + [
              f"| voxel still | voxel.cell_mm | {d('voxel.cell_mm')} | on the still | {N['voxel.cell_mm']['source']} | {N['voxel.cell_mm']['how']} |",
              f"| voxel still | voxel.mesh_mm | {d('voxel.mesh_mm')} | on the still | {N['voxel.mesh_mm']['source']} | {N['voxel.mesh_mm']['how']} |",
              f"| voxel still | voxel.surface_cells | {d('voxel.surface_cells')} | on the still | {N['voxel.surface_cells']['source']} | {N['voxel.surface_cells']['how']} |",
              f"| voxel still | voxel.wall_points | {d('voxel.wall_points')} | on the still | {N['voxel.wall_points']['source']} | {N['voxel.wall_points']['how']} |",
              f"| voxel still | voxel.wall_point_median_mm | {d('voxel.wall_point_median_mm')} | on the still | {N['voxel.wall_point_median_mm']['source']} | {N['voxel.wall_point_median_mm']['how']} |",
              ""]
    (dest / "numbers.md").write_text("\n".join(lines))

    # fix4: exactly three options for the post, each filled from numbers.json; option 3 only while its facts hold
    lifts = N["cl"]["value"] > 0 and N["cl_word"]["display"] == ct("word.lift")
    wings = N["claim.wings_no_net_downforce"]["value"] is True
    s30v = N["size30"]["value"]
    hl = ["# Headline options for the post (each supported by numbers.json)", "",
          f"Exactly three. The car makes {d('cl_word')} (Cl {d('cl')}), so none claims downforce for the whole car, and none "
          f"says it matches a real F1 car (the run is at Re {d('re')}; a real F1 car at {d('real_f1.speeds_kmh')} is at Re "
          f"{d('real_f1.re_range')}). Every number is a numbers.json display string filled in by compute_numbers.py.", "",
          f"1. **{text['headline_verbatim']}** (the user's; on screen in B1)",
          "   - claims nothing numeric.",
          f"2. **I wrote a wind tunnel from scratch: {d('cells')} cells, {d('steps')} steps, {d('wall_time')} minutes "
          f"on {d('cores')} CPU cores.**",
          f"   - cells, steps, wall_time, cores ({rel(RUN / 'summary.json')}, written by car2/car_run.py). The minutes are the "
          f"force run's; the smoke in the video comes from a further {d('smoke_run.wall_time')}-minute run "
          f"({d('compute_total_minutes')} minutes in all).",
          (f"3. **My simulated F1 car makes {d('cl_word')} at Re {d('re')}: Cd {d('cd')}, Cl {d('cl')}, and its wings make no "
           "net downforce.**" if lifts and wings else
           "3. (not available: it needs the mean Cl to be lift and claim.wings_no_net_downforce to be true)"),
          f"   - cd, cl (mean of steps {d('avg_window')}, history.npz), re (summary.json), claim.wings_no_net_downforce "
          f"({N['claim.wings_no_net_downforce']['how'].split('(')[1].rstrip(')')}, both grids, every pressure reference). "
          f"Cd and Cl are the Size-40 values; on Size 30 they are {s30v.get('cd', float('nan')):.2f} and "
          f"{sgn(s30v.get('cl', float('nan')))}: the lift sign holds on both grids, the second decimal of Cl does not. The rear "
          f"wing alone makes a little downforce ({N['part_cl.rear_wing']['display3']}). Cd and Cl are for this confined "
          f"tunnel ({d('tunnel.blockage')} blockage) at Re {d('re')}, not open-road or real-car values"
          + (f"; 'no net downforce' is for Re {d('re')} (the rejected higher-Re attempts, numerically invalid, gave net "
             f"wing downforce: {d('rejected_higher_re.wings_cl')})"
             if "rejected_higher_re.wings_cl" in N else "") + ".",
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
        el = els.get(k) or next((x for x in text["elements"] if x.get("copy_key") == k), None)
        gs = groups_of_entry(k)
        if gs and not any(on(g) for g in gs):
            shown = "switched off (copy.json groups: " + ", ".join(gs) + ")"
        elif el is not None:
            shown = f"frames {frames_of(el['frames'])}, {el['size_px']} px"
            off = [g for g in gs if not on(g)]
            if off:
                shown += " (also used by " + ", ".join(off) + ", switched off)"
        elif k.startswith("b4.readout."):
            shown = f"frames {frames_of(ro_fr)}, {ro['line_text']['size_px']} px (line, step), {ro['note_text']['size_px']} px (note)"
        elif k.startswith("b5.bar_label.") and "b5.bar_label.whole_car" in els:
            shown = f"frames {frames_of(els['b5.bar_label.whole_car']['frames'])}"
        used = [p for p in copytext.placeholders(copytext.raw(COPY, k)) if p in vals]
        vnow = ", ".join(f"{{{p}}} = '{vals[p]}'" for p in used)
        rows.append(f"| `{k}` | {e.get('layer', '')} | {shown} | {filled.replace(chr(10), ' / ')} | {vnow} |")
    lines = ["# copy.json: what each entry shows now", "",
             "Generated by `numbers/compute_numbers.py` on every run (do not edit; edit `copy.json`). Frames are video",
             "frames (fade in to fade out); sizes are the font size in px. Entries without frames are drawn elsewhere",
             "(the sparkline label by render/compose.py, `unit.*` / `word.*` inside other entries' values, `voxel.*`",
             "on the voxel still). 'switched off' = every group that shows the entry is off in copy.json `groups`.", "",
             "Groups now: " + ", ".join(f"{g} {'on' if on(g) else 'OFF'}" for g in GROUP_DEFS) + ".", "",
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
    N.pop("cpu_model", None)                 # fix5 TV-1: the VM this script ran on, not the run's (no longer kept)
    rejected_wing_numbers()                  # fix5 TV-2 / TV-3: doc-only entries, computed from the run files / N
    confinement_numbers()
    for k in WORD_DISPLAYS:
        if k in N:
            N[k]["display"] = wd(k, N[k]["value"])
    if "claim.no_ground_effect_suction" in N:            # fix3 T8: the display follows the saved test result
        N["claim.no_ground_effect_suction"]["display"] = claim_display(N["claim.no_ground_effect_suction"]["value"] is True)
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
        sphere_head_numbers()
        smoke_run_numbers(S)
        size30_numbers(S, F)
        rejected_numbers()
        rejected_wing_numbers()
        confinement_numbers()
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
