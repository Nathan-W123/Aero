"""The rolling road: a floor moving with the air, a slip ceiling, a car standing on it."""

import json
from pathlib import Path

import numpy as np
import pytest

from aero.geometry3d.mesh_mask import MeshMask
from aero.geometry3d.stl_prep import prepare_mesh_triangles, scale_and_place_mesh
from aero.lbm.boundary3d import (
    apply_moving_walls_3d,
    apply_rolling_road_3d,
    apply_slip_walls_3d,
    build_surface_links_3d,
)
from aero.lbm.lattice3d import D3Q19, D3Q27, compute_feq
from aero.lbm.solver3d import Solver3D
from aero.web import server as web

SAMPLES = Path(__file__).resolve().parents[1] / "samples" / "stl"


# ---------------------------------------------------------------------------
# The boundary condition
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lattice", [D3Q19, D3Q27], ids=lambda l: l.name)
def test_road_is_a_moving_floor_under_a_slip_ceiling(lattice):
    """Exactly the moving wall's bottom half and the slip wall's top half."""
    rng = np.random.default_rng(3)
    f = rng.uniform(0.01, 0.1, size=(lattice.Q, 3, 6, 8))
    road, moving, slip = f.copy(), f.copy(), f.copy()
    apply_rolling_road_3d(road, 0.07, lattice=lattice)
    apply_moving_walls_3d(moving, u_bottom=0.07, lattice=lattice)
    apply_slip_walls_3d(slip, lattice=lattice)
    assert np.array_equal(road[:, :, 0, :], moving[:, :, 0, :])
    assert np.array_equal(road[:, :, -1, :], slip[:, :, -1, :])
    assert np.array_equal(road[:, :, 1:-1, :], f[:, :, 1:-1, :])


def _channel(wall, nz=4, ny=16, nx=32, steps=300, **kw):
    s = Solver3D(nz, ny, nx, np.zeros((nz, ny, nx), dtype=bool), omega=1.6, u0=0.05, D=8.0,
                 wall_bc=wall, backend="numpy", **kw)
    s.run(steps=steps, check_every=10 ** 9, verbose=False)
    return s


def test_uniform_flow_over_the_road_stays_uniform_at_floor_and_ceiling():
    """
    The free stream over a floor moving at its own speed has nothing to shear
    against, and the slip ceiling none either: no boundary layer anywhere.
    The same tunnel with no-slip walls grows one on both.
    """
    road = _channel("road")
    _, ux, uy, _ = road.macroscopic()
    profile = ux[:, :, 24].mean(axis=0) / 0.05
    assert np.allclose(profile, 1.0, atol=1e-9)
    assert np.abs(uy).max() < 1e-9

    noslip = _channel("noslip")
    _, ux, _, _ = noslip.macroscopic()
    profile = ux[:, :, 24].mean(axis=0) / 0.05
    assert profile[0] < 0.05 and profile[1] < 0.6                # the floor's boundary layer
    assert profile[-1] < 0.05 and profile[-2] < 0.6              # and the ceiling's


def test_the_road_drags_still_air_and_adds_no_mass():
    """
    Air at rest over the road, periodic in x and z: the floor drags it along
    (the floor row moves at the road's speed, the air above less), the slip
    ceiling holds nothing back -- the profile arrives at it flat -- and the
    moving floor adds no mass.  (The density here stays uniform along the
    walls; where it varies, these on-node walls are not exactly
    conservative -- see apply_rolling_road_3d.)
    """
    nz, ny, nx = 4, 16, 16
    s = Solver3D(nz, ny, nx, np.zeros((nz, ny, nx), dtype=bool), omega=1.2, u0=0.05, D=8.0,
                 wall_bc="road", streamwise_bc="periodic", backend="numpy")
    zero = np.zeros((nz, ny, nx))
    s.f = np.ascontiguousarray(compute_feq(np.ones_like(zero), zero, zero, zero, D3Q19))
    m0 = s.f.sum()
    s.run(steps=400, check_every=10 ** 9, verbose=False)
    assert abs(s.f.sum() - m0) / m0 < 1e-12
    _, ux, _, _ = s.macroscopic()
    row = ux.mean(axis=(0, 2)) / 0.05
    assert row[0] == pytest.approx(1.0, abs=1e-6)
    shear = np.diff(row)
    assert np.all(shear < 0) and 0.5 < row[1] < 1.0
    assert abs(shear[-1]) < 0.1 * abs(shear[0])


# ---------------------------------------------------------------------------
# A body standing on the floor
# ---------------------------------------------------------------------------

def _block_on_floor(nz=12, ny=12, nx=24):
    solid = np.zeros((nz, ny, nx), dtype=bool)
    solid[4:8, 0:3, 8:13] = True
    return solid


def test_no_link_reaches_through_the_floor():
    """
    A cell on the floor beside a body standing on it once linked to the body
    through the floor (clamped neighbour indices): links that only added the
    floor's own reflection to the body's force, all pointing down.
    """
    solid = _block_on_floor()
    links, _ = build_surface_links_3d(solid)
    ey = D3Q19.E[links[:, 0], 1]
    assert not np.any((links[:, 2] == 0) & (ey < 0))
    # a body clear of the walls keeps exactly the links it had
    lifted = np.roll(solid, 4, axis=1)
    links, _ = build_surface_links_3d(lifted)
    counts = np.bincount(links[:, 0], minlength=D3Q19.Q)
    assert np.array_equal(counts, counts[D3Q19.OPP])             # a closed surface


@pytest.mark.parametrize("wall", ["noslip", "slip", "moving"])
def test_a_body_on_the_floor_feels_no_force_from_air_at_rest(wall):
    """
    Momentum exchange sums the absolute pressure.  The floor covers the
    bottom of a body standing on it, so without the covered faces' share the
    air at rest pressed it into the floor by p A (Cl_y = -453 here); a
    balance is zeroed wind-off for the same reason.  The density is not
    rho0, so the pressure added back has to be the one the air is at.
    (The road moves, so its air is never at rest: the runs below cover it.)
    """
    solid = _block_on_floor()
    nz, ny, nx = solid.shape
    s = Solver3D(nz, ny, nx, solid, omega=1.2, u0=0.05, D=3.0, wall_bc=wall,
                 streamwise_bc="periodic", backend="numpy")
    zero = np.zeros(solid.shape)
    s.f = np.ascontiguousarray(compute_feq(np.full(solid.shape, 1.02), zero, zero, zero, D3Q19))
    s.run(steps=3, check_every=10 ** 9, verbose=False)
    for h in (s.Cd_history, s.Cly_history, s.Clz_history):
        assert abs(h[-1]) < 1e-9
    assert max(abs(s._last_cmx), abs(s._last_cmy), abs(s._last_cmz)) < 1e-9


def test_a_body_clear_of_the_walls_takes_no_wall_contact_correction():
    solid = np.roll(_block_on_floor(), 4, axis=1)
    nz, ny, nx = solid.shape
    s = Solver3D(nz, ny, nx, solid, omega=1.2, u0=0.05, D=3.0, wall_bc="road")
    assert s._wall_contact is None
    s = Solver3D(nz, ny, nx, _block_on_floor(), omega=1.2, u0=0.05, D=3.0, wall_bc="road")
    assert s._wall_contact["count"] == 20 and s._wall_contact["lift"][1] == pytest.approx(1 / 3)


def _plate(pitch_deg, nz=8, ny=24, nx=48):
    """A thick flat plate across the stream, its leading edge pitched by ``pitch_deg`` (+ = nose down)."""
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    cx, cy, half_chord = nx / 3.0, ny / 2.0, 7.0
    t = np.tan(np.radians(pitch_deg))
    s = (x - cx)                                    # along the chord, upstream negative
    mid = cy + s * t                                # nose down: the upstream end lower
    return (np.abs(s) <= half_chord) & (np.abs(y - mid) <= 1.0 * np.sqrt(1 + t * t)) & (z >= 1) & (z <= nz - 2)


def test_positive_cl_y_is_a_force_toward_the_ceiling():
    """
    The sign the downforce row relies on.  A plate pitched nose down turns
    the flow up, so the flow pushes it down: Cl_y < 0; nose up, Cl_y > 0.
    (-6.9 and +6.2 at this Re of 5: the two voxelized plates differ a little.)
    """
    cl = {}
    for pitch in (15.0, -15.0):
        solid = _plate(pitch)
        nz, ny, nx = solid.shape
        s = Solver3D(nz, ny, nx, solid, omega=1.6, u0=0.05, D=4.0, wall_bc="slip", backend="numpy")
        s.run(steps=300, check_every=10 ** 9, verbose=False)
        cl[pitch] = float(np.mean(s.Cly_history[-100:]))
    assert cl[15.0] < -0.1 and cl[-15.0] > 0.1


# ---------------------------------------------------------------------------
# Standing a mesh on the road
# ---------------------------------------------------------------------------

def _box(x0, x1, y0, y1, z0, z1):
    c = np.array([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                  (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], dtype=np.float64)
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 4, 7), (0, 7, 3),
             (1, 2, 6), (1, 6, 5), (0, 1, 5), (0, 5, 4), (3, 7, 6), (3, 6, 2)]
    return c[np.array(faces)]


def _wheel(cx, cy, r, z0, z1, n=24):
    """A closed cylinder along z, a vertex at its very bottom."""
    a = 2 * np.pi * np.arange(n) / n - np.pi / 2
    ring = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)
    tris = []
    for k in range(n):
        p, q = ring[k], ring[(k + 1) % n]
        tris += [[(*p, z0), (*q, z0), (*q, z1)], [(*p, z0), (*q, z1), (*p, z1)],
                 [(cx, cy, z0), (*q, z0), (*p, z0)], [(cx, cy, z1), (*p, z1), (*q, z1)]]
    return np.array(tris, dtype=np.float64)


def _toy_car():
    """A body on four wheels, in tunnel axes (x stream, y up, z span); the wheels' bottoms at y = 0."""
    parts = [_box(2.0, 18.0, 1.6, 4.0, 2.0, 8.0)]
    wheels = [(x, z) for x in (4.0, 16.0) for z in ((0.0, 1.8), (8.2, 10.0))]
    parts += [_wheel(x, 1.5, 1.5, *z) for x, z in wheels]
    return np.concatenate(parts), wheels


def test_on_ground_puts_the_lowest_point_on_the_floor_and_nothing_else_moves():
    car, _ = _toy_car()
    car = car - car.reshape(-1, 3).mean(axis=0)
    free, _ = scale_and_place_mesh(car.copy(), 32, 32, 64, 1 / 3, 0.5, 0.5, 0.5)
    ground, _ = scale_and_place_mesh(car.copy(), 32, 32, 64, 1 / 3, 0.5, 0.5, 0.5, on_ground=True)
    assert ground[:, :, 1].min() == 0.0
    assert np.allclose(ground[:, :, [0, 2]], free[:, :, [0, 2]])
    assert np.allclose(np.ptp(ground[:, :, 1]), np.ptp(free[:, :, 1]))


def test_a_car_on_the_road_stands_on_its_tyres():
    """
    Every tyre's contact patch is solid in the floor row, right under its
    lowest point, so there is no fluid between tyre and road; the floor row
    is the body's lowest; and off the road the same mesh floats mid-tunnel.
    """
    car, wheels = _toy_car()
    nz, ny, nx = 32, 32, 64
    kw = dict(triangles=car, fit_frac=0.5, mesh_orient="none")
    solid = MeshMask(on_ground=True, **kw).mark_solid(nz, ny, nx)
    ys = np.nonzero(solid)[1]
    assert ys.min() == 0

    tris, _ = prepare_mesh_triangles(car, nz, ny, nx, fit_frac=0.5, mesh_orient="none", on_ground=True)
    per_wheel = (len(tris) - 12) // 4
    for k in range(4):
        w = tris[12 + k * per_wheel: 12 + (k + 1) * per_wheel].reshape(-1, 3)
        bottom = w[np.argmin(w[:, 1])]
        assert bottom[1] == pytest.approx(0.0, abs=1e-12)
        x, z = int(bottom[0]), int(np.mean(w[:, 2]))
        assert solid[z, 0, x] and solid[z, 1, x]                 # tyre on the road, no gap
    # nothing but the tyres touches the road: the body rides above it
    assert solid[:, 0, :].sum() < 0.2 * solid.any(axis=1).sum()

    floating = MeshMask(**kw).mark_solid(nz, ny, nx)
    assert np.nonzero(floating)[1].min() > 5


# ---------------------------------------------------------------------------
# The web UI
# ---------------------------------------------------------------------------

def _road_sphere(**kw):
    p = {"mode": "3d", "shape": "sphere", "radius": 3, "re": 20, "u0": 0.05, "nx": 32, "ny": 16,
         "nz": 16, "steps": 120, "backend": "numpy", "wall_bc": "road"}
    p.update(kw)
    return p


def _road_cube(**kw):
    info = web._store_mesh("cube_20mm.stl", (SAMPLES / "cube_20mm.stl").read_bytes())
    p = {"mode": "3d", "shape": "mesh", "mesh_id": info["id"], "mesh_size": "6", "nx": "40",
         "ny": "20", "nz": "20", "re": "20", "u0": "0.05", "steps": "120", "backend": "numpy",
         "wall_bc": "road"}
    p.update(kw)
    return p


def test_the_web_ui_offers_the_road_and_builds_it():
    assert "road" in web.WALL_BCS
    solver, label = web._build_solver(_road_sphere())
    assert solver.wall_bc == "road" and "rolling road" in label
    # an analytic shape stays where it was; a mesh stands on the floor
    assert not solver.solid[:, 0, :].any()
    solver, _ = web._build_solver(_road_cube())
    assert solver.wall_bc == "road" and solver.solid[:, 0, :].any()
    off_road, _ = web._build_solver(_road_cube(wall_bc="slip"))
    assert not off_road.solid[:, 0, :].any()
    # the preview is the mask the run uses
    p = _road_cube()
    assert np.array_equal(web._solid_for(p, web._case(p)), solver.solid)


def test_the_road_is_refused_in_2d_with_a_reason():
    p = {"mode": "2d", "shape": "cylinder", "radius": 6, "re": 20, "u0": 0.05, "nx": 80, "ny": 40,
         "wall_bc": "road"}
    with pytest.raises(ValueError, match="3D only"):
        web._build_solver(p)
    assert "3D only" in web._preflight(p)["error"]


def test_refining_round_a_body_on_the_road_is_refused_with_a_reason():
    with pytest.raises(ValueError, match="rolling road"):
        web._build_solver(_road_cube(refine=True, nx="60", ny="30", nz="30"))
    check = web._preflight(_road_cube(refine=True, nx="60", ny="30", nz="30"))["uncertainty"]["refinement"]
    assert check["status"] == "fail" and "rolling road" in check["message"]


@pytest.mark.parametrize("make", [_road_sphere, _road_cube], ids=["sphere", "mesh"])
def test_a_road_run_reports_downforce_and_no_free_air_drag(make):
    job = web.Job(id="t_road_" + make.__name__, params=make())
    web._run_job(job)
    assert job.state == "done", job.error
    c = job.result["coefficients"]
    assert c["downforce"] == pytest.approx(-c["cl"]) and c["downforce_sem95"] == c["cl_sem95"]
    assert abs(c["cl"]) < 5.0                     # the floor no longer reads as a force
    assert job.result["free_air"] is None and job.result["reference"] is None
    u = job.result["uncertainty"]
    assert "road" in u["blockage"]["short"] and "not applied" in u["blockage"]["message"]
    assert "road" not in json.dumps(u["bc_sensitivity"]["message"])
    json.dumps(job.public(), allow_nan=False)


def test_off_the_road_nothing_changes_in_the_results():
    job = web.Job(id="t_road_off", params=_road_sphere(wall_bc="slip"))
    web._run_job(job)
    assert job.state == "done", job.error
    assert "downforce" not in job.result["coefficients"]
    assert job.result["free_air"] is not None and job.result["reference"] is not None


def test_preflight_on_the_road_says_why_there_is_no_free_air_value():
    for p in (_road_sphere(), _road_cube()):
        u = web._preflight(p)["uncertainty"]
        assert "not corrected on the road" in u["blockage"]["short"]
        assert "moving wall" in u["blockage"]["message"]
        assert u["bc_sensitivity"]["status"] == "pass"           # "road" is not an unknown wall
        assert "stability" in u and "domain_length" in u
