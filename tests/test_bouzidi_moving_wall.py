"""
Interpolated (Bouzidi) bounce-back, moving body walls, the per-part force
split, and the fused LES relaxation field.

The channel cases put flat walls between lattice nodes, a fraction of a cell
off them, where plain bounce-back puts the wall half-way along the link
whatever its real place: its error is first order in that offset, Bouzidi's
second.
"""
import numpy as np
import pytest

from aero.lbm import boundary as b2
from aero.lbm import boundary3d as b3
from aero.lbm import les
from aero.lbm.d2q9 import E as E2, OPP as OPP2
from aero.lbm.lattice3d import D3Q19, compute_feq, compute_macroscopic
from aero.lbm.solver3d import Solver3D

NZ, NY, NX = 4, 22, 4
TAU = 0.8
NU = (TAU - 0.5) / 3.0


def _channel(delta):
    """Solid rows y = 0, 1 and NY-2, NY-1; walls at 1 + delta and NY-2 - delta."""
    yy = np.arange(NY, dtype=float)
    yw1, yw2 = 1.0 + delta, (NY - 2) - delta
    solid = np.zeros((NZ, NY, NX), bool)
    solid[:, :2, :] = True
    solid[:, -2:, :] = True
    phi = np.broadcast_to(np.minimum(yy - yw1, yw2 - yy)[None, :, None], (NZ, NY, NX)).copy()
    return solid, phi, yy, yw1, yw2


def _l2(u, ua, fluid):
    return float(np.sqrt(np.sum((u[fluid] - ua[fluid]) ** 2) / np.sum(ua[fluid] ** 2)))


def _channel_solver(solid, phi, *, bouzidi, backend="numba", collision="bgk", **kw):
    return Solver3D(NZ, NY, NX, solid, omega=1.0 / TAU, u0=kw.pop("u0", 0.0), D=1.0,
                    streamwise_bc="periodic", wall_bc="slip", bouzidi=bouzidi,
                    phi=phi if bouzidi else None, backend=backend, ref_area=1.0,
                    collision=collision, **kw)


# ---------------------------------------------------------------------------
# The wall's place along each link
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("delta", [0.1, 0.25, 0.5, 0.75, 0.9])
def test_link_fraction_is_the_walls_place_along_the_link(delta):
    solid, phi, *_ = _channel(delta)
    links, q = b3.build_surface_links_3d(solid, phi)
    assert len(links)
    # every link, straight or diagonal, crosses a flat wall at the same fraction
    assert np.allclose(q, 1.0 - delta, atol=1e-6)


def test_link_fraction_falls_back_to_mid_link_where_mask_and_phi_disagree():
    solid, phi, *_ = _channel(0.25)
    phi = phi.copy()
    phi[:, 1, :] = 0.3                                 # solid row reads as fluid
    links, q = b3.build_surface_links_3d(solid, phi)
    bottom = links[:, 2] < NY // 2
    assert np.allclose(q[bottom], 0.5)
    assert np.allclose(q[~bottom], 0.75, atol=1e-6)


@pytest.mark.parametrize("make", [
    lambda: __import__("aero.geometry3d.sphere", fromlist=["Sphere"]).Sphere(radius=7.3),
    lambda: __import__("aero.geometry3d.box", fromlist=["Box"]).Box(width=9.2, height=6.6, depth=5.4),
    lambda: __import__("aero.geometry3d.cylinder3d", fromlist=["Cylinder3D"]).Cylinder3D(radius=4.4, length=9.1),
])
def test_analytic_sdf_agrees_with_the_mask(make):
    geom = make()
    mask = geom.mark_solid(40, 32, 48)
    phi = geom.sdf_field(40, 32, 48)
    assert np.array_equal(phi <= 0.0, mask)


# ---------------------------------------------------------------------------
# The scheme itself, link by link
# ---------------------------------------------------------------------------

def test_bouzidi_3d_is_the_published_scheme():
    rng = np.random.default_rng(1)
    shape = (D3Q19.Q, 6, 6, 6)
    f_pre = rng.random(shape)
    solid = np.zeros(shape[1:], bool)
    solid[3, 3, 4] = True
    i = int(np.flatnonzero((D3Q19.E == [1, 0, 0]).all(axis=1))[0])      # +x
    o = int(D3Q19.OPP[i])
    links = np.array([[i, 3, 3, 3], [i, 3, 3, 3]], dtype=np.int32)
    for q in (0.3, 0.7):
        f = np.zeros(shape)
        qv = np.array([q, q], dtype=np.float32)
        up = b3.bouzidi_upstream_3d(links, solid)
        b3.apply_bounce_back_bouzidi_3d(f, f_pre, links, qv, upstream=up)
        qd = float(np.float32(q))
        if q < 0.5:
            want = 2 * qd * f_pre[i, 3, 3, 3] + (1 - 2 * qd) * f_pre[i, 3, 3, 2]
        else:
            want = f_pre[i, 3, 3, 3] / (2 * qd) + (1 - 1 / (2 * qd)) * f_pre[o, 3, 3, 3]
        assert f[o, 3, 3, 3] == pytest.approx(want, rel=1e-12)


def test_bouzidi_2d_is_the_published_scheme():
    rng = np.random.default_rng(2)
    f_pre = rng.random((9, 6, 6))
    solid = np.zeros((6, 6), bool)
    solid[3, 4] = True
    i = int(np.flatnonzero((E2 == [1, 0]).all(axis=1))[0])
    o = int(OPP2[i])
    links = np.array([[i, 3, 3]], dtype=np.int32)
    for q in (0.3, 0.7):
        f = np.zeros_like(f_pre)
        qv = np.array([q], dtype=np.float32)
        b2.apply_bounce_back_bouzidi(f, f_pre, links, qv, upstream=b2.bouzidi_upstream(links, solid))
        qd = float(np.float32(q))
        if q < 0.5:
            want = 2 * qd * f_pre[i, 3, 3] + (1 - 2 * qd) * f_pre[i, 3, 2]
        else:
            want = f_pre[i, 3, 3] / (2 * qd) + (1 - 1 / (2 * qd)) * f_pre[o, 3, 3]
        assert f[o, 3, 3] == pytest.approx(want, rel=1e-12)


def test_near_wall_link_without_a_fluid_node_behind_is_mid_link():
    rng = np.random.default_rng(3)
    shape = (D3Q19.Q, 6, 6, 6)
    f_pre = rng.random(shape)
    solid = np.zeros(shape[1:], bool)
    solid[3, 3, 4] = solid[3, 3, 2] = True             # behind the fluid node is solid too
    i = int(np.flatnonzero((D3Q19.E == [1, 0, 0]).all(axis=1))[0])
    o = int(D3Q19.OPP[i])
    links = np.array([[i, 3, 3, 3]], dtype=np.int32)
    f = np.zeros(shape)
    b3.apply_bounce_back_bouzidi_3d(f, f_pre, links, np.array([0.2], np.float32),
                                    upstream=b3.bouzidi_upstream_3d(links, solid))
    assert f[o, 3, 3, 3] == f_pre[i, 3, 3, 3]


# ---------------------------------------------------------------------------
# Channel flows
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("delta", [0.25, 0.75])
def test_bouzidi_poiseuille_is_second_order(delta):
    solid, phi, yy, yw1, yw2 = _channel(delta)
    g = 1e-6
    ua = g / (2 * NU) * (yy - yw1) * (yw2 - yy)
    fluid = ~solid[0, :, 0]
    err = {}
    for bz in (False, True):
        s = _channel_solver(solid, phi, bouzidi=bz, body_force_x=g)
        for _ in range(6000):
            s._step()
        err[bz] = _l2(s.macroscopic()[1][0, :, 0], ua, fluid)
    assert err[True] < 0.01
    assert err[False] > 0.05


def test_moving_wall_couette_profile_and_part_forces():
    """
    Top wall sliding at U, bottom wall still: a linear profile, and a shear
    stress rho nu U / H that pushes the bottom wall forward and holds the
    top one back.  The part split must add up to the solver's total.
    """
    delta, U = 0.75, 0.02
    solid, phi, yy, yw1, yw2 = _channel(delta)
    H = yw2 - yw1
    s = _channel_solver(solid, phi, bouzidi=True, u0=0.01)
    pts = s.link_wall_points()
    top = pts[:, 1] > NY / 2
    u_wall = np.zeros((len(pts), 3))
    u_wall[top, 0] = U
    s.set_wall_velocity(u_wall)
    s.set_link_labels(top.astype(np.int64), ["bottom", "top"])
    for _ in range(6000):
        cd, cly, _ = s._step()

    fluid = ~solid[0, :, 0]
    ua = U * (yy - yw1) / H
    assert _l2(s.macroscopic()[1][0, :, 0], ua, fluid) < 1e-3

    parts = s.part_force_history[-1]
    tau_area = NU * U / H * (NZ * NX)
    assert parts[0, 0] == pytest.approx(+tau_area, rel=0.02)
    assert parts[1, 0] == pytest.approx(-tau_area, rel=0.02)

    q_ref = 0.5 * s.rho0 * s.u0 ** 2 * s.ref_area
    assert parts[:, 0].sum() == pytest.approx(cd * q_ref, abs=1e-12)
    assert parts[:, 1].sum() == pytest.approx(cly * q_ref, abs=1e-12)


def test_wall_velocity_and_labels_are_checked():
    solid, phi, *_ = _channel(0.5)
    s = _channel_solver(solid, phi, bouzidi=True)
    with pytest.raises(ValueError):
        s.set_wall_velocity(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        s.set_link_labels(np.zeros(3, dtype=int))
    s.set_wall_velocity(None)
    s.set_link_labels(None)
    s._step()
    assert s.part_force_history == []


def test_parts_sum_to_the_total_for_a_block_on_the_road():
    """
    A block standing on the rolling road: its floor-contact load comes only
    from the free stream's pressure, which the part split takes off every
    link, so the parts still add up to the total.
    """
    nz, ny, nx = 12, 12, 32
    solid = np.zeros((nz, ny, nx), bool)
    solid[4:8, 0:4, 10:16] = True
    s = Solver3D(nz, ny, nx, solid, omega=1.6, u0=0.05, D=4.0, wall_bc="road",
                 backend="numba", ref_area=1.0)
    links = np.asarray(s.surface_links)
    labels = (links[:, 3] >= 13).astype(np.int64)        # front half / back half
    s.set_link_labels(labels, ["front", "back"])
    for _ in range(60):
        cd, cly, _ = s._step()
    parts = s.part_force_history[-1]
    assert len(s.part_force_history) == 60
    q_ref = 0.5 * s.rho0 * s.u0 ** 2 * s.ref_area
    assert parts[:, 0].sum() == pytest.approx(cd * q_ref, rel=1e-9, abs=1e-12)
    assert parts[:, 1].sum() == pytest.approx(cly * q_ref, rel=1e-9, abs=1e-12)
    # the floor-contact load is large next to the drag; without the
    # reference-state subtraction the parts would miss it entirely
    assert abs(cly) > 0


# ---------------------------------------------------------------------------
# LES relaxation field
# ---------------------------------------------------------------------------

def test_fused_smagorinsky_field_matches_the_reference():
    rng = np.random.default_rng(4)
    shape = (10, 9, 14)
    rho = 1 + 0.01 * rng.standard_normal(shape)
    u = [0.05 * rng.standard_normal(shape) for _ in range(3)]
    f = np.ascontiguousarray(compute_feq(rho, *u, D3Q19))
    solid = np.zeros(shape, bool)
    solid[3:6, 2:5, 4:9] = True
    fluid = ~solid
    nu0, cs = 2e-3, 0.16

    r1 = compute_macroscopic(f, D3Q19)
    r2 = les.macroscopic_3d(f, D3Q19)
    for a, b in zip(r1, r2):
        assert np.allclose(a, b, rtol=0, atol=1e-15)

    s_mag = les.strain_rate_magnitude_3d(r1[1], r1[2], r1[3], fluid)
    nu = nu0 + cs ** 2 * s_mag
    nu[solid] = nu0
    want = les.omega_from_nu(nu)
    got = les.build_omega_field_3d(f, solid, fluid, nu0, 1 / (3 * nu0 + 0.5), cs, lattice=D3Q19)
    assert np.allclose(got, want, rtol=0, atol=1e-14)


# ---------------------------------------------------------------------------
# Link tables that change after construction; checkpoints
# ---------------------------------------------------------------------------

def test_bouzidi_follows_a_replaced_link_table():
    """MPISolver3D cuts the link table to its slab after construction."""
    solid, phi, *_ = _channel(0.25)
    s = _channel_solver(solid, phi, bouzidi=True, body_force_x=1e-6)
    keep = np.asarray(s.surface_links)[:, 1] >= 1
    s.surface_links = np.ascontiguousarray(np.asarray(s.surface_links)[keep])
    s.q_vals = np.ascontiguousarray(np.asarray(s.q_vals)[keep])
    for _ in range(3):
        s._step()
    assert len(s._upstream()[0]) == len(s.surface_links)


def test_stale_per_link_arrays_are_refused():
    solid, phi, *_ = _channel(0.25)
    s = _channel_solver(solid, phi, bouzidi=True)
    s.set_wall_velocity(np.zeros((len(s.surface_links), 3)))
    s.surface_links = np.ascontiguousarray(np.asarray(s.surface_links)[1:])
    s.q_vals = np.ascontiguousarray(np.asarray(s.q_vals)[1:])
    with pytest.raises(RuntimeError):
        s._step()


def test_checkpoint_keeps_moving_walls_labels_and_wall_fractions(tmp_path):
    delta, U = 0.75, 0.02
    solid, phi, yy, yw1, yw2 = _channel(delta)
    s = _channel_solver(solid, phi, bouzidi=True, u0=0.01)
    top = s.link_wall_points()[:, 1] > NY / 2
    u_wall = np.zeros((len(top), 3))
    u_wall[top, 0] = U
    s.set_wall_velocity(u_wall)
    s.set_link_labels(top.astype(np.int64), ["bottom", "top"])
    for _ in range(50):
        s._step()
    path = str(tmp_path / "ck.npz")
    s.save_checkpoint(path)
    r = Solver3D.from_checkpoint(path, backend="numba")
    assert np.array_equal(r._link_u_wall, s._link_u_wall)
    assert np.array_equal(r._link_labels, s._link_labels)
    assert r._part_names == ["bottom", "top"]
    assert len(r.part_force_history) == 50
    assert np.allclose(r.q_vals, s.q_vals)
    for _ in range(20):
        s._step()
        r._step()
    assert np.array_equal(r.f, s.f)


def test_full_span_cylinder_has_no_end_cap_in_its_sdf():
    from aero.geometry3d.cylinder3d import Cylinder3D
    geom = Cylinder3D(radius=4.4, length=8)
    mask = geom.mark_solid(8, 32, 48)
    phi = geom.sdf_field(8, 32, 48)
    assert mask.all(axis=0).any() and np.array_equal(phi <= 0.0, mask)
    _, q = b3.build_surface_links_3d(mask, phi)
    links, _ = b3.build_surface_links_3d(mask, phi)
    per_layer = [float(q[links[:, 1] == k].mean()) for k in range(8)]
    assert np.allclose(per_layer, per_layer[0], atol=1e-6)


def test_body_touching_one_z_edge_links_across_the_periodic_seam():
    nz, ny, nx = 10, 12, 20
    solid = np.zeros((nz, ny, nx), bool)
    solid[0:3, 4:8, 8:12] = True                       # touches z = 0 only
    links, _ = b3.build_surface_links_3d(solid)
    ez = D3Q19.E[links[:, 0], 2]
    # fluid at z = Nz-1 sees the body's z = 0 face through the seam
    assert ((links[:, 1] == nz - 1) & (ez == 1)).any()


def test_macroscopic_3d_refuses_a_mismatched_lattice():
    from aero.lbm.lattice3d import D3Q27
    f27 = np.ascontiguousarray(compute_feq(np.ones((3, 4, 5)), np.full((3, 4, 5), 0.05),
                                           np.zeros((3, 4, 5)), np.zeros((3, 4, 5)), D3Q27))
    with pytest.raises(ValueError):
        les.macroscopic_3d(f27, D3Q19)
    rho, ux, _, _ = les.macroscopic_3d(f27, D3Q27)
    assert np.allclose(rho, 1.0) and np.allclose(ux, 0.05)


def test_multiblock_refuses_bouzidi():
    from aero.lbm.multiblock import MultiblockSolver3D
    solid = np.zeros((16, 16, 32), bool)
    with pytest.raises(ValueError):
        MultiblockSolver3D(16, 16, 32, solid, 4, 12, omega=1.5, u0=0.05, D=4.0,
                           bouzidi=True, phi=np.ones((16, 16, 32)))


# ---------------------------------------------------------------------------
# Local (non-equilibrium) Smagorinsky
# ---------------------------------------------------------------------------

def _chapman_enskog_state(S, tau, rho=1.02, u=(0.05, -0.01, 0.02), shape=(3, 4, 5)):
    """f = feq + the first-order non-equilibrium part of a flow with strain S."""
    cs2 = 1.0 / 3.0
    E = D3Q19.E.astype(float)
    Q = np.einsum("ia,ib->iab", E, E) - cs2 * np.eye(3)
    fneq = -tau * rho * D3Q19.W / cs2 * np.einsum("iab,ab->i", Q, S)
    ones = np.ones(shape)
    feq = compute_feq(rho * ones, u[0] * ones, u[1] * ones, u[2] * ones, D3Q19)
    return np.ascontiguousarray(feq + fneq[:, None, None, None] * ones)


@pytest.mark.parametrize("numba_path", [True, False])
def test_local_smagorinsky_recovers_the_eddy_viscosity(numba_path, monkeypatch):
    rng = np.random.default_rng(5)
    A = 1e-3 * rng.standard_normal((3, 3))
    S = 0.5 * (A + A.T)
    S -= np.trace(S) / 3 * np.eye(3)
    s_mag = np.sqrt(2 * np.sum(S * S))
    tau0, cs = 0.503, 0.16
    nu0 = (tau0 - 0.5) / 3
    tau_eff = 3 * (nu0 + cs ** 2 * s_mag) + 0.5          # what the model must return
    f = _chapman_enskog_state(S, tau_eff)
    solid = np.zeros(f.shape[1:], bool)
    solid[0, 0, 0] = True
    if not numba_path:
        monkeypatch.setattr(les, "HAS_NUMBA", False)
    om = les.smagorinsky_neq_omega_3d(f, solid, 1 / tau0, cs, D3Q19)
    assert om[0, 0, 0] == pytest.approx(1 / tau0)
    assert np.allclose(om[~solid], 1 / tau_eff, rtol=1e-6)


def test_local_smagorinsky_is_molecular_at_equilibrium():
    f = _chapman_enskog_state(np.zeros((3, 3)), 0.6)
    om = les.smagorinsky_neq_omega_3d(f, np.zeros(f.shape[1:], bool), 1 / 0.51, 0.16, D3Q19)
    assert np.allclose(om, 1 / 0.51, rtol=1e-12)


def test_solver_runs_with_local_smagorinsky():
    solid, phi, *_ = _channel(0.25)
    s = _channel_solver(solid, phi, bouzidi=True, collision="regularized",
                        les=True, les_model="smagorinsky_neq", body_force_x=1e-6)
    for _ in range(20):
        s._step()
    assert np.isfinite(s.f).all()
    with pytest.raises(ValueError):
        _channel_solver(solid, phi, bouzidi=True, les=True, les_model="smagorinsky_neq", van_driest=True)
