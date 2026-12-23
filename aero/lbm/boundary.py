"""
Boundary condition implementations for the D2Q9 LBM solver.

Applied each timestep in this order, after streaming:
  1. Mid-link bounce-back   (obstacle surface)
  2. Inlet BC               (left wall, x=0)   — regularized velocity, or pressure Zou-He
  3. Outlet BC              (right wall, x=Nx-1) — convective or pressure Zou-He
  4. Wall BC                (top y=Ny-1, bottom y=0) — slip or no-slip
"""

import numpy as np
from .d2q9 import E, OPP, W

_EX = E[:, 0].astype(np.float64)
_EY = E[:, 1].astype(np.float64)
# Q_i = e_i e_i - c_s^2 I, the tensor a regularized population carries its stress on
_QXX = _EX * _EX - 1.0 / 3.0
_QYY = _EY * _EY - 1.0 / 3.0
_QXY = _EX * _EY


def _regularized_inlet(f: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> None:
    """
    Regularized velocity inlet at x=0 (Latt & Chopard, PRE 77, 056703, 2008).

    The density comes from the known populations as in Zou-He, and the
    unknown, east-going ones from bouncing back their non-equilibrium parts.
    Then *every* population in the column is rebuilt as the equilibrium at
    the target velocity plus the part of the non-equilibrium that is a
    viscous stress, ``w_i Q_i : Pi_neq / (2 c_s^4)``.

    Zou-He stops after the bounce-back, which leaves the higher-order,
    non-hydrodynamic content of the inlet populations to whatever the
    bounce-back produced.  With BGK close to omega = 2 that content is barely
    damped: in the web UI's default 2D rectangle case (omega = 1.89) it grew
    at the inlet until the run diverged 800 steps in, and a cylinder of the
    same size did the same.  Rebuilding from ``Pi_neq`` removes the source.
    Density and momentum are exactly Zou-He's: the stress term carries
    neither.
    """
    col = f[:, :, 0]
    rho = ((col[0] + col[2] + col[4]) + 2.0 * (col[3] + col[6] + col[7])) / np.maximum(1.0 - ux, 1e-8)
    eu = _EX[:, None] * ux + _EY[:, None] * uy
    feq = W[:, None] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * (ux * ux + uy * uy))
    neq = col - feq
    neq[1], neq[5], neq[8] = neq[3], neq[7], neq[6]     # bounce-back of the unknowns
    pxx = _EX @ (_EX[:, None] * neq)
    pyy = _EY @ (_EY[:, None] * neq)
    pxy = _EX @ (_EY[:, None] * neq)
    f[:, :, 0] = feq + 4.5 * W[:, None] * (_QXX[:, None] * pxx + _QYY[:, None] * pyy
                                           + 2.0 * _QXY[:, None] * pxy)


def apply_inlet_regularized(
    f: np.ndarray,
    u0: float,
    *,
    uy_amp: float = 0.0,
    step: int = 0,
) -> None:
    """
    Regularized velocity inlet at the left wall (x=0): ux = u0, uy = 0.

    The solver's velocity inlet (see :func:`_regularized_inlet` for why it is
    not plain Zou-He).  ``uy_amp`` adds the same travelling transverse
    perturbation as :func:`apply_inlet_zou_he`, to trigger vortex shedding.
    """
    ny = f.shape[1]
    _regularized_inlet(f, np.full(ny, float(u0)), np.zeros(ny))
    if uy_amp > 0.0:
        _perturb_inlet(f, u0, uy_amp, step)


def _perturb_inlet(f: np.ndarray, u0: float, uy_amp: float, step: int) -> None:
    """A travelling sinusoidal transverse kick to the inlet column (mass-neutral)."""
    ny = f.shape[1]
    uy = uy_amp * u0 * np.sin(2.0 * np.pi * np.arange(ny) / max(ny, 1) + 0.17 * step)
    f[2, :, 0] += uy * 0.25
    f[4, :, 0] -= uy * 0.25
    f[5, :, 0] += uy * 0.15
    f[8, :, 0] -= uy * 0.15


def apply_inlet_zou_he(
    f: np.ndarray,
    u0: float,
    *,
    uy_amp: float = 0.0,
    step: int = 0,
) -> None:
    """
    Zou-He velocity BC at left wall (x=0): impose ux=u0, uy≈0.

    Optional ``uy_amp`` adds a travelling sinusoidal transverse perturbation
    (fraction of u0) to trigger vortex shedding at supercritical Re.

    Kept for reference: the solver uses :func:`apply_inlet_regularized`,
    which BGK tolerates much closer to omega = 2.
    """
    col = 0

    rho_in = (
        (f[0, :, col] + f[2, :, col] + f[4, :, col])
        + 2.0 * (f[3, :, col] + f[6, :, col] + f[7, :, col])
    ) / (1.0 - u0)

    f[1, :, col] = f[3, :, col] + (2.0 / 3.0) * rho_in * u0
    f[5, :, col] = f[7, :, col] - 0.5 * (f[2, :, col] - f[4, :, col]) + (1.0 / 6.0) * rho_in * u0
    f[8, :, col] = f[6, :, col] + 0.5 * (f[2, :, col] - f[4, :, col]) + (1.0 / 6.0) * rho_in * u0

    if uy_amp > 0.0:
        _perturb_inlet(f, u0, uy_amp, step)


def apply_inlet_velocity_field_regularized(
    f: np.ndarray,
    ux_target: np.ndarray,
    uy_target: np.ndarray,
) -> None:
    """Regularized velocity inlet with per-row target velocities at x=0."""
    ny = f.shape[1]
    _regularized_inlet(f, np.broadcast_to(np.asarray(ux_target, dtype=np.float64), (ny,)),
                       np.broadcast_to(np.asarray(uy_target, dtype=np.float64), (ny,)))


def apply_inlet_velocity_field(
    f: np.ndarray,
    ux_target: np.ndarray,
    uy_target: np.ndarray,
) -> None:
    """Zou-He velocity inlet with per-row target velocities at x=0."""
    col = 0
    ux_target = np.asarray(ux_target, dtype=np.float64)
    uy_target = np.asarray(uy_target, dtype=np.float64)
    rho_in = (
        (f[0, :, col] + f[2, :, col] + f[4, :, col])
        + 2.0 * (f[3, :, col] + f[6, :, col] + f[7, :, col])
    ) / np.maximum(1.0 - ux_target, 1e-8)
    cy = rho_in * uy_target

    f[1, :, col] = f[3, :, col] + (2.0 / 3.0) * rho_in * ux_target
    f[5, :, col] = f[7, :, col] - 0.5 * cy + (1.0 / 6.0) * rho_in * ux_target
    f[8, :, col] = f[6, :, col] + 0.5 * cy + (1.0 / 6.0) * rho_in * ux_target


def apply_outlet_zero_gradient(f: np.ndarray) -> None:
    """
    Zero-gradient (extrapolation) outlet at right wall (x=Nx-1).

    Copies distributions from second-to-last column.
    Kept for reference; prefer apply_outlet_convective for production runs.
    """
    f[:, :, -1] = f[:, :, -2]


def apply_outlet_convective(
    f: np.ndarray,
    f_outlet_prev: np.ndarray,
    u_conv: float,
) -> None:
    """
    Convective (advective) outflow BC at right wall (x=Nx-1).

    Discretises the advection equation for each distribution function:

        ∂f_i/∂t + u_conv * ∂f_i/∂x = 0

    Using forward-Euler in time and first-order upwind in x (Δt=Δx=1):

        f_i^{n+1}[x_out] = f_i^n[x_out] - u_conv * (f_i^n[x_out] - f_i^n[x_out-1])
                         = (1 - u_conv) * f_i^n[x_out]  +  u_conv * f_i^n[x_out-1]

    where:
        f_i^n[x_out]   = f_outlet_prev  (outlet column from previous timestep)
        f_i^n[x_out-1] = f[:, :, -2]   (penultimate column, current step post-stream)

    Stability:  u_conv ≤ 1  (CFL).  Since u0 ≈ 0.05 << 1 this is always satisfied.

    This BC is transparent to outgoing vortices, avoiding the wake-reflection
    artifact seen with zero-gradient when the vortex street reaches the outlet.

    Parameters
    ----------
    f             : (9, Ny, Nx) — full f array; outlet column is overwritten in-place
    f_outlet_prev : (9, Ny)    — outlet column from the previous timestep; updated in-place
    u_conv        : float      — convection speed (use inlet u0)
    """
    u = float(np.clip(u_conv, 0.0, 1.0))          # CFL guard
    new_outlet = (1.0 - u) * f_outlet_prev + u * f[:, :, -2]
    f[:, :, -1] = new_outlet
    f_outlet_prev[:] = new_outlet                  # advance stored state


def apply_inlet_zou_he_pressure(f: np.ndarray, rho_in: float) -> None:
    """
    Zou-He pressure BC at left wall (x=0): impose rho=rho_in, uy=0.

    rho_in is given; ux is derived from moment constraints, then the three
    unknown rightward populations (f[1], f[5], f[8]) are set analytically.

    Math:
        ux = 1 - (f[0]+f[2]+f[4] + 2*(f[3]+f[6]+f[7])) / rho_in
        f[1] = f[3] + (2/3)*rho_in*ux
        f[5] = f[7] - 0.5*(f[2]-f[4]) + (1/6)*rho_in*ux
        f[8] = f[6] + 0.5*(f[2]-f[4]) + (1/6)*rho_in*ux
    """
    col = 0
    ux_in = 1.0 - (
        f[0, :, col] + f[2, :, col] + f[4, :, col]
        + 2.0 * (f[3, :, col] + f[6, :, col] + f[7, :, col])
    ) / rho_in
    f[1, :, col] = f[3, :, col] + (2.0 / 3.0) * rho_in * ux_in
    f[5, :, col] = f[7, :, col] - 0.5 * (f[2, :, col] - f[4, :, col]) + (1.0 / 6.0) * rho_in * ux_in
    f[8, :, col] = f[6, :, col] + 0.5 * (f[2, :, col] - f[4, :, col]) + (1.0 / 6.0) * rho_in * ux_in


def apply_outlet_zou_he_pressure(f: np.ndarray, rho_out: float) -> None:
    """
    Zou-He pressure BC at right wall (x=Nx-1): impose rho=rho_out, uy=0.

    ux is derived from moment constraints; the three unknown leftward
    populations (f[3], f[6], f[7]) are set analytically.

    Math:
        ux = -1 + (f[0]+f[2]+f[4] + 2*(f[1]+f[5]+f[8])) / rho_out
        f[3] = f[1] - (2/3)*rho_out*ux
        f[7] = f[5] + 0.5*(f[2]-f[4]) - (1/6)*rho_out*ux
        f[6] = f[8] - 0.5*(f[2]-f[4]) - (1/6)*rho_out*ux
    """
    col = -1
    ux_out = -1.0 + (
        f[0, :, col] + f[2, :, col] + f[4, :, col]
        + 2.0 * (f[1, :, col] + f[5, :, col] + f[8, :, col])
    ) / rho_out
    f[3, :, col] = f[1, :, col] - (2.0 / 3.0) * rho_out * ux_out
    f[7, :, col] = f[5, :, col] + 0.5 * (f[2, :, col] - f[4, :, col]) - (1.0 / 6.0) * rho_out * ux_out
    f[6, :, col] = f[8, :, col] - 0.5 * (f[2, :, col] - f[4, :, col]) - (1.0 / 6.0) * rho_out * ux_out


def apply_noslip_walls(f: np.ndarray) -> None:
    """
    Full bounce-back (no-slip) at top and bottom walls.

    At each wall row, incoming populations are reflected to their exact
    opposite directions (reversing both velocity components), enforcing
    zero velocity at the wall mid-link.

    Bottom wall (y=0):   i=4→2, i=7→5, i=8→6
    Top    wall (y=Ny-1): i=2→4, i=5→7, i=6→8

    Cf. apply_slip_walls which reflects only the y-component (slip BC).
    """
    # Bottom wall (y=0): reverse down-going into up-going (OPP)
    f[2, 0, :] = f[4, 0, :]
    f[5, 0, :] = f[7, 0, :]
    f[6, 0, :] = f[8, 0, :]

    # Top wall (y=-1): reverse up-going into down-going (OPP)
    f[4, -1, :] = f[2, -1, :]
    f[7, -1, :] = f[5, -1, :]
    f[8, -1, :] = f[6, -1, :]


def apply_slip_walls(f: np.ndarray) -> None:
    """
    Specular reflection (slip / free-slip) at top and bottom walls.

    Reverses the y-component of velocity: directions that point into
    a wall are replaced by their y-mirrored counterpart.

    Bottom wall y=0: directions 4, 7, 8 point down (ey=-1).
    Top    wall y=-1: directions 2, 5, 6 point up  (ey=+1).

    Mirror pairs (y-reflection only):
      2 <-> 4,  5 <-> 8,  6 <-> 7
    """
    # Bottom wall (y=0): incoming from above → reflect down-going back up
    f[2, 0, :] = f[4, 0, :]
    f[5, 0, :] = f[8, 0, :]
    f[6, 0, :] = f[7, 0, :]

    # Top wall (y=-1): incoming from below → reflect up-going back down
    f[4, -1, :] = f[2, -1, :]
    f[8, -1, :] = f[5, -1, :]
    f[7, -1, :] = f[6, -1, :]


def apply_moving_walls(
    f: np.ndarray,
    *,
    u_top: float = 0.0,
    u_bottom: float = 0.0,
) -> None:
    """Moving-wall bounce-back with tangential x-velocity at top/bottom walls."""
    rho_bottom = np.maximum(np.sum(f[:, 0, :], axis=0), 1e-12)
    rho_top = np.maximum(np.sum(f[:, -1, :], axis=0), 1e-12)

    f[2, 0, :] = f[4, 0, :]
    f[5, 0, :] = f[7, 0, :] + 6.0 * (1.0 / 36.0) * rho_bottom * float(u_bottom)
    f[6, 0, :] = f[8, 0, :] - 6.0 * (1.0 / 36.0) * rho_bottom * float(u_bottom)

    f[4, -1, :] = f[2, -1, :]
    f[7, -1, :] = f[5, -1, :] - 6.0 * (1.0 / 36.0) * rho_top * float(u_top)
    f[8, -1, :] = f[6, -1, :] + 6.0 * (1.0 / 36.0) * rho_top * float(u_top)


from typing import Optional, Tuple


def build_surface_links(
    solid: np.ndarray,
    phi: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precompute surface link list for bounce-back.

    A surface link is a tuple (i, y, x) where:
      - cell (y, x) is fluid
      - cell (y + E[i,1], x + E[i,0]) is solid

    Parameters
    ----------
    solid : (Ny, Nx) bool
    phi   : (Ny, Nx) float64 optional signed distance to the wall
            (positive in the fluid), sampled where ``solid`` was.  If
            provided, q is the wall's place along each link as a fraction of
            it, ``phi_f / (phi_f - phi_s)`` (see
            :func:`aero.lbm.boundary3d.link_fractions_3d`).  If None,
            q_vals = 0.5 (exact mid-link).

    Returns
    -------
    links  : ndarray int32, shape (N_links, 3)  columns: [i, y, x]
    q_vals : ndarray float32, shape (N_links,)  wall fractions
    """
    Ny, Nx = solid.shape
    fluid = ~solid
    y_line = np.arange(Ny)
    x_line = np.arange(Nx)

    per_dir = []
    for i in range(1, 9):  # skip rest direction i=0
        # Neighbour indices are clamped (not wrapped) at the domain edge, so a
        # boundary cell never links to itself through the periodic image.
        yn = np.clip(y_line + int(E[i, 1]), 0, Ny - 1)
        xn = np.clip(x_line + int(E[i, 0]), 0, Nx - 1)
        mask = fluid & solid[yn[:, None], xn[None, :]]
        ys, xs = np.nonzero(mask)
        if ys.size:
            per_dir.append(
                np.stack(
                    (np.full(ys.size, i, dtype=np.int32),
                     ys.astype(np.int32),
                     xs.astype(np.int32)),
                    axis=1,
                )
            )

    if not per_dir:
        return np.empty((0, 3), dtype=np.int32), np.empty(0, dtype=np.float32)

    links_arr = np.concatenate(per_dir, axis=0)
    if phi is not None:
        q_vals = link_fractions(links_arr, phi)
    else:
        q_vals = np.full(len(links_arr), 0.5, dtype=np.float32)

    return links_arr, q_vals


def apply_bounce_back(f: np.ndarray, f_pre: np.ndarray, links: np.ndarray) -> None:
    """
    Mid-link bounce-back on obstacle surface.

    For each surface link (i, y, x):
      f[opp[i], y, x] = f_pre[i, y, x]

    where f_pre is the post-collision / pre-streaming snapshot.

    Modifies f in-place.
    """
    if links.shape[0] == 0:
        return
    i_arr = links[:, 0]
    y_arr = links[:, 1]
    x_arr = links[:, 2]
    opp_i = OPP[i_arr]
    f[opp_i, y_arr, x_arr] = f_pre[i_arr, y_arr, x_arr]


def apply_bounce_back_bouzidi(
    f: np.ndarray,
    f_pre: np.ndarray,
    links: np.ndarray,
    q_vals: np.ndarray,
    upstream: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> None:
    """
    Bouzidi, Firdaouss & Lallemand (2001) linear interpolated bounce-back.

    For a link (i, y, x) whose wall sits a fraction ``q`` of the way to its
    solid neighbour, with ``f*`` the post-collision state (``f_pre``)::

        q <  1/2:  f_i'(x) = 2q f*_i(x) + (1 - 2q) f*_i(x - e_i)
        q >= 1/2:  f_i'(x) = f*_i(x) / 2q + (1 - 1/2q) f*_i'(x)

    At q = 1/2 both are mid-link bounce-back.  ``upstream`` (from
    :func:`bouzidi_upstream`) gives the node behind each link; a link
    without a fluid one there falls back to mid-link bounce-back.  Up to
    commit 10b5c60 the two second terms were swapped (see the 3D twin,
    :func:`aero.lbm.boundary3d.apply_bounce_back_bouzidi_3d`).
    Modifies f in-place.
    """
    if links.shape[0] == 0:
        return

    Ny, Nx = f.shape[1], f.shape[2]
    i_arr = links[:, 0]
    y_arr = links[:, 1]
    x_arr = links[:, 2]
    opp_i = OPP[i_arr]
    q = np.asarray(q_vals, dtype=np.float64)
    if upstream is None:
        yu = np.clip(y_arr - E[i_arr, 1].astype(int), 0, Ny - 1)
        xu = np.clip(x_arr - E[i_arr, 0].astype(int), 0, Nx - 1)
        ok = np.ones(len(q), dtype=bool)
    else:
        yu, xu, ok = upstream

    f_i = f_pre[i_arr, y_arr, x_arr]
    out = f_i.copy()
    near = (q < 0.5) & ok
    if near.any():
        qn = q[near]
        out[near] = 2.0 * qn * f_i[near] + (1.0 - 2.0 * qn) * f_pre[i_arr[near], yu[near], xu[near]]
    far = q >= 0.5
    if far.any():
        inv2q = 0.5 / q[far]
        out[far] = inv2q * f_i[far] + (1.0 - inv2q) * f_pre[opp_i[far], y_arr[far], x_arr[far]]
    f[opp_i, y_arr, x_arr] = out


def link_fractions(links: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """2D twin of :func:`aero.lbm.boundary3d.link_fractions_3d`."""
    if links.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    Ny, Nx = phi.shape
    i_arr = links[:, 0].astype(np.intp)
    y_arr = links[:, 1].astype(np.intp)
    x_arr = links[:, 2].astype(np.intp)
    ys = np.clip(y_arr + E[i_arr, 1].astype(np.intp), 0, Ny - 1)
    xs = np.clip(x_arr + E[i_arr, 0].astype(np.intp), 0, Nx - 1)
    phi_f = np.asarray(phi[y_arr, x_arr], dtype=np.float64)
    phi_s = np.asarray(phi[ys, xs], dtype=np.float64)
    straddle = (phi_f > 0.0) & (phi_s <= 0.0)
    q = np.full(links.shape[0], 0.5)
    q[straddle] = phi_f[straddle] / (phi_f[straddle] - phi_s[straddle])
    return np.clip(q, 1e-3, 1.0).astype(np.float32)


def bouzidi_upstream(links: np.ndarray, solid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    2D twin of :func:`aero.lbm.boundary3d.bouzidi_upstream_3d`: the node
    ``x - e_i`` behind each link's fluid node (y clamped, x clamped) and
    whether it lies inside the domain and is fluid.
    """
    Ny, Nx = solid.shape
    i_arr = links[:, 0].astype(np.intp)
    yu = links[:, 1].astype(np.intp) - E[i_arr, 1].astype(np.intp)
    xu = links[:, 2].astype(np.intp) - E[i_arr, 0].astype(np.intp)
    ok = (yu >= 0) & (yu <= Ny - 1) & (xu >= 0) & (xu <= Nx - 1)
    yu = np.clip(yu, 0, Ny - 1)
    xu = np.clip(xu, 0, Nx - 1)
    ok &= ~np.asarray(solid, dtype=bool)[yu, xu]
    return yu, xu, ok
