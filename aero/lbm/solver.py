"""
LBM D2Q9 wind tunnel solver.

Timestep loop:
  1. Collision (fused with macroscopic) → f_pre
  2. Stream f_pre → f_post: push each direction to its neighbour.  Streaming
     never writes to its source, so f_pre stays available as the
     post-collision / pre-streaming state for bounce-back and forces.
  3. Apply BCs: bounce-back → inlet → outlet → walls
  4. Record forces via momentum exchange

BC options
----------
inlet_bc  : "velocity"  — Zou-He velocity (impose ux=u0, uy=0)
            "pressure"  — Zou-He pressure (impose rho=rho_in, uy=0)
outlet_bc : "convective" — advective non-reflecting outflow (default)
            "pressure"   — Zou-He pressure (impose rho=rho_out, uy=0)
            "zerogradient" — f[:,-1] = f[:,-2]
wall_bc   : "slip"    — specular reflection (default)
            "noslip"  — full bounce-back (use with Poiseuille benchmarks)

Backend options
---------------
backend : "auto"   — use Numba if installed, else NumPy (default)
          "numba"  — require Numba (ImportError if missing)
          "numpy"  — always use pure NumPy
"""

import numpy as np
import pathlib
import time
from typing import Callable, Optional

from .d2q9 import Q, E, W, OPP, compute_macroscopic, compute_feq
from . import kernels as _kernels
from .kernels_mrt import MRTKernel2D
from .boundary import (
    apply_inlet_regularized,
    apply_inlet_velocity_field_regularized,
    apply_inlet_zou_he_pressure,
    apply_outlet_convective,
    apply_outlet_zero_gradient,
    apply_outlet_zou_he_pressure,
    apply_slip_walls,
    apply_noslip_walls,
    apply_moving_walls,
    apply_bounce_back,
    apply_bounce_back_bouzidi,
    bouzidi_upstream,
    build_surface_links,
    link_fractions,
)
from ..forces import (
    compute_forces,
    compute_force_split_2d,
    compute_force_moment_2d,
    force_profile_2d,
    forces_to_coefficients,
    moment_to_coefficient_2d,
    split_to_coefficients,
    surface_diagnostics_2d,
)
from ..diagnostics import check_stability, detect_statistical_stationarity
from ..statistics import FlowStatistics
from ..surface import surface_fields, surface_profile, surface_summary
from ..observables import coefficient_spectrum
from .sponge import build_sponge_sigma, apply_sponge_relaxation_2d
from .les import (
    strain_rate_magnitude_2d,
    smagorinsky_nu_sgs,
    omega_from_nu,
    build_omega_field_2d,
)
from .physics import base_nu_from_omega
from .wall_model import apply_wall_model, wall_adjacent_mask
from . import kernels_trt as _ktrt
from . import kernels_reg as _kreg
from .ibm_guo import ibm_cells, ibm_forcing
from .forcing import (
    FORCE_NONE, FORCE_UNIFORM, FORCE_FIELD,
    boussinesq_acceleration, dummy_force_field, resolve_force_mode,
    uniform_acceleration,
)


class Solver:
    def __init__(
        self,
        Ny: int,
        Nx: int,
        solid: np.ndarray,
        omega: float,
        u0: float,
        D: float,
        rho0: float = 1.0,
        wall_bc: str = "slip",
        inlet_bc: str = "velocity",
        outlet_bc: str = "convective",
        rho_in: float = 1.0,
        rho_out: float = 1.0,
        backend: str = "auto",
        collision: str = "bgk",
        inlet_perturbation: float = 0.0,
        trt_lambda: float = 0.25,
        sponge_thickness: int = 0,
        sponge_strength: float = 0.1,
        les: bool = False,
        les_cs: float = 0.16,
        les_model: str = "smagorinsky",
        ibm_enabled: bool = False,
        phi: Optional[np.ndarray] = None,
        bouzidi: bool = False,
        van_driest: bool = False,
        van_driest_A: float = 25.0,
        wall_model: bool = False,
        wall_model_distance: float = 0.5,
        wall_velocity_top: float = 0.0,
        wall_velocity_bottom: float = 0.0,
        body_force_x: float = 0.0,
        body_force_y: float = 0.0,
        synthetic_inflow: bool = False,
        synthetic_inflow_intensity: float = 0.03,
        synthetic_inflow_seed: int = 12345,
        thermal: bool = False,
        T_hot: float = 1.0,
        T_cold: float = 0.0,
        alpha_T: float = 1e-3,
        buoyancy: bool = False,
        g_gravity: float = 0.0,
        beta: float = 1e-3,
        T_ref: float = 0.5,
    ):
        """
        Parameters
        ----------
        Ny, Nx    : int     — grid dimensions
        solid     : ndarray bool (Ny, Nx) — obstacle mask
        omega     : float   — BGK relaxation rate (1/tau)
        u0        : float   — inlet velocity in lattice units (used for velocity BC
                              and convective outlet; ignored for pressure-driven flow)
        D         : float   — characteristic length in lattice cells
        rho0      : float   — reference density
        wall_bc   : "slip" | "noslip"
        inlet_bc  : "velocity" | "pressure"
        outlet_bc : "convective" | "pressure" | "zerogradient"
        rho_in    : float   — inlet density (only for inlet_bc="pressure")
        rho_out   : float   — outlet density (only for outlet_bc="pressure")
        backend   : "auto" | "numpy" | "numba" — compute backend
        collision : "bgk" | "mrt" | "trt" — collision operator
        inlet_perturbation : float — sinusoidal uy fraction of u0 at inlet (2D shedding)
        trt_lambda : float — TRT magic parameter (default 0.25)
        sponge_thickness : int — outlet sponge cells (0=off)
        sponge_strength : float — max sponge relaxation rate
        les : bool — enable Smagorinsky LES
        les_cs : float — Smagorinsky constant
        ibm_enabled : bool — Guo IBM forcing
        phi : optional signed-distance field for IBM
        """
        self.Ny = Ny
        self.Nx = Nx
        self.solid = solid
        self.fluid = ~solid
        self.omega = omega
        self.u0 = u0
        self.D = D
        self.rho0 = rho0
        self.wall_bc = wall_bc
        self.inlet_bc = inlet_bc
        self.outlet_bc = outlet_bc
        self.rho_in = rho_in
        self.rho_out = rho_out
        self.inlet_perturbation = max(float(inlet_perturbation), 0.0)
        self.trt_lambda = float(trt_lambda)
        self.sponge_thickness = int(sponge_thickness)
        self.sponge_strength = float(sponge_strength)
        self.les = bool(les)
        self.les_cs = float(les_cs)
        if les_model not in ("smagorinsky", "wale"):
            raise ValueError("les_model must be 'smagorinsky' or 'wale'.")
        self.les_model = str(les_model)
        self.ibm_enabled = bool(ibm_enabled)
        self.phi = phi
        self.bouzidi = bool(bouzidi)
        self.van_driest = bool(van_driest)
        self.van_driest_A = float(van_driest_A)
        self.wall_model = bool(wall_model)
        self.wall_model_distance = float(wall_model_distance)
        self._wall_mask = None
        self.wall_velocity_top = float(wall_velocity_top)
        self.wall_velocity_bottom = float(wall_velocity_bottom)
        self.body_force_x = float(body_force_x)
        self.body_force_y = float(body_force_y)
        self.synthetic_inflow = bool(synthetic_inflow)
        self.synthetic_inflow_intensity = float(synthetic_inflow_intensity)
        self._rng = np.random.default_rng(int(synthetic_inflow_seed))
        self.thermal = bool(thermal)
        self.T_hot = float(T_hot)
        self.T_cold = float(T_cold)
        self.alpha_T = float(alpha_T)
        self.omega_T = float(1.0 / (3.0 * alpha_T + 0.5))
        self.buoyancy = bool(buoyancy)
        self.g_gravity = float(g_gravity)
        self.beta = float(beta)
        self.T_ref = float(T_ref)
        self.tau = 1.0 / omega
        self._base_nu = base_nu_from_omega(omega)
        if collision not in ("bgk", "mrt", "trt", "regularized"):
            raise ValueError(
                f"Unknown collision '{collision}'. "
                "Choose 'bgk', 'mrt', 'trt', or 'regularized'."
            )
        self.collision = collision

        # --- Backend selection ---
        if backend == "auto":
            self._use_numba = _kernels.HAS_NUMBA
        elif backend == "numba":
            if not _kernels.HAS_NUMBA:
                raise ImportError("backend='numba' requested but Numba is not installed.")
            self._use_numba = True
        elif backend == "numpy":
            self._use_numba = False
        else:
            raise ValueError(f"Unknown backend '{backend}'. Choose 'auto', 'numpy', or 'numba'.")
        self.backend: str = "numba" if self._use_numba else "numpy"

        # Pre-cast lattice arrays for kernels (int32 ex/ey, float64 w)
        self._ex = E[:, 0].astype(np.int32)
        self._ey = E[:, 1].astype(np.int32)
        self._w  = W.copy()
        self._mrt_kernel = None

        # Ensure solid is bool and C-contiguous (required by Numba kernels)
        self.solid = np.ascontiguousarray(solid, dtype=np.bool_)

        # With the immersed boundary on, the body exists only as a force:
        # every cell collides as fluid and there are no bounce-back links.
        # `solid` stays the geometric mask for display, area and diagnostics.
        self._collide_solid = np.zeros_like(self.solid) if self.ibm_enabled else self.solid
        self._ibm_cells = self._ibm_weights = None
        self._ibm_force = None
        if self.ibm_enabled:
            if phi is None:
                raise ValueError("ibm_enabled needs phi, the signed distance to the body.")
            self._ibm_cells, self._ibm_weights = ibm_cells(np.asarray(phi))

        # Precompute surface links for bounce-back
        _phi_for_q = phi if (bouzidi and phi is not None) else None
        self.surface_links, self.q_vals = build_surface_links(self._collide_solid, _phi_for_q)
        self._upstream_cache = None      # see _upstream()

        # Initialize f to equilibrium everywhere (including solid cells).
        # Must be C-contiguous float64 for Numba kernels.
        rho_init = np.full((Ny, Nx), rho0)
        ux_init  = np.full((Ny, Nx), u0)
        uy_init  = np.zeros((Ny, Nx))
        self.f   = np.ascontiguousarray(compute_feq(rho_init, ux_init, uy_init), dtype=np.float64)

        # Convective outlet BC: stores the outlet column (shape 9, Ny)
        # from the previous timestep.  Initialised to equilibrium.
        self._f_outlet_prev = compute_feq(rho_init, ux_init, uy_init)[:, :, -1].copy()
        if self.collision == "mrt":
            self._mrt_kernel = MRTKernel2D(omega, use_numba=self._use_numba)

        self._sponge_sigma = build_sponge_sigma(self.Nx, self.sponge_thickness, self.sponge_strength)
        self._u_wall_x = np.zeros((Ny, Nx))
        self._u_wall_y = np.zeros((Ny, Nx))
        self._omega_dummy = np.zeros((Ny, Nx), dtype=np.float64)
        self._inlet_uy_field = np.zeros(Ny, dtype=np.float64)

        # Guo forcing: the uniform part is a (2,) vector, the dummy stands in
        # for the per-cell field on branches that never read it.
        self._acc_uniform = uniform_acceleration(self.body_force_x, self.body_force_y)
        self._acc_dummy = dummy_force_field(2)
        self._last_acc: tuple = (FORCE_NONE, self._acc_dummy)

        # Step counter — incremented by run(); preserved across checkpoint loads
        self.step_count: int = 0

        # Thermal distribution
        self.g: Optional[np.ndarray] = None
        if self.thermal:
            from .thermal import init_g_2d
            self.g = init_g_2d(self.T_ref, Ny, Nx, self._w, self._ex, self._ey)

        # State available after run()
        self.rho: Optional[np.ndarray] = None
        self.ux:  Optional[np.ndarray] = None
        self.uy:  Optional[np.ndarray] = None
        self.Cd_history: list = []
        self.Cl_history: list = []
        self.Cm_history: list = []
        self.Cd_p_history: list = []
        self.Cd_v_history: list = []
        solid_y, solid_x = np.where(self.solid)
        self._ref_center_y = float(np.mean(solid_y)) if solid_y.size else 0.5 * (Ny - 1)
        self._ref_center_x = float(np.mean(solid_x)) if solid_x.size else 0.5 * (Nx - 1)

    def _update_synthetic_inflow(self) -> np.ndarray:
        if not self.synthetic_inflow:
            return np.zeros(self.Ny, dtype=np.float64)
        noise = self._rng.standard_normal(self.Ny)
        filtered = (noise + np.roll(noise, 1) + np.roll(noise, -1)) / 3.0
        self._inlet_uy_field = 0.75 * self._inlet_uy_field + 0.25 * filtered
        self._inlet_uy_field -= float(np.mean(self._inlet_uy_field))
        rms = float(np.sqrt(np.mean(self._inlet_uy_field ** 2)))
        target = self.synthetic_inflow_intensity * self.u0
        if rms > 1e-12 and target > 0.0:
            self._inlet_uy_field *= target / rms
        return self._inlet_uy_field.copy()

    # ------------------------------------------------------------------
    # Private: single timestep
    # ------------------------------------------------------------------

    def macroscopic(self, f: Optional[np.ndarray] = None) -> tuple:
        """
        ``(rho, ux, uy)`` including the Guo half-force correction.

        With a force present the physical velocity is ``(sum e_i f_i + F/2)/rho``.
        Reporting the bare moment sum instead understates the velocity by
        ``a/2`` everywhere the force acts.
        """
        if f is None:
            f = self.f
        rho, ux, uy = compute_macroscopic(f)
        mode, field = self._last_acc
        if mode == FORCE_UNIFORM:
            ux = ux + 0.5 * self._acc_uniform[0]
            uy = uy + 0.5 * self._acc_uniform[1]
        elif mode == FORCE_FIELD:
            ux = ux + 0.5 * field[0]
            uy = uy + 0.5 * field[1]
        if mode != FORCE_NONE:
            ux = np.where(self.solid, 0.0, ux)
            uy = np.where(self.solid, 0.0, uy)
        return rho, ux, uy

    def _acc_as_field(self, mode: int, acc_u: np.ndarray, acc_f: np.ndarray):
        """Expand the force to a full field, for kernels that only take one."""
        if mode == FORCE_NONE:
            return None
        if mode == FORCE_UNIFORM:
            return np.broadcast_to(acc_u[:, None, None], (2, self.Ny, self.Nx))
        return acc_f

    def _build_acceleration(self) -> tuple:
        """
        Total acceleration for this step, as ``(mode, uniform, field)``.

        Every force source — uniform body force, Boussinesq buoyancy, immersed
        boundary — is expressed as an acceleration and summed here, so the
        collision kernel applies one consistent Guo source term rather than
        several ad-hoc passes.  The uniform-only case stays a ``(2,)`` vector
        and costs no per-cell memory traffic.
        """
        field = None

        if self.buoyancy and self.g is not None:
            from .thermal import extract_T
            field = boussinesq_acceleration(
                extract_T(self.g), self.T_ref, self.g_gravity, self.beta, 2, axis=1
            )

        if self.ibm_enabled:
            ibm, self._ibm_force = ibm_forcing(
                self.f, self._ibm_cells, self._ibm_weights,
                (self._u_wall_x, self._u_wall_y), (self._ex, self._ey),
            )
            field = ibm if field is None else field + ibm

        if field is not None:
            field += self._acc_uniform[:, None, None]
            return FORCE_FIELD, self._acc_uniform, np.ascontiguousarray(field)

        mode = resolve_force_mode(self._acc_uniform, None)
        return mode, self._acc_uniform, self._acc_dummy

    def _work_buffers(self, f) -> tuple:
        """
        The pre- and post-streaming arrays for this step, recycled.

        Allocating two fresh Q x Ny x Nx arrays every step costs page faults
        on first write; three arrays rotate instead.  The array in ``self.f``
        is never handed out, and one set from outside is never taken into the
        pool, so nothing a caller holds is overwritten.  A reference kept to
        ``solver.f`` itself is valid until the step after next.
        """
        owned = getattr(self, "_pool", [])
        free = [b for b in owned if b is not f and b.shape == f.shape and b.dtype == f.dtype]
        while len(free) < 2:
            free.append(np.empty_like(f))
        self._pool = free[:2] + [b for b in owned if b is f]
        return free[0], free[1]

    def _relaxation_field(self, f) -> tuple:
        """
        (omega_field, use_omega_field) for the state ``f``.

        The subgrid model's local omega, then the wall model's on wall cells,
        so wall cells take the modelled value and everything else keeps the
        subgrid one.  Shared by the step and :meth:`surface_fields`, so the
        wall shear stress is read with the viscosity the step relaxed with.
        """
        omega_field = self._omega_dummy
        use_omega_field = False
        if self.les:
            omega_field = build_omega_field_2d(
                f, self.solid, self.fluid, self._base_nu, self.omega, self.les_cs,
                les_model=self.les_model,
                phi=self.phi, van_driest=self.van_driest, van_driest_A=self.van_driest_A,
            )
            use_omega_field = True
        if self.wall_model:
            if not use_omega_field:
                omega_field = np.full((self.Ny, self.Nx), self.omega)
                use_omega_field = True
            if self._wall_mask is None:
                self._wall_mask = wall_adjacent_mask(self.solid)
            _, _ux_w, _uy_w = self.macroscopic(f)
            omega_field = apply_wall_model(
                omega_field, (_ux_w, _uy_w), self.solid, self._base_nu,
                wall_distance=self.wall_model_distance, mask=self._wall_mask,
            )
        return omega_field, use_omega_field

    def _ibm_diagnostics(self) -> dict:
        """
        Force, moment and sectional profile on an immersed body.

        The body is a force field, so what it feels is the reaction to it:
        ``-rho a`` summed over the forced cells, the momentum it takes out of
        the flow each step.  There is no surface to split that into pressure
        and friction, so those come back as NaN rather than a guess.
        """
        nan = float("nan")
        fx, fy = -self._ibm_force
        y, x = np.unravel_index(self._ibm_cells, (self.Ny, self.Nx))
        rx = x - float(self._ref_center_x)
        ry = y - float(self._ref_center_y)
        return {
            "fx": float(fx.sum()), "fy": float(fy.sum()),
            "mz": float(np.sum(rx * fy - ry * fx)),
            "fx_p": nan, "fy_p": nan, "fx_v": nan, "fy_v": nan,
            "profile": {
                "y": list(range(self.Ny)),
                "fx": np.bincount(y, weights=fx, minlength=self.Ny).tolist(),
                "fy": np.bincount(y, weights=fy, minlength=self.Ny).tolist(),
            },
        }

    def _step(self) -> tuple:
        """Execute one LBM timestep. Returns instantaneous (Cd, Cl)."""
        f = self.f

        force_mode, acc_u, acc_f = self._build_acceleration()
        self._last_acc = (force_mode, acc_f)

        omega_field, use_omega_field = self._relaxation_field(f)
        omega_use = self.omega

        # 1+2. Collision (with Guo forcing).  `f_pre` is the post-collision,
        #      pre-streaming state: streaming always reads it and writes into a
        #      separate array, so it stays valid for mid-link bounce-back and
        #      the force evaluation without needing a snapshot copy.
        f_pre, f_post = self._work_buffers(f)
        if self.collision == "mrt":
            self._mrt_kernel.collide(
                f, f_pre, self._collide_solid, self._ex, self._ey, self._w,
                omega_field if use_omega_field else None,
                acc_u, acc_f, force_mode,
            )

        elif self.collision == "regularized":
            if self._use_numba and _kreg._HAS_NUMBA:
                _kreg.regularized_collision_kernel(
                    f, f_pre, self._collide_solid, omega_use,
                    self._ex, self._ey, self._w,
                    omega_field, use_omega_field,
                    acc_u, acc_f, force_mode,
                )
            else:
                _kreg.regularized_collision_numpy(
                    f, f_pre, self._collide_solid, omega_use,
                    self._ex, self._ey, self._w,
                    omega_field if use_omega_field else None,
                    self._acc_as_field(force_mode, acc_u, acc_f),
                )

        elif self.collision == "trt":
            if self._use_numba and _ktrt._HAS_NUMBA:
                _ktrt.trt_collision_kernel(
                    f, f_pre, self._collide_solid, omega_use,
                    self._ex, self._ey, self._w,
                    OPP.astype(np.int32), self.trt_lambda,
                    omega_field, use_omega_field,
                    acc_u, acc_f, force_mode,
                )
            else:
                _ktrt.trt_collision_numpy(
                    f, f_pre, self._collide_solid, omega_use,
                    self._ex, self._ey, self._w, self.trt_lambda,
                    omega_field if use_omega_field else None,
                    self._acc_as_field(force_mode, acc_u, acc_f),
                )

        elif self._use_numba:
            # Fused macroscopic + BGK collision
            _kernels.collision_kernel(
                f, f_pre, self._collide_solid, omega_use,
                self._ex, self._ey, self._w,
                omega_field, use_omega_field,
                acc_u, acc_f, force_mode,
            )

        else:
            # Pure-NumPy path — never dispatches to the JIT kernels even when
            # Numba is installed, so `backend="numpy"` means what it says.
            _kernels.collision_kernel_numpy(
                f, f_pre, self._collide_solid, omega_use,
                self._ex, self._ey, self._w,
                omega_field, use_omega_field,
                acc_u, acc_f, force_mode,
            )

        # 3. Push streaming into a fresh array (never writes to its source)
        if self._use_numba:
            _kernels.stream_kernel(f_pre, f_post, self._ex, self._ey)
        else:
            _kernels.stream_kernel_numpy(f_pre, f_post, self._ex, self._ey)

        # 5. Boundary conditions — order matters (same for both backends)
        if not self.ibm_enabled:
            if self.bouzidi:
                apply_bounce_back_bouzidi(f_post, f_pre, self.surface_links, self.q_vals,
                                          upstream=self._upstream())
            else:
                apply_bounce_back(f_post, f_pre, self.surface_links)

        if self.inlet_bc == "velocity":
            if self.synthetic_inflow:
                apply_inlet_velocity_field_regularized(
                    f_post,
                    np.full(self.Ny, self.u0, dtype=np.float64),
                    self._update_synthetic_inflow(),
                )
            else:
                apply_inlet_regularized(
                    f_post,
                    self.u0,
                    uy_amp=self.inlet_perturbation,
                    step=self.step_count + 1,
                )
        elif self.inlet_bc == "pressure":
            apply_inlet_zou_he_pressure(f_post, self.rho_in)

        if self.outlet_bc == "convective":
            apply_outlet_convective(f_post, self._f_outlet_prev, self.u0)
        elif self.outlet_bc == "pressure":
            apply_outlet_zou_he_pressure(f_post, self.rho_out)
        elif self.outlet_bc == "zerogradient":
            apply_outlet_zero_gradient(f_post)

        if self.sponge_thickness > 0:
            apply_sponge_relaxation_2d(
                f_post, self._sponge_sigma, self.u0,
                self._ex, self._ey, self._w,
            )

        if self.wall_bc == "slip":
            apply_slip_walls(f_post)
        elif self.wall_bc == "noslip":
            apply_noslip_walls(f_post)
        elif self.wall_bc == "moving":
            apply_moving_walls(
                f_post,
                u_top=self.wall_velocity_top,
                u_bottom=self.wall_velocity_bottom,
            )

        # Thermal step.  Buoyancy is no longer added here: it joins the
        # acceleration field consumed by collision, which is where the Guo
        # scheme requires it (and gives it the half-force correction).
        if self.thermal and self.g is not None:
            from .thermal import (
                collide_g_2d, stream_g_2d, extract_T, apply_temperature_bc_2d,
            )
            _, ux_now, uy_now = self.macroscopic(f_post)
            T_now = extract_T(self.g)
            g_post = collide_g_2d(self.g, ux_now, uy_now, T_now, self.omega_T, self.solid)
            g_post = stream_g_2d(g_post, self._ex, self._ey)
            apply_temperature_bc_2d(g_post, self.T_hot, self.T_cold, self._w, self._ex, self._ey)
            self.g = g_post

        self.f = f_post
        self.step_count += 1

        # 6. Forces — total, pressure/viscous split, moment and sectional
        #    profile all come out of one gather over the surface links.
        diag = surface_diagnostics_2d(
            f_pre,
            f_post,
            self.surface_links,
            center_x=self._ref_center_x,
            center_y=self._ref_center_y,
            ny=self.Ny,
        )
        if self.ibm_enabled:
            diag = self._ibm_diagnostics()
        Cd, Cl = forces_to_coefficients(
            diag["fx"], diag["fy"], self.rho0, self.u0, self.D
        )
        cdp, _, cdv, _ = split_to_coefficients(
            diag["fx_p"], diag["fy_p"], diag["fx_v"], diag["fy_v"],
            self.rho0, self.u0, self.D,
        )
        self._last_cd_p = cdp
        self._last_cd_v = cdv
        self._last_cm = moment_to_coefficient_2d(
            diag["mz"], self.rho0, self.u0, self.D
        )
        self._last_force_profile = diag["profile"]
        return Cd, Cl

    # ------------------------------------------------------------------
    # Public: run simulation
    # ------------------------------------------------------------------

    def run(
        self,
        steps: int,
        check_every: int = 500,
        verbose: bool = True,
        callback: Optional[Callable] = None,
        checkpoint_every: Optional[int] = None,
        checkpoint_dir: Optional[str] = None,
        auto_stop: bool = False,
        convergence_window: int = 5000,
        convergence_tol: float = 0.01,
        strouhal_window: int = 4096,
        strouhal_tol: float = 0.05,
        hdf5_path: Optional[str] = None,
        hdf5_every: Optional[int] = None,
        collect_statistics: bool = False,
        stats_start: Optional[int] = None,
        stats_every: int = 1,
    ) -> dict:
        """
        Run the simulation for `steps` timesteps.

        Parameters
        ----------
        steps            : int  — total LBM steps
        check_every      : int  — frequency of stability checks and stdout progress
        verbose          : bool — print per-check progress line
        callback         : optional callable(step, Cd, Cl, rho, ux, uy)
                           called every check_every steps
        checkpoint_every : optional int — save checkpoint every N steps
        checkpoint_dir   : optional str — directory for checkpoint files

        Returns
        -------
        dict  keys: Cd_mean, Cl_mean, Cd_std, Cl_std,
                    Cd_history, Cl_history, rho, ux, uy
        """
        if verbose:
            print(f"  Backend   : {self.backend}")
            print(f"  Collision : {self.collision}")

        from ..hdf5_writer import HDF5Writer
        hdf5_writer = HDF5Writer(hdf5_path, Ny=self.Ny, Nx=self.Nx, dims=2) if hdf5_path else None

        # Time averaging: skip the initial transient by default, using the
        # same 80/20 split the coefficient averages already use.
        self.stats = None
        if collect_statistics:
            first = steps // 5 if stats_start is None else int(stats_start)
            self.stats = FlowStatistics(
                shape=(self.Ny, self.Nx), components=2, start_step=first,
            )

        t_start    = time.perf_counter()
        avg_window = max(1, steps // 5)   # average over last 20 % of run
        stop_reason = "max_steps"
        last_convergence = None
        last_strouhal = None

        for step in range(1, steps + 1):
            Cd, Cl = self._step()
            self.Cd_history.append(Cd)
            self.Cl_history.append(Cl)
            self.Cm_history.append(getattr(self, "_last_cm", 0.0))
            self.Cd_p_history.append(getattr(self, "_last_cd_p", 0.0))
            self.Cd_v_history.append(getattr(self, "_last_cd_v", 0.0))

            if (
                self.stats is not None
                and self.stats.should_sample(step)
                and step % max(int(stats_every), 1) == 0
            ):
                _rho_s, _ux_s, _uy_s = self.macroscopic()
                self.stats.update(_ux_s, _uy_s, rho=_rho_s)

            if checkpoint_every and checkpoint_dir and step % checkpoint_every == 0:
                ckpt_path = pathlib.Path(checkpoint_dir) / f"checkpoint_{self.step_count:08d}.npz"
                self.save_checkpoint(str(ckpt_path))

            if hdf5_writer and hdf5_every and step % hdf5_every == 0:
                from .thermal import extract_T as _extract_T
                _rho, _ux, _uy = self.macroscopic()
                _scalar = _extract_T(self.g) if (self.thermal and self.g is not None) else None
                hdf5_writer.write_step(self.step_count, ux=_ux, uy=_uy, rho=_rho, scalar=_scalar)

            if step % check_every == 0:
                rho, ux, uy = self.macroscopic()
                check_stability(self.f, rho, ux, uy, step)

                elapsed        = time.perf_counter() - t_start
                steps_per_sec  = step / elapsed
                window         = min(check_every, len(self.Cd_history))
                Cd_avg         = float(np.mean(self.Cd_history[-window:]))
                Cl_avg         = float(np.mean(self.Cl_history[-window:]))

                if verbose:
                    print(
                        f"  step {step:6d}/{steps}  "
                        f"Cd={Cd_avg:+.4f}  Cl={Cl_avg:+.4f}  "
                        f"[{steps_per_sec:.0f} steps/s]",
                        flush=True,
                    )

                if callback is not None:
                    callback(step, Cd, Cl, rho, ux, uy)

                if auto_stop:
                    last_convergence, last_strouhal, should_stop = detect_statistical_stationarity(
                        self.Cd_history,
                        self.Cl_history,
                        self.D,
                        self.u0,
                        convergence_window=convergence_window,
                        convergence_tol=convergence_tol,
                        strouhal_window=strouhal_window,
                        strouhal_tol=strouhal_tol,
                    )
                    if should_stop:
                        stop_reason = "auto_converged"
                        break

        # Final macroscopic state
        rho, ux, uy        = self.macroscopic()
        self.rho, self.ux, self.uy = rho, ux, uy

        Cd_arr = np.array(self.Cd_history[-avg_window:])
        Cl_arr = np.array(self.Cl_history[-avg_window:])
        Cm_arr = np.array(self.Cm_history[-avg_window:]) if self.Cm_history else np.zeros(1)
        Cdp_arr = np.array(self.Cd_p_history[-avg_window:])
        Cdv_arr = np.array(self.Cd_v_history[-avg_window:])
        scalar = None
        scalar_stats = None
        if self.thermal and self.g is not None:
            from .thermal import extract_T
            scalar = extract_T(self.g)
            scalar_stats = {
                "enabled": True,
                "mean": float(np.mean(scalar)),
                "std": float(np.std(scalar)),
                "min": float(np.min(scalar)),
                "max": float(np.max(scalar)),
                "wall_hot": float(self.T_hot),
                "wall_cold": float(self.T_cold),
                "diffusivity": float(self.alpha_T),
                "buoyancy": bool(self.buoyancy),
                "gravity": float(self.g_gravity),
                "beta": float(self.beta),
                "reference": float(self.T_ref),
            }

        if hdf5_writer:
            hdf5_writer.close()
        _surface = self.surface_fields()
        return {
            "Cd_mean":    float(np.mean(Cd_arr)),
            "Cl_mean":    float(np.mean(Cl_arr)),
            "Cm_mean":    float(np.mean(Cm_arr)),
            "Cd_std":     float(np.std(Cd_arr)),
            "Cl_std":     float(np.std(Cl_arr)),
            "Cm_std":     float(np.std(Cm_arr)),
            "Cd_p_mean":  float(np.mean(Cdp_arr)),
            "Cd_v_mean":  float(np.mean(Cdv_arr)),
            "Cd_history": self.Cd_history,
            "Cl_history": self.Cl_history,
            "Cm_history": self.Cm_history,
            "Cd_p_history": self.Cd_p_history,
            "Cd_v_history": self.Cd_v_history,
            "observables": {
                "cd_spectrum": coefficient_spectrum(self.Cd_history),
                "cl_spectrum": coefficient_spectrum(self.Cl_history),
                "cm_spectrum": coefficient_spectrum(self.Cm_history),
                "force_profile_last": getattr(self, "_last_force_profile", None),
            },
            "steps_completed": self.step_count,
            "stop_reason": stop_reason,
            "convergence_report": last_convergence,
            "strouhal_report": last_strouhal,
            "statistics": self.stats.summary() if self.stats is not None else None,
            "mean_fields": self.stats.fields() if self.stats is not None else None,
            "surface": self.surface_summary(_surface),
            "surface_fields": _surface,
            "rho": rho,
            "ux":  ux,
            "uy":  uy,
            "scalar": scalar,
            "scalar_stats": scalar_stats,
        }

    # ------------------------------------------------------------------
    # Surface observables
    # ------------------------------------------------------------------

    def surface_fields(self) -> dict:
        """Per-link Cp, wall shear stress, friction velocity and y+."""
        omega_field, varies = self._relaxation_field(self.f)
        if not varies:
            omega_field = None
        return surface_fields(
            self.f, self.surface_links, e=E, w=W, omega=self.omega,
            rho_ref=self.rho0, u_ref=self.u0, omega_field=omega_field,
        )

    def surface_summary(self, fields: Optional[dict] = None) -> dict:
        """Scalar reduction of the surface observables, for results.json."""
        if fields is None:
            fields = self.surface_fields()
        summary = surface_summary(fields)
        if summary.get("links"):
            summary["cp_profile_y"] = surface_profile(
                fields, axis=0, length=self.Ny, quantity="cp"
            )
        return summary

    # ------------------------------------------------------------------
    # Checkpoint: save / load solver state
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str) -> None:
        """
        Save full solver state to a .npz file, including all init parameters.

        The companion `from_checkpoint(path)` classmethod can reconstruct the
        solver from scratch without requiring the caller to know any original
        parameters.
        """
        import json
        params = dict(
            Ny=self.Ny, Nx=self.Nx, omega=self.omega, u0=self.u0, D=self.D,
            rho0=self.rho0, wall_bc=self.wall_bc, inlet_bc=self.inlet_bc,
            outlet_bc=self.outlet_bc, rho_in=self.rho_in, rho_out=self.rho_out,
            inlet_perturbation=self.inlet_perturbation, trt_lambda=self.trt_lambda,
            sponge_thickness=self.sponge_thickness, sponge_strength=self.sponge_strength,
            les=self.les, les_cs=self.les_cs, ibm_enabled=self.ibm_enabled,
            les_model=self.les_model,
            bouzidi=self.bouzidi, van_driest=self.van_driest, van_driest_A=self.van_driest_A,
            wall_model=self.wall_model, wall_model_distance=self.wall_model_distance,
            wall_velocity_top=self.wall_velocity_top,
            wall_velocity_bottom=self.wall_velocity_bottom,
            body_force_x=self.body_force_x,
            body_force_y=self.body_force_y,
            synthetic_inflow=self.synthetic_inflow,
            synthetic_inflow_intensity=self.synthetic_inflow_intensity,
            thermal=self.thermal,
            T_hot=self.T_hot,
            T_cold=self.T_cold,
            alpha_T=self.alpha_T,
            buoyancy=self.buoyancy,
            g_gravity=self.g_gravity,
            beta=self.beta,
            T_ref=self.T_ref,
            collision=self.collision, backend=self.backend,
        )
        kwargs: dict = dict(
            f=self.f,
            f_outlet_prev=self._f_outlet_prev,
            solid=self.solid,
            Cd_history=np.array(self.Cd_history, dtype=np.float64),
            Cl_history=np.array(self.Cl_history, dtype=np.float64),
            Cm_history=np.array(self.Cm_history, dtype=np.float64),
            step_count=np.array(self.step_count, dtype=np.int64),
            surface_links=self.surface_links,
            q_vals=self.q_vals,
            params_json=np.array(json.dumps(params)),
        )
        if self.phi is not None:
            kwargs["phi"] = self.phi
        if self.g is not None:
            kwargs["g"] = self.g
        np.savez_compressed(path, **kwargs)

    def load_checkpoint(self, path: str) -> None:
        """
        Restore dynamic solver state (f, histories, step) from a .npz checkpoint.

        Call this on an already-constructed Solver when you have the geometry
        parameters at hand.  For a full stateless restart use `from_checkpoint`.
        """
        data = np.load(path, allow_pickle=False)
        self.f                = data["f"]
        self._f_outlet_prev   = data["f_outlet_prev"]
        self.Cd_history       = list(data["Cd_history"])
        self.Cl_history       = list(data["Cl_history"])
        if "Cm_history" in data:
            self.Cm_history = list(data["Cm_history"])
        self.step_count       = int(data["step_count"])
        if "g" in data:
            self.g = data["g"]
        # Restore pre-computed link tables so geometry doesn't need rebuilding
        if "surface_links" in data:
            self.surface_links = data["surface_links"]
        if "q_vals" in data:
            self.q_vals = data["q_vals"]
            if self.bouzidi and getattr(self, "phi", None) is not None:
                # q was the normal distance before the wall-fraction fix:
                # recompute it from phi instead of trusting the file
                self.q_vals = link_fractions(np.asarray(self.surface_links), np.asarray(self.phi))

    def _upstream(self) -> tuple:
        """Bouzidi's node behind each link (bouzidi_upstream), per link table."""
        links = self.surface_links
        cached = self._upstream_cache
        if cached is None or cached[0] is not links:
            cached = (links, bouzidi_upstream(np.asarray(links), self._collide_solid))
            self._upstream_cache = cached
        return cached[1]

    @classmethod
    def from_checkpoint(cls, path: str) -> "Solver":
        """
        Reconstruct a Solver from a checkpoint without any external parameters.

        The checkpoint must have been saved with the current `save_checkpoint`
        (which embeds all init params as JSON).  Returns a fully-initialised
        Solver ready to continue running.
        """
        import json
        data = np.load(path, allow_pickle=False)
        params = json.loads(str(data["params_json"]))
        solid = data["solid"]
        phi   = data["phi"] if "phi" in data else None
        solver = cls(solid=solid, phi=phi, **params)
        solver.load_checkpoint(path)
        return solver
