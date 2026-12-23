"""
3D LBM wind tunnel solver (D3Q19 or D3Q27).

Timestep loop:
  1. Fused macroscopic + collision → f_pre
  2. Push streaming f_pre → f_post.  Streaming never writes to its source, so
     f_pre stays available as the post-collision / pre-streaming state for
     bounce-back and forces.
     With Numba, BGK and regularized collide straight into f_post instead
     (one pass over memory, not two) and f_pre is refilled at the
     surface-link nodes only, which are all that read it.
  3. BCs: bounce-back → inlet → outlet → walls
  4. Forces: momentum exchange → Cd, Cl_y, Cl_z

Domain: (Q, Nz, Ny, Nx)
  x = streamwise, y = vertical (walls), z = spanwise (periodic default)

BC options
----------
inlet_bc  : "velocity"      — Zou-He 3D velocity (ux=u0, uy=uz=0)
outlet_bc : "convective"    — advective non-reflecting outflow (default)
            "zerogradient"  — copy from x=Nx-2
wall_bc   : "slip"          — specular reflection in y (default)
            "noslip"        — full bounce-back in y
            "moving"        — bounce-back with wall_velocity_top/_bottom in x
            "road"          — rolling road: the floor (y=0) moves at u0 in x,
                              the ceiling (y=Ny-1) is slip

Backend
-------
backend : "auto" | "numpy" | "numba"
"""

import numpy as np
import pathlib
import time
from typing import Callable, Optional, List

from .lattice3d import Lattice3D, compute_feq, compute_macroscopic, get_lattice3d
from . import kernels3d as _k3
from .kernels3d import collision_kernel_3d_xp, stream_kernel_3d_xp
from .kernels3d_mrt import MRTKernel3D
from .boundary3d import (
    apply_inlet_zou_he_3d,
    apply_inlet_sem_3d,
    apply_inlet_velocity_field_3d,
    apply_outlet_zero_gradient_3d,
    apply_outlet_convective_3d,
    apply_streamwise_periodic_3d,
    apply_recycling_rescaling_inlet_3d,
    apply_slip_walls_3d,
    apply_noslip_walls_3d,
    apply_moving_walls_3d,
    apply_rolling_road_3d,
    build_surface_links_3d,
    bouzidi_upstream_3d,
    link_fractions_3d,
    moving_wall_term_3d,
    apply_bounce_back_3d,
    apply_bounce_back_bouzidi_3d,
)
from ..forces3d import (
    compute_forces_3d,
    compute_force_split_3d,
    compute_force_moment_3d,
    forces_to_coefficients_3d,
    moments_to_coefficients_3d,
    spanwise_force_profile_3d,
    split_to_coefficients_3d,
    surface_diagnostics_3d,
    projected_frontal_area,
)
from ..diagnostics import check_stability, detect_statistical_stationarity
from ..statistics import FlowStatistics
from ..surface import surface_fields, surface_profile, surface_summary
from ..observables import coefficient_spectrum
from .sponge import build_sponge_sigma, apply_sponge_relaxation_3d
from .les import strain_rate_magnitude_3d, smagorinsky_nu_sgs, build_omega_field_3d
from .physics import base_nu_from_omega
from .wall_model import apply_wall_model, wall_adjacent_mask
from . import kernels3d_trt as _ktrt3
from . import kernels3d_reg as _kreg3
from .ibm_guo import ibm_cells, ibm_forcing
from .forcing import (
    FORCE_NONE, FORCE_UNIFORM, FORCE_FIELD,
    boussinesq_acceleration, dummy_force_field, resolve_force_mode,
    uniform_acceleration,
)


def _wall_contact_cells(solid: np.ndarray, lattice: Lattice3D) -> Optional[dict]:
    """
    The body's cells on the floor (y=0) and the ceiling (y=Ny-1), as the
    wall-contact correction needs them (see Solver3D._add_wall_contact_load):
    their signed count (+1 on the floor, -1 on the ceiling), the signed sum
    of their (x, y, z) positions, the signed count per z, and ``lift``, the
    force a unit density at rest pushes through the links a floor cell lacks.
    None when no body cell touches either wall, which is every body that
    stands clear of them.
    """
    solid = np.asarray(solid, dtype=bool)
    ny = solid.shape[1]
    sign = np.zeros(solid.shape, dtype=np.int64)
    sign[:, 0, :] = solid[:, 0, :]
    if ny > 1:
        sign[:, -1, :] -= solid[:, -1, :]
    if not sign.any():
        return None
    z, y, x = np.nonzero(sign)
    s = sign[z, y, x]
    up = lattice.y_plus
    return {
        "count": float(s.sum()),
        "position": np.array([np.dot(s, x), np.dot(s, y), np.dot(s, z)], dtype=np.float64),
        "profile": np.bincount(z, weights=s, minlength=solid.shape[0]).astype(np.float64),
        # 2 sum_{ey>0} w_i e_i: (0, 1/3, 0) on D3Q19 and D3Q27 alike
        "lift": 2.0 * (lattice.W[up][:, None] * lattice.E[up]).sum(axis=0).astype(np.float64),
    }


class Solver3D:
    def __init__(
        self,
        Nz: int,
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
        streamwise_bc: str = "open",
        backend: str = "auto",
        collision: str = "bgk",
        lattice: str = "d3q19",
        ref_area: Optional[float] = None,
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
        body_force_x: float = 0.0,
        body_force_y: float = 0.0,
        body_force_z: float = 0.0,
        wall_velocity_top: float = 0.0,
        wall_velocity_bottom: float = 0.0,
        synthetic_inflow: bool = False,
        synthetic_inflow_intensity: float = 0.03,
        synthetic_inflow_seed: int = 12345,
        sem_inlet: bool = False,
        sem_Tu: float = 0.05,
        sem_L_int: float = 10.0,
        sem_N: int = 200,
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
        Nz, Ny, Nx : int         — grid dimensions (span, height, streamwise)
        solid       : bool ndarray (Nz, Ny, Nx)
        omega       : float       — BGK relaxation rate (1/tau)
        u0          : float       — inlet velocity (lattice units)
        D           : float       — reference length (lattice cells)
        ref_area    : float       — frontal area for the force coefficients
                      (cells^2).  None measures it from the voxelised body,
                      which is right for any shape; pass the analytic value
                      (pi r^2 for a sphere) to match published coefficients
                      exactly.
        rho0        : float       — reference density
        wall_bc     : "slip" | "noslip" | "moving" | "road".  "road" is a
                      rolling road: a no-slip floor moving with the free
                      stream (u0 in +x), so no boundary layer grows on it,
                      under a slip ceiling -- the ground for a car.
        inlet_bc    : "velocity"  (only option in Phase 4)
        outlet_bc   : "convective" | "zerogradient"
        backend     : "auto" | "numpy" | "numba"
        collision   : "bgk" | "mrt" | "trt" | "regularized"
        lattice     : "d3q19" (default) | "d3q27".  d3q27 carries the
                      third-order equilibrium term and removes the O(u^3)
                      Galilean-invariance error for ~23% more work per
                      cell; see aero.lbm.lattice3d.  Not valid with mrt.
        inlet_perturbation : spanwise uz fraction of u0 at inlet
        """
        self.Nz = Nz
        self.Ny = Ny
        self.Nx = Nx
        self.solid = np.ascontiguousarray(solid, dtype=np.bool_)
        self.fluid = ~self.solid
        self.omega = omega
        self.u0 = u0
        self.D = D
        self.rho0 = rho0
        if ref_area is not None:
            self.ref_area = float(ref_area)
        else:
            self.ref_area = projected_frontal_area(np.asarray(solid, dtype=bool))
            if self.ref_area <= 0.0:
                # No body at all (a channel, a shear-wave box, a decomposition
                # slab that happens to miss the obstacle).  There is nothing
                # to normalise a force by, and nothing to compute one on, so
                # keep the coefficients finite with the old D^2 convention
                # rather than refusing to run.
                self.ref_area = float(D) * float(D)
        if self.ref_area <= 0.0:
            raise ValueError("ref_area must be positive")
        self.wall_bc = wall_bc
        self.inlet_bc = inlet_bc
        self.outlet_bc = outlet_bc
        if streamwise_bc not in ("open", "periodic", "recycling"):
            raise ValueError(
                f"Unknown streamwise_bc '{streamwise_bc}'. Choose 'open', 'periodic', or 'recycling'."
            )
        self.streamwise_bc = streamwise_bc
        self.inlet_perturbation = max(float(inlet_perturbation), 0.0)
        self.trt_lambda = float(trt_lambda)
        self.sponge_thickness = int(sponge_thickness)
        self.sponge_strength = float(sponge_strength)
        self.les = bool(les)
        self.les_cs = float(les_cs)
        if les_model not in ("smagorinsky", "wale", "smagorinsky_neq"):
            raise ValueError("les_model must be 'smagorinsky', 'wale' or 'smagorinsky_neq'.")
        if les_model == "smagorinsky_neq" and van_driest:
            raise ValueError("van_driest damping is not implemented for les_model='smagorinsky_neq'.")
        self.les_model = str(les_model)
        self.ibm_enabled = bool(ibm_enabled)
        self.phi = phi
        self.bouzidi = bool(bouzidi)
        self.van_driest = bool(van_driest)
        self.van_driest_A = float(van_driest_A)
        self.wall_model = bool(wall_model)
        self.wall_model_distance = float(wall_model_distance)
        self._wall_mask = None
        self.body_force_x = float(body_force_x)
        self.body_force_y = float(body_force_y)
        self.body_force_z = float(body_force_z)
        self.wall_velocity_top = float(wall_velocity_top)
        self.wall_velocity_bottom = float(wall_velocity_bottom)
        self.synthetic_inflow = bool(synthetic_inflow)
        self.synthetic_inflow_intensity = float(synthetic_inflow_intensity)
        self._rng = np.random.default_rng(int(synthetic_inflow_seed))
        self.sem_inlet = bool(sem_inlet)
        self._sem = None
        if self.sem_inlet:
            from .sem_inlet import SEMInlet
            self._sem = SEMInlet(Ny, Nz, u0, float(sem_Tu), float(sem_L_int), int(sem_N))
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

        self.lattice: Lattice3D = get_lattice3d(lattice)
        # MRT's moment matrix is built for the 19 D3Q19 directions specifically;
        # there is no meaningful way to apply it to 27.  Refuse rather than
        # transform in the wrong basis, which would look like it worked.
        if self.lattice.name != "d3q19" and collision == "mrt":
            raise ValueError(
                f"collision='mrt' is only implemented for D3Q19, not "
                f"{self.lattice.name}. Use 'bgk', 'trt' or 'regularized'."
            )

        # Backend
        self._xp = np
        self._use_cupy = False
        if backend == "auto":
            self._use_numba = _k3.HAS_NUMBA
        elif backend == "numba":
            if not _k3.HAS_NUMBA:
                raise ImportError("backend='numba' requested but Numba is not installed.")
            self._use_numba = True
        elif backend == "numpy":
            self._use_numba = False
        elif backend == "cupy":
            try:
                import cupy as cp  # type: ignore
                self._xp = cp
                self._use_cupy = True
                self._use_numba = False
            except ImportError:
                raise ImportError(
                    "backend='cupy' requested but cupy is not installed. "
                    "Install it with: pip install cupy-cudaXX"
                )
        else:
            raise ValueError(f"Unknown backend '{backend}'. Choose 'auto', 'numpy', 'numba', or 'cupy'.")
        self.backend: str = "cupy" if self._use_cupy else ("numba" if self._use_numba else "numpy")

        # Pre-cast lattice arrays
        _lat = self.lattice
        self.Q = _lat.Q
        self._ex = _lat.E[:, 0].astype(np.int32)
        self._ey = _lat.E[:, 1].astype(np.int32)
        self._ez = _lat.E[:, 2].astype(np.int32)
        self._w  = _lat.W.copy()
        # Keep numpy copies for thermal (needed even when CuPy overwrites above)
        self._ex_np = self._ex.copy()
        self._ey_np = self._ey.copy()
        self._ez_np = self._ez.copy()
        self._w_np  = _lat.W.copy()
        self._mrt_kernel = None

        self.solid = np.ascontiguousarray(solid, dtype=np.bool_)
        # With the immersed boundary on, the body exists only as a force:
        # every cell collides as fluid and there are no bounce-back links.
        # `solid` stays the geometric mask for display, area and diagnostics.
        self._collide_solid = np.zeros_like(self.solid) if self.ibm_enabled else self.solid
        _phi_for_q = phi if (bouzidi and phi is not None) else None
        self.surface_links, self.q_vals = build_surface_links_3d(
            self._collide_solid, _phi_for_q, lattice=_lat
        )
        # Bouzidi's near-wall branch reads the node behind each link's fluid
        # node: see _upstream(), rebuilt whenever the link table is replaced
        # (MPISolver3D cuts it to the owned slab, load_checkpoint restores it).
        self._upstream_cache = None
        # moving walls on the body (set_wall_velocity) and per-part forces
        # (set_link_labels): both per link, both off by default
        self._link_u_wall = None
        self._wall_term = None
        self._link_labels = None
        self._part_names: List[str] = []
        self.part_force_history: List[np.ndarray] = []
        self._ibm_cells = self._ibm_weights = None
        self._ibm_force = None
        if self.ibm_enabled:
            if phi is None:
                raise ValueError("ibm_enabled needs phi, the signed distance to the body.")
            self._ibm_cells, self._ibm_weights = ibm_cells(np.asarray(phi))

        # Initialize f to equilibrium
        rho_init = np.full((Nz, Ny, Nx), rho0)
        ux_init  = np.full((Nz, Ny, Nx), u0)
        uy_init  = np.zeros((Nz, Ny, Nx))
        uz_init  = np.zeros((Nz, Ny, Nx))
        self.f   = np.ascontiguousarray(
            compute_feq(rho_init, ux_init, uy_init, uz_init, _lat), dtype=np.float64
        )
        self._f_outlet_prev = self.f[:, :, :, -1].copy()
        if self.collision == "mrt":
            self._mrt_kernel = MRTKernel3D(omega, use_numba=self._use_numba)

        self._sponge_sigma = build_sponge_sigma(self.Nx, self.sponge_thickness, self.sponge_strength)
        self._u_wall_x = np.zeros((Nz, Ny, Nx))
        self._u_wall_y = np.zeros((Nz, Ny, Nx))
        self._u_wall_z = np.zeros((Nz, Ny, Nx))
        self._omega_dummy = np.zeros((Nz, Ny, Nx), dtype=np.float64)
        self._inlet_uy_field = np.zeros((Nz, Ny), dtype=np.float64)

        # Guo forcing: the uniform part is a (3,) vector, the dummy stands in
        # for the per-cell field on branches that never read it.
        self._acc_uniform = uniform_acceleration(
            self.body_force_x, self.body_force_y, self.body_force_z
        )
        self._acc_dummy = dummy_force_field(3)
        self._acc_uniform_dev = self._acc_uniform
        self._acc_dummy_dev = self._acc_dummy
        self._last_acc: tuple = (FORCE_NONE, self._acc_dummy)
        # CPU copies of the IBM wall-velocity fields: the acceleration field is
        # built on the host even when the distribution lives on the GPU.
        self._u_wall_x_np = np.zeros((Nz, Ny, Nx))
        self._u_wall_y_np = np.zeros((Nz, Ny, Nx))
        self._u_wall_z_np = np.zeros((Nz, Ny, Nx))
        self._inlet_uz_field = np.zeros((Nz, Ny), dtype=np.float64)

        # Transfer domain arrays to GPU when using CuPy
        if self._use_cupy:
            xp = self._xp
            self.f = xp.asarray(self.f)
            self._f_outlet_prev = xp.asarray(self._f_outlet_prev)
            self.solid = xp.asarray(self.solid)
            self._collide_solid = (xp.asarray(self._collide_solid) if self.ibm_enabled
                                   else self.solid)
            self._ex = xp.asarray(self._ex)
            self._ey = xp.asarray(self._ey)
            self._ez = xp.asarray(self._ez)
            self._w  = xp.asarray(self._w)
            self._omega_dummy = xp.asarray(self._omega_dummy)
            self._u_wall_x = xp.asarray(self._u_wall_x)
            self._u_wall_y = xp.asarray(self._u_wall_y)
            self._u_wall_z = xp.asarray(self._u_wall_z)
            self.surface_links = xp.asarray(self.surface_links)
            self.q_vals = xp.asarray(self.q_vals)
            self._acc_uniform_dev = xp.asarray(self._acc_uniform)
            self._acc_dummy_dev = xp.asarray(self._acc_dummy)
            self._last_acc = (FORCE_NONE, self._acc_dummy_dev)

        self.step_count: int = 0

        # Thermal distribution
        self.g: Optional[np.ndarray] = None
        if self.thermal:
            from .thermal import init_g_3d
            self.g = init_g_3d(self.T_ref, Nz, Ny, Nx, self._w_np, self._ex_np, self._ey_np, self._ez_np)

        self.Cd_history: List[float] = []
        self.Cly_history: List[float] = []
        self.Clz_history: List[float] = []
        self.Cmx_history: List[float] = []
        self.Cmy_history: List[float] = []
        self.Cmz_history: List[float] = []
        self.Cd_p_history: List[float] = []
        self.Cd_v_history: List[float] = []
        solid_z, solid_y, solid_x = np.where(self.solid)
        self._ref_center_z = float(np.mean(solid_z)) if solid_z.size else 0.5 * (Nz - 1)
        self._ref_center_y = float(np.mean(solid_y)) if solid_y.size else 0.5 * (Ny - 1)
        self._ref_center_x = float(np.mean(solid_x)) if solid_x.size else 0.5 * (Nx - 1)
        # the body's cells on the floor and ceiling (a car on the road),
        # whose covered faces the forces add back in _add_wall_contact_load
        self._wall_contact = _wall_contact_cells(np.asarray(solid, dtype=bool), self.lattice)
        self._inlet_fluid = ~np.asarray(solid, dtype=bool)[:, :, min(1, Nx - 1)]

    def _update_synthetic_inflow(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.synthetic_inflow:
            shape = (self.Nz, self.Ny)
            return np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64)
        noise_y = self._rng.standard_normal((self.Nz, self.Ny))
        noise_z = self._rng.standard_normal((self.Nz, self.Ny))
        filt_y = (
            noise_y + np.roll(noise_y, 1, axis=0) + np.roll(noise_y, -1, axis=0)
            + np.roll(noise_y, 1, axis=1) + np.roll(noise_y, -1, axis=1)
        ) / 5.0
        filt_z = (
            noise_z + np.roll(noise_z, 1, axis=0) + np.roll(noise_z, -1, axis=0)
            + np.roll(noise_z, 1, axis=1) + np.roll(noise_z, -1, axis=1)
        ) / 5.0
        self._inlet_uy_field = 0.8 * self._inlet_uy_field + 0.2 * filt_y
        self._inlet_uz_field = 0.8 * self._inlet_uz_field + 0.2 * filt_z
        self._inlet_uy_field -= float(np.mean(self._inlet_uy_field))
        self._inlet_uz_field -= float(np.mean(self._inlet_uz_field))
        target = self.synthetic_inflow_intensity * self.u0
        rms = float(np.sqrt(np.mean(self._inlet_uy_field ** 2 + self._inlet_uz_field ** 2)))
        if rms > 1e-12 and target > 0.0:
            scale = target / rms
            self._inlet_uy_field *= scale
            self._inlet_uz_field *= scale
        return self._inlet_uy_field.copy(), self._inlet_uz_field.copy()

    # ------------------------------------------------------------------

    def macroscopic(self, f: Optional[np.ndarray] = None) -> tuple:
        """
        ``(rho, ux, uy, uz)`` including the Guo half-force correction.

        With a force present the physical velocity is ``(sum e_i f_i + F/2)/rho``.
        Reporting the bare moment sum instead understates the velocity by
        ``a/2`` everywhere the force acts.
        """
        if f is None:
            f = self.f
        if self._use_cupy and isinstance(f, np.ndarray) is False:
            f = f.get()
        rho, ux, uy, uz = compute_macroscopic(f, self.lattice)
        mode, field = self._last_acc
        if mode == FORCE_UNIFORM:
            ux = ux + 0.5 * self._acc_uniform[0]
            uy = uy + 0.5 * self._acc_uniform[1]
            uz = uz + 0.5 * self._acc_uniform[2]
        elif mode == FORCE_FIELD:
            acc = field.get() if hasattr(field, "get") else field
            ux = ux + 0.5 * acc[0]
            uy = uy + 0.5 * acc[1]
            uz = uz + 0.5 * acc[2]
        if mode != FORCE_NONE:
            solid = self.solid.get() if hasattr(self.solid, "get") else self.solid
            ux = np.where(solid, 0.0, ux)
            uy = np.where(solid, 0.0, uy)
            uz = np.where(solid, 0.0, uz)
        return rho, ux, uy, uz

    def _acc_as_field(self, mode: int, acc_u: np.ndarray, acc_f: np.ndarray):
        """Expand the force to a full field, for kernels that only take one."""
        if mode == FORCE_NONE:
            return None
        if mode == FORCE_UNIFORM:
            return np.broadcast_to(
                acc_u[:, None, None, None], (3, self.Nz, self.Ny, self.Nx)
            )
        return acc_f

    def _build_acceleration(self) -> tuple:
        """
        Total acceleration for this step, as ``(mode, uniform, field)``.

        Every force source — uniform body force, Boussinesq buoyancy, immersed
        boundary — is expressed as an acceleration and summed here, so the
        collision kernel applies one consistent Guo source term rather than
        several ad-hoc passes.  The uniform-only case stays a ``(3,)`` vector
        and costs no per-cell memory traffic.
        """
        field = None

        if self.buoyancy and self.g is not None:
            from .thermal import extract_T
            field = boussinesq_acceleration(
                extract_T(self.g), self.T_ref, self.g_gravity, self.beta, 3, axis=1
            )

        if self.ibm_enabled:
            f_cpu = self.f.get() if self._use_cupy else self.f
            ibm, self._ibm_force = ibm_forcing(
                f_cpu, self._ibm_cells, self._ibm_weights,
                (self._u_wall_x_np, self._u_wall_y_np, self._u_wall_z_np),
                (self._ex_np, self._ey_np, self._ez_np),
            )
            field = ibm if field is None else field + ibm

        if field is not None:
            field = np.ascontiguousarray(field + self._acc_uniform[:, None, None, None])
            if self._use_cupy:
                field = self._xp.asarray(field)
            return FORCE_FIELD, self._acc_uniform_dev, field

        mode = resolve_force_mode(self._acc_uniform, None)
        return mode, self._acc_uniform_dev, self._acc_dummy_dev

    def _work_buffers(self, f) -> tuple:
        """
        The pre- and post-streaming arrays for this step, recycled.

        Allocating two Q x Nz x Ny x Nx arrays every step cost more than the
        streaming itself: fresh pages fault in on first write (about 9 ms a
        step on a 96x48x48 grid).  Three arrays rotate instead.  The array in
        ``self.f`` is never handed out, and one set from outside (a test, a
        checkpoint) is never taken into the pool, so nothing a caller holds
        is overwritten.  A reference kept to ``solver.f`` itself is only valid
        until the step after next -- copy it to keep it longer.
        """
        owned = getattr(self, "_pool", [])
        free = [b for b in owned if b is not f and b.shape == f.shape and b.dtype == f.dtype]
        while len(free) < 2:
            free.append(self._xp.empty_like(f))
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
            omega_field = build_omega_field_3d(
                f, self.solid, self.fluid, self._base_nu, self.omega, self.les_cs,
                les_model=self.les_model,
                phi=self.phi, van_driest=self.van_driest, van_driest_A=self.van_driest_A,
                lattice=self.lattice,
            )
            use_omega_field = True
        if self.wall_model:
            if not use_omega_field:
                omega_field = np.full((self.Nz, self.Ny, self.Nx), self.omega)
                use_omega_field = True
            if self._wall_mask is None:
                self._wall_mask = wall_adjacent_mask(
                    self.solid.get() if self._use_cupy else self.solid
                )
            _, _ux_w, _uy_w, _uz_w = self.macroscopic(f)
            solid_cpu = self.solid.get() if self._use_cupy else self.solid
            omega_field = apply_wall_model(
                omega_field, (_ux_w, _uy_w, _uz_w), solid_cpu, self._base_nu,
                wall_distance=self.wall_model_distance, mask=self._wall_mask,
            )
        return omega_field, use_omega_field

    def _link_nodes(self) -> tuple:
        """
        (z, y, x) of every node whose post-collision state bounce-back and the
        force read: each surface link's fluid node and, with Bouzidi, the
        node behind it that the near-wall branch reads.  Cached per link
        table.
        """
        links = self.surface_links
        cached = getattr(self, "_link_nodes_cache", None)
        if cached is None or cached[0] is not links:
            nodes = np.asarray(links)[:, 1:4].astype(np.int64)
            up = self._upstream() if self.bouzidi else None
            if up is not None:
                zu, yu, xu, ok = up
                behind = np.stack((zu[ok], yu[ok], xu[ok]), axis=1).astype(np.int64)
                nodes = np.concatenate((nodes, behind), axis=0)
            nodes = np.unique(nodes, axis=0)
            cached = (links, tuple(np.ascontiguousarray(nodes[:, j]) for j in range(3)))
            self._link_nodes_cache = cached
        return cached[1]

    def _upstream(self) -> tuple:
        """Bouzidi's node behind each link (bouzidi_upstream_3d), per link table."""
        links = self.surface_links
        cached = self._upstream_cache
        if cached is None or cached[0] is not links:
            solid = self._collide_solid.get() if self._use_cupy else self._collide_solid
            up = bouzidi_upstream_3d(np.asarray(links.get() if self._use_cupy else links), solid,
                                     lattice=self.lattice,
                                     periodic_x=self.streamwise_bc == "periodic")
            cached = (links, up)
            self._upstream_cache = cached
        return cached[1]

    def _per_link(self, arr, setter: str):
        """A per-link array set for the current link table, else an error."""
        if arr is not None and len(arr) != len(self.surface_links):
            raise RuntimeError(
                f"the surface links changed after {setter}(); call it again for the new table")
        return arr

    def link_wall_points(self) -> np.ndarray:
        """
        Where each surface link meets the wall, (N_links, 3) as x y z in the
        solver's node coordinates (node (z, y, x) at (x, y, z)): the fluid
        node plus q e_i, with q = 1/2 unless Bouzidi is on.
        """
        links = np.asarray(self.surface_links)
        q = np.asarray(self.q_vals, dtype=np.float64) if self.bouzidi else np.full(len(links), 0.5)
        e = self.lattice.E[links[:, 0]].astype(np.float64)
        return np.stack((links[:, 3] + q * e[:, 0], links[:, 2] + q * e[:, 1],
                         links[:, 1] + q * e[:, 2]), axis=1)

    def set_wall_velocity(self, u_wall: Optional[np.ndarray]) -> None:
        """
        Make the body's surface move: ``u_wall`` is the wall's velocity where
        each surface link meets it, (N_links, 3) as x y z in lattice units
        (see :meth:`link_wall_points`), or None for a still body.  The shape
        stays put -- this is a wall sliding along itself, such as a wheel
        turning about its axle -- so it suits only motion tangent to the
        surface.  Bounce-back adds the moving-wall term and the force takes
        the moving-wall correction of Wen et al. (2014).
        """
        if u_wall is None:
            self._link_u_wall = self._wall_term = None
            return
        if self._use_cupy:
            raise NotImplementedError("moving body walls are CPU only")
        u = np.ascontiguousarray(u_wall, dtype=np.float64)
        if u.shape != (len(self.surface_links), 3):
            raise ValueError(f"u_wall must be ({len(self.surface_links)}, 3), got {u.shape}")
        self._link_u_wall = u
        self._wall_term = moving_wall_term_3d(self.surface_links, u, lattice=self.lattice)

    def set_link_labels(self, labels: Optional[np.ndarray], names: Optional[List[str]] = None) -> None:
        """
        Split the force by part: ``labels`` gives each surface link's part
        (an int in 0..n-1, usually the part of its solid cell), ``names`` the
        parts' names.  Each step then appends the parts' forces, (n, 3) x y z
        in lattice units, to :attr:`part_force_history`.  Each part's force
        is taken against the free stream's pressure (the reference state
        ``2 w_i rho_inf`` comes off every link), so the parts add up to the
        body's total, floor-contact load included.
        """
        if labels is None:
            self._link_labels, self._part_names = None, []
            return
        lab = np.ascontiguousarray(labels, dtype=np.int64)
        if lab.shape != (len(self.surface_links),):
            raise ValueError(f"labels must be ({len(self.surface_links)},), got {lab.shape}")
        n = int(lab.max()) + 1 if lab.size else 0
        self._link_labels = lab
        self._part_names = list(names) if names is not None else [f"part {k}" for k in range(n)]
        if len(self._part_names) < n:
            raise ValueError("fewer names than labels")

    def _ibm_diagnostics(self) -> dict:
        """
        Force, moments and spanwise profile on an immersed body.

        The body is a force field, so what it feels is the reaction to it:
        ``-rho a`` summed over the forced cells, the momentum it takes out of
        the flow each step.  There is no surface to split that into pressure
        and friction, so those come back as NaN rather than a guess.
        """
        nan = float("nan")
        out = {k: nan for k in ("fx_p", "fy_p", "fz_p", "fx_v", "fy_v", "fz_v")}
        body = -self._ibm_force                               # (3, n): x, y, z
        z, y, x = np.unravel_index(self._ibm_cells, (self.Nz, self.Ny, self.Nx))
        rx = x - float(self._ref_center_x)
        ry = y - float(self._ref_center_y)
        rz = z - float(self._ref_center_z)
        fx, fy, fz = body
        out.update({
            "fx": float(fx.sum()), "fy": float(fy.sum()), "fz": float(fz.sum()),
            "mx": float(np.sum(ry * fz - rz * fy)),
            "my": float(np.sum(rz * fx - rx * fz)),
            "mz": float(np.sum(rx * fy - ry * fx)),
            "profile": {
                "z": list(range(self.Nz)),
                "fx": np.bincount(z, weights=fx, minlength=self.Nz).tolist(),
                "fy": np.bincount(z, weights=fy, minlength=self.Nz).tolist(),
                "fz": np.bincount(z, weights=fz, minlength=self.Nz).tolist(),
            },
        })
        return out

    def _step(self) -> tuple:
        f = self.f

        force_mode, acc_u, acc_f = self._build_acceleration()
        self._last_acc = (force_mode, acc_f)

        omega_field, use_omega_field = self._relaxation_field(f)
        omega_use = self.omega

        # Collision. `f_pre` is the post-collision, pre-streaming state:
        # streaming always reads it and writes into a separate array, so it
        # stays valid for mid-link bounce-back and the force evaluation
        # without needing a snapshot copy.
        #
        # The BGK and regularized kernels can instead push each value straight
        # to its streamed position (`fuse`), which saves a full pass over
        # memory.  Only the surface-link nodes ever read `f_pre` (bounce-back
        # and the momentum-exchange force), so it is then filled at those
        # nodes alone, from where the values landed.
        xp = self._xp
        f_pre, f_post = self._work_buffers(f)
        fuse = (
            self._use_numba and not self._use_cupy and getattr(self, "_fuse_ok", True)
            and (self.collision == "bgk" and _k3.HAS_NUMBA
                 or self.collision == "regularized" and _kreg3._HAS_NUMBA)
        )
        f_coll = f_post if fuse else f_pre
        if self.collision == "mrt":
            self._mrt_kernel.collide(
                f, f_pre, self._collide_solid, self._ex, self._ey, self._ez, self._w,
                omega_field if use_omega_field else None,
                acc_u, acc_f, force_mode,
            )
        elif self.collision == "regularized":
            if self._use_numba and _kreg3._HAS_NUMBA:
                _kreg3.regularized_collision_kernel_3d(
                    f, f_coll, self._collide_solid, omega_use,
                    self._ex, self._ey, self._ez, self._w,
                    omega_field, use_omega_field,
                    acc_u, acc_f, force_mode, self.lattice.h3_factor, fuse,
                )
            else:
                _kreg3.regularized_collision_numpy_3d(
                    f, f_pre, self._collide_solid, omega_use,
                    self._ex, self._ey, self._ez, self._w,
                    omega_field if use_omega_field else None,
                    self._acc_as_field(force_mode, acc_u, acc_f),
                    self.lattice,
                )

        elif self.collision == "trt":
            if self._use_numba and _ktrt3._HAS_NUMBA:
                _ktrt3.trt_collision_kernel_3d(
                    f, f_pre, self._collide_solid, omega_use,
                    self._ex, self._ey, self._ez, self._w,
                    self.lattice.OPP.astype(np.int32), self.trt_lambda,
                    omega_field, use_omega_field,
                    acc_u, acc_f, force_mode, self.lattice.h3_factor,
                )
            else:
                _ktrt3.trt_collision_numpy_3d(
                    f, f_pre, self._collide_solid, omega_use,
                    self._ex, self._ey, self._ez, self._w, self.trt_lambda,
                    omega_field if use_omega_field else None,
                    self._acc_as_field(force_mode, acc_u, acc_f),
                    self.lattice,
                )
        elif self._use_cupy:
            collision_kernel_3d_xp(
                f, f_pre, self._collide_solid, omega_use,
                self._ex, self._ey, self._ez, self._w,
                omega_field, use_omega_field,
                acc_u, acc_f, force_mode, xp=xp, h3=self.lattice.h3_factor,
            )
        elif self._use_numba:
            _k3.collision_kernel_3d(
                f, f_coll, self._collide_solid, omega_use,
                self._ex, self._ey, self._ez, self._w,
                omega_field, use_omega_field,
                acc_u, acc_f, force_mode, self.lattice.h3_factor, fuse,
            )
        else:
            # Pure-NumPy path — never dispatches to the JIT kernels even when
            # Numba is installed, so `backend="numpy"` means what it says.
            _k3.collision_kernel_3d_numpy(
                f, f_pre, self._collide_solid, omega_use,
                self._ex, self._ey, self._ez, self._w,
                omega_field, use_omega_field,
                acc_u, acc_f, force_mode, self.lattice.h3_factor,
            )

        # Push streaming into a fresh array (never writes to its source)
        if fuse:
            _k3.gather_prestream_3d(f_post, f_pre, *self._link_nodes(),
                                    self._ex, self._ey, self._ez)
        elif self._use_cupy:
            stream_kernel_3d_xp(f_pre, f_post, self._ex, self._ey, self._ez, xp=xp)
        elif self._use_numba:
            _k3.stream_kernel_3d(f_pre, f_post, self._ex, self._ey, self._ez)
        else:
            _k3.stream_kernel_3d_numpy(f_pre, f_post, self._ex, self._ey, self._ez)

        # BCs
        if not self.ibm_enabled:
            wall_term = self._per_link(self._wall_term, "set_wall_velocity")
            if self.bouzidi:
                apply_bounce_back_bouzidi_3d(
                    f_post, f_pre, self.surface_links, self.q_vals,
                    lattice=self.lattice, upstream=self._upstream(),
                    wall_term=wall_term,
                )
            else:
                apply_bounce_back_3d(
                    f_post, f_pre, self.surface_links, lattice=self.lattice,
                    wall_term=wall_term,
                )

        if self.streamwise_bc == "open":
            if self.inlet_bc == "velocity":
                if self._sem is not None:
                    self._sem.step()
                    du, dv, dw = self._sem.fluctuation()
                    apply_inlet_sem_3d(
                        f_post, self.u0, du, dv, dw, lattice=self.lattice,
                        use_numba=self._use_numba,
                    )
                elif self.synthetic_inflow:
                    uy_in, uz_in = self._update_synthetic_inflow()
                    apply_inlet_velocity_field_3d(
                        f_post,
                        np.full((self.Nz, self.Ny), self.u0, dtype=np.float64),
                        uy_in,
                        uz_in,
                        lattice=self.lattice,
                        use_numba=self._use_numba,
                    )
                else:
                    apply_inlet_zou_he_3d(
                        f_post,
                        self.u0,
                        uz_amp=self.inlet_perturbation,
                        step=self.step_count + 1,
                        lattice=self.lattice,
                        use_numba=self._use_numba,
                    )

            if self.outlet_bc == "convective":
                apply_outlet_convective_3d(f_post, self._f_outlet_prev, self.u0,
                                           use_numba=self._use_numba)
            else:
                apply_outlet_zero_gradient_3d(f_post)
        elif self.streamwise_bc == "periodic":
            apply_streamwise_periodic_3d(f_post)
        elif self.streamwise_bc == "recycling":
            apply_recycling_rescaling_inlet_3d(
                f_post, self.u0, lattice=self.lattice
            )

        if self.sponge_thickness > 0:
            apply_sponge_relaxation_3d(
                f_post, self._sponge_sigma, self.u0,
                self._ex, self._ey, self._ez, self._w,
            )

        if self.wall_bc == "slip":
            apply_slip_walls_3d(f_post, lattice=self.lattice)
        elif self.wall_bc == "noslip":
            apply_noslip_walls_3d(f_post, lattice=self.lattice)
        elif self.wall_bc == "moving":
            apply_moving_walls_3d(
                f_post,
                u_top=self.wall_velocity_top,
                u_bottom=self.wall_velocity_bottom,
                lattice=self.lattice,
            )
        elif self.wall_bc == "road":
            apply_rolling_road_3d(f_post, self.u0, lattice=self.lattice)

        # Thermal step (CPU only; g stays on numpy even with CuPy f)
        # Buoyancy is no longer added here: it joins the acceleration field
        # consumed by collision, which is where the Guo scheme requires it
        # (and gives it the half-force correction).
        if self.thermal and self.g is not None:
            from .thermal import (
                collide_g_3d, stream_g_3d, extract_T, apply_temperature_bc_3d,
            )
            rho_now, ux_now, uy_now, uz_now = self.macroscopic(f_post)
            T_now = extract_T(self.g)
            solid_cpu = self.solid.get() if self._use_cupy else self.solid
            g_post = collide_g_3d(self.g, ux_now, uy_now, uz_now, T_now, self.omega_T, solid_cpu)
            g_post = stream_g_3d(g_post, self._ex_np, self._ey_np, self._ez_np)
            apply_temperature_bc_3d(g_post, self.T_hot, self.T_cold, self._w_np, self._ex_np, self._ey_np, self._ez_np)
            self.g = g_post

        self.f = f_post
        self.step_count += 1

        # For force computation, bring GPU arrays to CPU if needed
        if self._use_cupy:
            f_pre_cpu  = f_pre.get()
            f_post_cpu = f_post.get()
            links_cpu  = self.surface_links.get()
        else:
            f_pre_cpu  = f_pre
            f_post_cpu = f_post
            links_cpu  = self.surface_links

        # Total force, pressure/viscous split, moments and the sectional
        # profile all come out of one gather over the surface links.
        labels = None if self.ibm_enabled else self._per_link(self._link_labels, "set_link_labels")
        diag = surface_diagnostics_3d(
            f_pre_cpu,
            f_post_cpu,
            links_cpu,
            center_x=self._ref_center_x,
            center_y=self._ref_center_y,
            center_z=self._ref_center_z,
            nz=self.Nz,
            lattice=self.lattice,
            link_u_wall=None if self.ibm_enabled else self._per_link(self._link_u_wall, "set_wall_velocity"),
            link_labels=labels,
            n_labels=len(self._part_names),
            rho_ref=self._rho_inf(f_post_cpu) if labels is not None else None,
        )
        if self.ibm_enabled:
            diag = self._ibm_diagnostics()
        elif self._wall_contact is not None:
            self._add_wall_contact_load(diag, f_post_cpu)
        if labels is not None:
            self.part_force_history.append(np.asarray(diag["parts"], dtype=np.float64))
        Cd, Cly, Clz = forces_to_coefficients_3d(
            diag["fx"], diag["fy"], diag["fz"], self.rho0, self.u0, self.ref_area
        )
        cdp, _, _, cdv, _, _ = split_to_coefficients_3d(
            diag["fx_p"], diag["fy_p"], diag["fz_p"],
            diag["fx_v"], diag["fy_v"], diag["fz_v"],
            self.rho0, self.u0, self.ref_area,
        )
        self._last_cd_p = cdp
        self._last_cd_v = cdv
        cmx, cmy, cmz = moments_to_coefficients_3d(
            diag["mx"], diag["my"], diag["mz"], self.rho0, self.u0, self.ref_area, self.D
        )
        self._last_cmx = cmx
        self._last_cmy = cmy
        self._last_cmz = cmz
        self._last_spanwise_profile = diag["profile"]
        return Cd, Cly, Clz

    def _add_wall_contact_load(self, diag: dict, f_post: np.ndarray) -> None:
        """
        Add the free stream's pressure on the faces the floor and ceiling cover.

        Momentum exchange sums the absolute pressure, ``rho c_s^2``, over the
        links.  Round a closed body that constant cancels exactly.  A body
        standing on the floor -- a car on the rolling road -- has faces the
        floor covers, and the links into them do not exist, so the absolute
        pressure on its top pushes it into the floor with nothing to balance
        it: ``p A_contact``, which is no aerodynamic force at all.  An 8x12
        cell block standing on the road read Cl_y = -568 for it.  A tunnel's
        balance is zeroed wind-off for the same reason.

        Each floor cell lacks the links of every direction with ``e_y > 0``,
        which at rest carry ``2 w_i rho e_i``; added back at the free
        stream's static density, the force is the one against ``p_inf``,
        exactly as on a body clear of the walls (the moment's arm is the
        cell's position: the missing links' ``e_i x e_i`` vanish).  ``p_inf``
        is what an upstream tapping reads: the mean density over the fluid
        of the plane x = 1.
        """
        wc = self._wall_contact
        rho_inf = self._rho_inf(f_post)
        lift = rho_inf * wc["lift"]
        force = wc["count"] * lift
        arm = wc["position"] - wc["count"] * np.array(
            [self._ref_center_x, self._ref_center_y, self._ref_center_z])
        moment = np.cross(arm, lift)
        for k, a in enumerate("xyz"):
            diag["f" + a] += float(force[k])
            diag["f" + a + "_p"] += float(force[k])       # a pressure, all of it
            diag["m" + a] += float(moment[k])
        prof = diag.get("profile")
        if prof is not None:
            for k, a in enumerate("xyz"):
                if lift[k] != 0.0:
                    prof["f" + a] = (np.asarray(prof["f" + a]) + wc["profile"] * lift[k]).tolist()

    def _rho_inf(self, f_post: np.ndarray) -> float:
        """The free stream's density: the mean over the fluid of the plane x = 1."""
        fluid = getattr(self, "_inlet_fluid", None)
        if fluid is None:
            fluid = self._inlet_fluid = ~np.asarray(self.solid, dtype=bool)[:, :, min(1, self.Nx - 1)]
        rho_plane = f_post[:, :, :, min(1, self.Nx - 1)].sum(axis=0)
        return float(rho_plane[fluid].mean()) if fluid.any() else float(self.rho0)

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
        Run the 3D simulation for `steps` timesteps.

        Returns
        -------
        dict  keys: Cd_mean, Cly_mean, Clz_mean, Cd_std, Cly_std, Clz_std,
                    Cd_history, Cly_history, Clz_history, rho, ux, uy, uz
        """
        if verbose:
            print(f"  Backend   : {self.backend}  (3D D3Q19)")
            print(f"  Collision : {self.collision}")

        from ..hdf5_writer import HDF5Writer
        hdf5_writer = (
            HDF5Writer(hdf5_path, Nz=self.Nz, Ny=self.Ny, Nx=self.Nx, dims=3)
            if hdf5_path else None
        )

        # Time averaging: skip the initial transient by default, using the
        # same 80/20 split the coefficient averages already use.
        self.stats = None
        if collect_statistics:
            first = steps // 5 if stats_start is None else int(stats_start)
            self.stats = FlowStatistics(
                shape=(self.Nz, self.Ny, self.Nx), components=3, start_step=first,
            )

        t_start    = time.perf_counter()
        avg_window = max(1, steps // 5)
        stop_reason = "max_steps"
        last_convergence = None
        last_strouhal = None

        for step in range(1, steps + 1):
            Cd, Cly, Clz = self._step()
            self.Cd_history.append(Cd)
            self.Cly_history.append(Cly)
            self.Clz_history.append(Clz)
            self.Cmx_history.append(getattr(self, "_last_cmx", 0.0))
            self.Cmy_history.append(getattr(self, "_last_cmy", 0.0))
            self.Cmz_history.append(getattr(self, "_last_cmz", 0.0))
            self.Cd_p_history.append(getattr(self, "_last_cd_p", 0.0))
            self.Cd_v_history.append(getattr(self, "_last_cd_v", 0.0))

            if (
                self.stats is not None
                and self.stats.should_sample(step)
                and step % max(int(stats_every), 1) == 0
            ):
                _rho_s, _ux_s, _uy_s, _uz_s = self.macroscopic()
                self.stats.update(_ux_s, _uy_s, _uz_s, rho=_rho_s)

            if checkpoint_every and checkpoint_dir and step % checkpoint_every == 0:
                ckpt = pathlib.Path(checkpoint_dir) / f"checkpoint3d_{self.step_count:08d}.npz"
                self.save_checkpoint(str(ckpt))

            if hdf5_writer and hdf5_every and step % hdf5_every == 0:
                from .thermal import extract_T as _extract_T
                _rho, _ux, _uy, _uz = self.macroscopic()
                _scalar = _extract_T(self.g) if (self.thermal and self.g is not None) else None
                hdf5_writer.write_step(self.step_count, ux=_ux, uy=_uy, uz=_uz, rho=_rho, scalar=_scalar)

            if step % check_every == 0:
                # Use scalar stability check on the midplane slice
                f_mid = self.f[:, self.Nz // 2, :, :]
                rho_s = f_mid.sum(axis=0)
                inv_r = np.where(rho_s > 0, 1.0 / rho_s, 0.0)
                ux_s  = inv_r * np.einsum('i,iyx->yx', self._ex.astype(np.float64), f_mid)
                uy_s  = inv_r * np.einsum('i,iyx->yx', self._ey.astype(np.float64), f_mid)
                check_stability(f_mid, rho_s, ux_s, uy_s, step)

                elapsed       = time.perf_counter() - t_start
                sps           = step / elapsed
                w             = min(check_every, len(self.Cd_history))
                Cd_avg        = float(np.mean(self.Cd_history[-w:]))
                Cly_avg       = float(np.mean(self.Cly_history[-w:]))

                if verbose:
                    print(
                        f"  step {step:6d}/{steps}  "
                        f"Cd={Cd_avg:+.4f}  Cl_y={Cly_avg:+.4f}  "
                        f"[{sps:.0f} steps/s]",
                        flush=True,
                    )

                if callback is not None:
                    callback(step, Cd, Cly, Clz)

                if auto_stop:
                    lift_history = self.Cly_history
                    if np.std(self.Clz_history[-min(len(self.Clz_history), strouhal_window):]) > np.std(
                        self.Cly_history[-min(len(self.Cly_history), strouhal_window):]
                    ):
                        lift_history = self.Clz_history
                    last_convergence, last_strouhal, should_stop = detect_statistical_stationarity(
                        self.Cd_history,
                        lift_history,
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

        rho, ux, uy, uz = self.macroscopic()

        Cd_arr  = np.array(self.Cd_history[-avg_window:])
        Cly_arr = np.array(self.Cly_history[-avg_window:])
        Clz_arr = np.array(self.Clz_history[-avg_window:])
        Cmx_arr = np.array(self.Cmx_history[-avg_window:]) if self.Cmx_history else np.zeros(1)
        Cmy_arr = np.array(self.Cmy_history[-avg_window:]) if self.Cmy_history else np.zeros(1)
        Cmz_arr = np.array(self.Cmz_history[-avg_window:]) if self.Cmz_history else np.zeros(1)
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
            "Cly_mean":   float(np.mean(Cly_arr)),
            "Clz_mean":   float(np.mean(Clz_arr)),
            "Cd_std":     float(np.std(Cd_arr)),
            "Cly_std":    float(np.std(Cly_arr)),
            "Clz_std":    float(np.std(Clz_arr)),
            "Cmx_mean":   float(np.mean(Cmx_arr)),
            "Cmy_mean":   float(np.mean(Cmy_arr)),
            "Cmz_mean":   float(np.mean(Cmz_arr)),
            "Cmx_std":    float(np.std(Cmx_arr)),
            "Cmy_std":    float(np.std(Cmy_arr)),
            "Cmz_std":    float(np.std(Cmz_arr)),
            "Cd_p_mean":  float(np.mean(Cdp_arr)),
            "Cd_v_mean":  float(np.mean(Cdv_arr)),
            "Cd_history":  self.Cd_history,
            "Cly_history": self.Cly_history,
            "Clz_history": self.Clz_history,
            "Cmx_history": self.Cmx_history,
            "Cmy_history": self.Cmy_history,
            "Cmz_history": self.Cmz_history,
            "Cd_p_history": self.Cd_p_history,
            "Cd_v_history": self.Cd_v_history,
            "observables": {
                "cd_spectrum": coefficient_spectrum(self.Cd_history),
                "cly_spectrum": coefficient_spectrum(self.Cly_history),
                "clz_spectrum": coefficient_spectrum(self.Clz_history),
                "cmz_spectrum": coefficient_spectrum(self.Cmz_history),
                "spanwise_force_profile_last": getattr(self, "_last_spanwise_profile", None),
            },
            "steps_completed": self.step_count,
            "stop_reason": stop_reason,
            "convergence_report": last_convergence,
            "strouhal_report": last_strouhal,
            "statistics": self.stats.summary() if self.stats is not None else None,
            "mean_fields": self.stats.fields() if self.stats is not None else None,
            "surface": self.surface_summary(_surface),
            "surface_fields": _surface,
            "rho": rho, "ux": ux, "uy": uy, "uz": uz,
            "scalar": scalar,
            "scalar_stats": scalar_stats,
        }

    # ------------------------------------------------------------------
    # Surface observables
    # ------------------------------------------------------------------

    def surface_fields(self) -> dict:
        """Per-link Cp, wall shear stress, friction velocity and y+."""
        f_cpu = self.f.get() if self._use_cupy else self.f
        links = self.surface_links.get() if self._use_cupy else self.surface_links
        solid = self.solid.get() if self._use_cupy else self.solid
        omega_field, varies = self._relaxation_field(self.f)
        if not varies:
            omega_field = None
        elif self._use_cupy and not isinstance(omega_field, np.ndarray):
            omega_field = omega_field.get()
        return surface_fields(
            f_cpu, links, e=self.lattice.E, w=self.lattice.W, omega=self.omega,
            rho_ref=self.rho0, u_ref=self.u0, omega_field=omega_field,
        )

    def surface_summary(self, fields: Optional[dict] = None) -> dict:
        """Scalar reduction of the surface observables, for results.json."""
        if fields is None:
            fields = self.surface_fields()
        summary = surface_summary(fields)
        if summary.get("links"):
            summary["cp_profile_z"] = surface_profile(
                fields, axis=0, length=self.Nz, quantity="cp"
            )
        return summary

    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str) -> None:
        """
        Save full solver state including all init parameters for stateless restart.

        Use `Solver3D.from_checkpoint(path)` to rebuild without any external
        geometry or parameter knowledge.
        """
        import json
        f_cpu  = self.f.get() if self._use_cupy else self.f
        fp_cpu = self._f_outlet_prev.get() if self._use_cupy else self._f_outlet_prev
        sl_cpu = self.surface_links.get() if self._use_cupy else self.surface_links
        qv_cpu = self.q_vals.get() if self._use_cupy else self.q_vals
        solid_cpu = self.solid.get() if self._use_cupy else self.solid
        params = dict(
            Nz=self.Nz, Ny=self.Ny, Nx=self.Nx, omega=self.omega, u0=self.u0, D=self.D,
            ref_area=self.ref_area,
            rho0=self.rho0, wall_bc=self.wall_bc, inlet_bc=self.inlet_bc,
            outlet_bc=self.outlet_bc, streamwise_bc=self.streamwise_bc,
            backend="numpy",  # always restart on CPU; user can switch after
            collision=self.collision, lattice=self.lattice.name,
            inlet_perturbation=self.inlet_perturbation,
            trt_lambda=self.trt_lambda, sponge_thickness=self.sponge_thickness,
            sponge_strength=self.sponge_strength, les=self.les, les_cs=self.les_cs,
            les_model=self.les_model,
            ibm_enabled=self.ibm_enabled, bouzidi=self.bouzidi,
            van_driest=self.van_driest, van_driest_A=self.van_driest_A,
            wall_model=self.wall_model, wall_model_distance=self.wall_model_distance,
            body_force_x=self.body_force_x, body_force_y=self.body_force_y,
            body_force_z=self.body_force_z,
            wall_velocity_top=self.wall_velocity_top,
            wall_velocity_bottom=self.wall_velocity_bottom,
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
        )
        kwargs: dict = dict(
            f=f_cpu, f_outlet_prev=fp_cpu,
            solid=solid_cpu, surface_links=sl_cpu, q_vals=qv_cpu,
            Cd_history=np.array(self.Cd_history,  dtype=np.float64),
            Cly_history=np.array(self.Cly_history, dtype=np.float64),
            Clz_history=np.array(self.Clz_history, dtype=np.float64),
            Cmx_history=np.array(self.Cmx_history, dtype=np.float64),
            Cmy_history=np.array(self.Cmy_history, dtype=np.float64),
            Cmz_history=np.array(self.Cmz_history, dtype=np.float64),
            step_count=np.array(self.step_count, dtype=np.int64),
            params_json=np.array(json.dumps(params)),
        )
        if self.phi is not None:
            phi_cpu = self.phi.get() if self._use_cupy else self.phi
            kwargs["phi"] = phi_cpu
        if self.g is not None:
            kwargs["g"] = self.g
        # q is the wall's fraction along the link (link_fractions_3d); older
        # files hold the normal distance at the fluid node instead
        kwargs["q_format"] = np.array("link_fraction")
        if self._link_u_wall is not None:
            kwargs["link_u_wall"] = self._link_u_wall
        if self._link_labels is not None:
            kwargs["link_labels"] = self._link_labels
            kwargs["part_names"] = np.array(json.dumps(self._part_names))
            kwargs["part_force_history"] = np.array(self.part_force_history, dtype=np.float64).reshape(
                len(self.part_force_history), len(self._part_names), 3)
        np.savez_compressed(path, **kwargs)

    def load_checkpoint(self, path: str) -> None:
        """
        Restore dynamic state (f, histories, step, link tables) from a checkpoint.

        Restores pre-computed surface links and q_vals so geometry doesn't need
        rebuilding.  For stateless restart use `from_checkpoint` instead.
        """
        import json
        data = np.load(path, allow_pickle=False)
        f_np  = data["f"]
        fp_np = data["f_outlet_prev"]
        self.f              = self._xp.asarray(f_np)  if self._use_cupy else f_np
        self._f_outlet_prev = self._xp.asarray(fp_np) if self._use_cupy else fp_np
        self.Cd_history  = list(data["Cd_history"])
        self.Cly_history = list(data["Cly_history"])
        self.Clz_history = list(data["Clz_history"])
        if "Cmx_history" in data:
            self.Cmx_history = list(data["Cmx_history"])
        if "Cmy_history" in data:
            self.Cmy_history = list(data["Cmy_history"])
        if "Cmz_history" in data:
            self.Cmz_history = list(data["Cmz_history"])
        self.step_count  = int(data["step_count"])
        if "g" in data:
            self.g = data["g"]
        if "surface_links" in data:
            sl = data["surface_links"]
            self.surface_links = self._xp.asarray(sl) if self._use_cupy else sl
        if "q_vals" in data:
            qv = data["q_vals"]
            if self.bouzidi and self.phi is not None:
                # recompute from phi rather than trust a stored q, which before
                # the "link_fraction" format was the normal distance, not q
                phi_cpu = self.phi.get() if self._use_cupy else self.phi
                if "q_format" not in data:
                    import warnings
                    warnings.warn(
                        "checkpoint predates the Bouzidi wall-fraction fix: q is "
                        "recomputed from its phi, which for the analytic shapes was "
                        "sampled half a cell off the mask", RuntimeWarning, stacklevel=2)
                qv = link_fractions_3d(np.asarray(sl if "surface_links" in data else self.surface_links),
                                       np.asarray(phi_cpu), lattice=self.lattice)
            self.q_vals = self._xp.asarray(qv) if self._use_cupy else qv
        if "link_u_wall" in data:
            self.set_wall_velocity(data["link_u_wall"])
        else:
            self.set_wall_velocity(None)
        if "link_labels" in data:
            self.set_link_labels(data["link_labels"], json.loads(str(data["part_names"])))
            self.part_force_history = list(data["part_force_history"])

    @classmethod
    def from_checkpoint(cls, path: str, backend: Optional[str] = None) -> "Solver3D":
        """
        Reconstruct a Solver3D entirely from a checkpoint file.

        No geometry objects or parameter knowledge needed.  The checkpoint must
        have been written by the current `save_checkpoint` (embeds params as JSON).

        Parameters
        ----------
        path    : path to the .npz checkpoint
        backend : override the saved backend (e.g. "cupy" to restart on GPU)
        """
        import json
        data = np.load(path, allow_pickle=False)
        params = json.loads(str(data["params_json"]))
        if backend is not None:
            params["backend"] = backend
        solid = data["solid"]
        phi   = data["phi"] if "phi" in data else None
        solver = cls(solid=solid, phi=phi, **params)
        solver.load_checkpoint(path)
        return solver
