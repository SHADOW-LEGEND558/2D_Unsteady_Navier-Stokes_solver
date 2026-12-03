from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, Type
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

@dataclass
class SimConfig:
    #Container for all non-dimensional grid and physical parameters.
    L: float = 5.0
    H: float = 1.0
    nx: int = 150
    ny: int = 40
    Re: float = 30.0
    tau: float = 0.4
    dt: float = 1e-3
    t_final: float = 15.0
    tol: float = 1e-6
    save_stride: int = 25

    # Derived grid attributes
    dx: float = field(init=False)
    dy: float = field(init=False)
    dV: float = field(init=False)
    x: np.ndarray = field(init=False)
    y: np.ndarray = field(init=False)
    X: np.ndarray = field(init=False)
    Y: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.L <= 0.0 or self.H <= 0.0:
            raise ValueError("Channel dimensions L and H must be strictly positive.")
        if self.nx <= 1 or self.ny <= 1:
            raise ValueError("Grid dimensions nx and ny must be integers > 1.")
        if self.Re <= 0.0 or self.tau <= 0.0 or self.dt <= 0.0 or self.t_final <= 0.0:
            raise ValueError("Re, tau, dt, and t_final must be strictly positive.")

        self.dx = self.L / self.nx
        self.dy = self.H / self.ny
        self.dV = self.dx * self.dy

        # Cell-center coordinates
        self.x = np.linspace(0.5 * self.dx, self.L - 0.5 * self.dx, self.nx)
        self.y = np.linspace(0.5 * self.dy, self.H - 0.5 * self.dy, self.ny)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")

    def u_inlet(self, t: float) -> float:
        return float(1.0 - np.exp(-t / self.tau))

@dataclass
class FlowField:
    #Container containing flow variables.
    U: np.ndarray
    V: np.ndarray
    P: np.ndarray
    U_star: np.ndarray
    V_star: np.ndarray
    P_prime: np.ndarray
    u_face: np.ndarray       # Shape: (nx + 1, ny) -> vertical faces (West to East)
    v_face: np.ndarray       # Shape: (nx, ny + 1) -> horizontal faces (South to North)
    u_face_star: np.ndarray  # Shape: (nx + 1, ny)
    v_face_star: np.ndarray  # Shape: (nx, ny + 1)

    @classmethod
    def zeros(cls, grid: SimConfig) -> FlowField:
        #Initializes flow field
        nx, ny = grid.nx, grid.ny
        return cls(
            U=np.zeros((nx, ny), dtype=float),
            V=np.zeros((nx, ny), dtype=float),
            P=np.zeros((nx, ny), dtype=float),
            U_star=np.zeros((nx, ny), dtype=float),
            V_star=np.zeros((nx, ny), dtype=float),
            P_prime=np.zeros((nx, ny), dtype=float),
            u_face=np.zeros((nx + 1, ny), dtype=float),
            v_face=np.zeros((nx, ny + 1), dtype=float),
            u_face_star=np.zeros((nx + 1, ny), dtype=float),
            v_face_star=np.zeros((nx, ny + 1), dtype=float),)

class AdvectionScheme(ABC):

    @property
    @abstractmethod
    def name(self) -> str:
        """identifier of the advection scheme."""

    @abstractmethod
    def east_weights(self, u_int: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (F_P_e, F_E_e) for interior East faces so that
        phi_e = F_P_e * phi_P + F_E_e * phi_E, with F_P_e + F_E_e == 1.
        """

    @abstractmethod
    def north_weights(self, v_int: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (F_P_n, F_N_n) for interior North faces so that
        phi_n = F_P_n * phi_P + F_N_n * phi_N, with F_P_n + F_N_n == 1.
        """


class UpwindScheme(AdvectionScheme):

    @property
    def name(self) -> str:
        return "UDS"

    def east_weights(self, u_int: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        F_P_e = np.where(u_int >= 0.0, 1.0, 0.0)
        F_E_e = 1.0 - F_P_e
        return F_P_e, F_E_e

    def north_weights(self, v_int: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        F_P_n = np.where(v_int >= 0.0, 1.0, 0.0)
        F_N_n = 1.0 - F_P_n
        return F_P_n, F_N_n


class CDSScheme(AdvectionScheme):

    @property
    def name(self) -> str:
        return "CDS"

    def east_weights(self, u_int: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        half = np.full_like(u_int, 0.5, dtype=float)
        return half, half

    def north_weights(self, v_int: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        half = np.full_like(v_int, 0.5, dtype=float)
        return half, half

class ComputationalCellAssemble:
#Assembles finite-volume convective, diffusive, source, and pressure-gradient
#operators

    def __init__(self, grid: SimConfig, scheme: AdvectionScheme) -> None:
        self.grid = grid
        self._scheme = scheme
        self._idx = np.arange(grid.nx * grid.ny).reshape((grid.nx, grid.ny))
        self.A_d: sp.csr_matrix = self.build_diff()
        self._P_pad_x = np.empty((grid.nx + 2, grid.ny), dtype=float)
        self._P_pad_y = np.empty((grid.nx, grid.ny + 2), dtype=float)

    @property
    def scheme(self) -> AdvectionScheme:
        return self._scheme

    def eval_conv(
        self,
        U: np.ndarray,
        V: np.ndarray,
        u_face: np.ndarray,
        v_face: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        dx, dy = self.grid.dx, self.grid.dy
        conv_U = np.zeros_like(U)
        conv_V = np.zeros_like(V)

        u_int = u_face[1:-1, :]
        F_P_e, F_E_e = self._scheme.east_weights(u_int)
        flux_x_U = u_int * (F_P_e * U[:-1, :] + F_E_e * U[1:, :]) * dy
        flux_x_V = u_int * (F_P_e * V[:-1, :] + F_E_e * V[1:, :]) * dy
        conv_U[:-1, :] += flux_x_U
        conv_U[1:, :] -= flux_x_U
        conv_U[-1, :] += u_face[-1, :] * U[-1, :] * dy
        conv_V[:-1, :] += flux_x_V
        conv_V[1:, :] -= flux_x_V
        conv_V[-1, :] += u_face[-1, :] * V[-1, :] * dy

        v_int = v_face[:, 1:-1]
        F_P_n, F_N_n = self._scheme.north_weights(v_int)
        flux_y_U = v_int * (F_P_n * U[:, :-1] + F_N_n * U[:, 1:]) * dx
        flux_y_V = v_int * (F_P_n * V[:, :-1] + F_N_n * V[:, 1:]) * dx
        conv_U[:, :-1] += flux_y_U
        conv_U[:, 1:] -= flux_y_U
        conv_V[:, :-1] += flux_y_V
        conv_V[:, 1:] -= flux_y_V

        return conv_U.ravel(), conv_V.ravel()

    def build_diff(self) -> sp.csr_matrix:
        nx, ny = self.grid.nx, self.grid.ny
        dx, dy, Re = self.grid.dx, self.grid.dy, self.grid.Re
        N = nx * ny
        idx = self._idx

        alpha_x = dy / (Re * dx)
        alpha_y = dx / (Re * dy)

        rows: List[np.ndarray] = []
        cols: List[np.ndarray] = []
        vals: List[np.ndarray] = []

        # East interior faces
        k = idx[:-1, :].ravel()
        k_E = idx[1:, :].ravel()
        rows.extend([k, k])
        cols.extend([k_E, k])
        vals.extend([np.full_like(k, alpha_x, dtype=float), np.full_like(k, -alpha_x, dtype=float)])

        # West interior faces
        k = idx[1:, :].ravel()
        k_W = idx[:-1, :].ravel()
        rows.extend([k, k])
        cols.extend([k_W, k])
        vals.extend([np.full_like(k, alpha_x, dtype=float), np.full_like(k, -alpha_x, dtype=float)])

        # West Dirichlet inlet (i = 0): ghost phi_W = 2*phi_in - phi_P -> -2*alpha_x on diag
        k_in = idx[0, :].ravel()
        rows.append(k_in)
        cols.append(k_in)
        vals.append(np.full_like(k_in, -2.0 * alpha_x, dtype=float))

        # North interior faces
        k = idx[:, :-1].ravel()
        k_N = idx[:, 1:].ravel()
        rows.extend([k, k])
        cols.extend([k_N, k])
        vals.extend([np.full_like(k, alpha_y, dtype=float), np.full_like(k, -alpha_y, dtype=float)])

        # North no-slip wall
        k_north = idx[:, -1].ravel()
        rows.append(k_north)
        cols.append(k_north)
        vals.append(np.full_like(k_north, -2.0 * alpha_y, dtype=float))

        # South interior faces
        k = idx[:, 1:].ravel()
        k_S = idx[:, :-1].ravel()
        rows.extend([k, k])
        cols.extend([k_S, k])
        vals.extend([np.full_like(k, alpha_y, dtype=float), np.full_like(k, -alpha_y, dtype=float)])

        # South no-slip wall 
        k_south = idx[:, 0].ravel()
        rows.append(k_south)
        cols.append(k_south)
        vals.append(np.full_like(k_south, -2.0 * alpha_y, dtype=float))

        return sp.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(N, N),
        ).tocsr()

    def build_source(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        #Q terms
        nx, ny = self.grid.nx, self.grid.ny
        dx, dy, Re = self.grid.dx, self.grid.dy, self.grid.Re
        N = nx * ny
        k_in = self._idx[0, :].ravel()
        u_in = self.grid.u_inlet(t)
        alpha_x = dy / (Re * dx)

        Q_c_U = np.zeros(N, dtype=float)
        Q_c_V = np.zeros(N, dtype=float)
        Q_d_U = np.zeros(N, dtype=float)
        Q_d_V = np.zeros(N, dtype=float)

        Q_c_U[k_in] = -(u_in ** 2) * dy
        Q_d_U[k_in] = 2.0 * alpha_x * u_in
        return Q_c_U, Q_c_V, Q_d_U, Q_d_V

    def build_grad_p(self, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dx, dy = self.grid.dx, self.grid.dy

        P_pad_x = self._P_pad_x
        P_pad_x[1:-1, :] = P
        P_pad_x[0, :] = P[0, :]       # West: P_W = P_P
        P_pad_x[-1, :] = -P[-1, :]    # East: P_E = -P_P

        P_pad_y = self._P_pad_y
        P_pad_y[:, 1:-1] = P
        P_pad_y[:, 0] = P[:, 0]       # South: P_S = P_P
        P_pad_y[:, -1] = P[:, -1]     # North: P_N = P_P

        Gx = -0.5 * (P_pad_x[2:, :] - P_pad_x[:-2, :]) * dy
        Gy = -0.5 * (P_pad_y[:, 2:] - P_pad_y[:, :-2]) * dx

        return Gx.ravel(), Gy.ravel()

class MomentumSolver:
    
    def __init__(self, grid: SimConfig, A_d: sp.csr_matrix) -> None:
        self.grid = grid
        N = grid.nx * grid.ny
        I_sp = sp.eye(N, format="csr")
        half_dt_dV = 0.5 * grid.dt / grid.dV

        # Constant LHS matrix [A] = [I] - (dt / 2dV) * [A^d]
        self.A: sp.csr_matrix = (I_sp - half_dt_dV * A_d).tocsr()
        self._lu_A = spla.splu(self.A.tocsc())

        # Rolling history of convective fluxes C^n = [A^c]^n [phi]^n + [Q^c]^n
        self._hist_C_U: List[np.ndarray] = []
        self._hist_C_V: List[np.ndarray] = []

    def build_momentum(
        self,
        field: FlowField,
        assembler: ComputationalCellAssemble,
        n: int,
        t: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        dt = self.grid.dt
        dV = self.grid.dV
        dt_dV = dt / dV

        Q_c_U_n, Q_c_V_n, Q_d_U_n, Q_d_V_n = assembler.build_source(t)
        _, _, Q_d_U_np1, Q_d_V_np1 = assembler.build_source(t + dt)
        Gx, Gy = assembler.build_grad_p(field.P)

        U_flat = field.U.ravel()
        V_flat = field.V.ravel()

        conv_U_n, conv_V_n = assembler.eval_conv(field.U, field.V, field.u_face, field.v_face)
        C_U_n = conv_U_n + Q_c_U_n
        C_V_n = conv_V_n + Q_c_V_n

        self._hist_C_U.append(C_U_n)
        self._hist_C_V.append(C_V_n)

        if n == 0:
            conv_U = self._eval_euler_step(self._hist_C_U)
            conv_V = self._eval_euler_step(self._hist_C_V)
        elif n == 1:
            conv_U = self._eval_ab2_step(self._hist_C_U)
            conv_V = self._eval_ab2_step(self._hist_C_V)
        else:
            conv_U = self._eval_ab3_step(self._hist_C_U)
            conv_V = self._eval_ab3_step(self._hist_C_V)
            self._hist_C_U = self._hist_C_U[-3:]
            self._hist_C_V = self._hist_C_V[-3:]

        diff_U = self._eval_crank_nicolson(U_flat, assembler.A_d, Q_d_U_n, Q_d_U_np1)
        diff_V = self._eval_crank_nicolson(V_flat, assembler.A_d, Q_d_V_n, Q_d_V_np1)

        rhs_U = U_flat - dt_dV * conv_U + dt_dV * Gx + 0.5 * dt_dV * diff_U
        rhs_V = V_flat - dt_dV * conv_V + dt_dV * Gy + 0.5 * dt_dV * diff_V

        U_star_flat = self._lu_A.solve(rhs_U)
        V_star_flat = self._lu_A.solve(rhs_V)

        field.U_star = U_star_flat.reshape((self.grid.nx, self.grid.ny))
        field.V_star = V_star_flat.reshape((self.grid.nx, self.grid.ny))
        return field.U_star, field.V_star

    @staticmethod
    def _eval_euler_step(hist: List[np.ndarray]) -> np.ndarray:
        return hist[-1]

    @staticmethod
    def _eval_ab2_step(hist: List[np.ndarray]) -> np.ndarray:
        return 1.5 * hist[-1] - 0.5 * hist[-2]

    @staticmethod
    def _eval_ab3_step(hist: List[np.ndarray]) -> np.ndarray:
        return (23.0 * hist[-1] - 16.0 * hist[-2] + 5.0 * hist[-3]) / 12.0

    @staticmethod
    def _eval_crank_nicolson(
        phi_flat: np.ndarray,
        A_d: sp.csr_matrix,
        Q_d_n: np.ndarray,
        Q_d_np1: np.ndarray,
    ) -> np.ndarray:
        return (A_d @ phi_flat) + Q_d_n + Q_d_np1

class RhieChowInterpolator:
    
    def __init__(self, grid: SimConfig, A_diag: np.ndarray) -> None:
        self.grid = grid
        A_P = A_diag.reshape((grid.nx, grid.ny))

        self._d_tilde_x = grid.dt / (grid.dx * A_P)
        self._d_tilde_y = grid.dt / (grid.dy * A_P)
        self._gamma_tilde_x = 1.0 / A_P
        self._gamma_tilde_y = 1.0 / A_P

        # Face-averaged coefficients at interior faces
        self._d_bar_e = 0.5 * (self._d_tilde_x[:-1, :] + self._d_tilde_x[1:, :])
        self._gamma_bar_e = 0.5 * (self._gamma_tilde_x[:-1, :] + self._gamma_tilde_x[1:, :])

        self._d_bar_n = 0.5 * (self._d_tilde_y[:, :-1] + self._d_tilde_y[:, 1:])
        self._gamma_bar_n = 0.5 * (self._gamma_tilde_y[:, :-1] + self._gamma_tilde_y[:, 1:])

        self._P_pad_x = np.empty((grid.nx + 2, grid.ny), dtype=float)
        self._P_pad_y = np.empty((grid.nx, grid.ny + 2), dtype=float)

    def compute_face_vel(self, field: FlowField, t_next: float) -> Tuple[np.ndarray, np.ndarray]:
        nx, ny = self.grid.nx, self.grid.ny
        P = field.P
        U, V = field.U, field.V
        U_star, V_star = field.U_star, field.V_star

        # Ghost-node pressure arrays for consistent near-boundary stencils
        P_pad_x = self._P_pad_x
        P_pad_x[1:-1, :] = P
        P_pad_x[0, :] = P[0, :]       # West: P_W = P_P
        P_pad_x[-1, :] = -P[-1, :]    # East: P_EE = -P_E

        P_pad_y = self._P_pad_y
        P_pad_y[:, 1:-1] = P
        P_pad_y[:, 0] = P[:, 0]       # South: P_S = P_P
        P_pad_y[:, -1] = P[:, -1]     # North: P_NN = P_N

        # Interior East faces (1 <= i <= nx - 1)
        dP_x_face = P[1:, :] - P[:-1, :]
        dP_x_bar = 0.25 * (
            P_pad_x[3 : nx + 2, :] + P_pad_x[2 : nx + 1, :]
            - P_pad_x[1:nx, :] - P_pad_x[0 : nx - 1, :])
        field.u_face_star[1:-1, :] = (
            0.5 * (U_star[1:, :] + U_star[:-1, :])
            - self._d_bar_e * (dP_x_face - dP_x_bar)
            + self._gamma_bar_e * (field.u_face[1:-1, :] - 0.5 * (U[1:, :] + U[:-1, :])))

        # West inlet face (i = 0)
        field.u_face_star[0, :] = self.grid.u_inlet(t_next)

        # East outlet face (i = nx)
        P_P_out = P[-1, :]
        P_W_out = P[-2, :]
        field.u_face_star[-1, :] = (
            U_star[-1, :]
            - self._d_tilde_x[-1, :] * (-1.5 * P_P_out + 0.5 * P_W_out)
            + self._gamma_tilde_x[-1, :] * (field.u_face[-1, :] - U[-1, :]))

        # Interior North faces (1 <= j <= ny - 1)
        dP_y_face = P[:, 1:] - P[:, :-1]
        dP_y_bar = 0.25 * (
            P_pad_y[:, 3 : ny + 2] + P_pad_y[:, 2 : ny + 1]
            - P_pad_y[:, 1:ny] - P_pad_y[:, 0 : ny - 1])
        field.v_face_star[:, 1:-1] = (
            0.5 * (V_star[:, 1:] + V_star[:, :-1])
            - self._d_bar_n * (dP_y_face - dP_y_bar)
            + self._gamma_bar_n * (field.v_face[:, 1:-1] - 0.5 * (V[:, 1:] + V[:, :-1])))

        # South and North no-slip walls
        field.v_face_star[:, 0] = 0.0
        field.v_face_star[:, -1] = 0.0

        return field.u_face_star, field.v_face_star

class TermCorrection:
    
    def __init__(self, grid: SimConfig) -> None:
        self.grid = grid
        self.M: sp.csr_matrix = self._build_poisson_matrix()
        self._lu_M = spla.splu(self.M.tocsc())
        self._Pp_pad_x = np.empty((grid.nx + 2, grid.ny), dtype=float)
        self._Pp_pad_y = np.empty((grid.nx, grid.ny + 2), dtype=float)

    def _build_poisson_matrix(self) -> sp.csr_matrix:
        """Assembles constant discrete Laplacian [M] across all 9 cell regions."""
        nx, ny = self.grid.nx, self.grid.ny
        dx, dy = self.grid.dx, self.grid.dy
        N = nx * ny
        idx = np.arange(N).reshape((nx, ny))

        beta_x = dy / dx
        beta_y = dx / dy

        rows: List[np.ndarray] = []
        cols: List[np.ndarray] = []
        vals: List[np.ndarray] = []

        # East interior faces
        k = idx[:-1, :].ravel()
        k_E = idx[1:, :].ravel()
        rows.extend([k, k])
        cols.extend([k_E, k])
        vals.extend([np.full_like(k, beta_x, dtype=float), np.full_like(k, -beta_x, dtype=float)])

        # East outlet boundary (P'_E = -P'_P -> -2 * beta_x on diagonal)
        k_out = idx[-1, :].ravel()
        rows.append(k_out)
        cols.append(k_out)
        vals.append(np.full_like(k_out, -2.0 * beta_x, dtype=float))

        # West interior faces (West inlet has P'_W = P'_P -> zero flux)
        k = idx[1:, :].ravel()
        k_W = idx[:-1, :].ravel()
        rows.extend([k, k])
        cols.extend([k_W, k])
        vals.extend([np.full_like(k, beta_x, dtype=float), np.full_like(k, -beta_x, dtype=float)])

        # North interior faces (North wall has P'_N = P'_P -> zero flux)
        k = idx[:, :-1].ravel()
        k_N = idx[:, 1:].ravel()
        rows.extend([k, k])
        cols.extend([k_N, k])
        vals.extend([np.full_like(k, beta_y, dtype=float), np.full_like(k, -beta_y, dtype=float)])

        # South interior faces (South wall has P'_S = P'_P -> zero flux)
        k = idx[:, 1:].ravel()
        k_S = idx[:, :-1].ravel()
        rows.extend([k, k])
        cols.extend([k_S, k])
        vals.extend([np.full_like(k, beta_y, dtype=float), np.full_like(k, -beta_y, dtype=float)])

        return sp.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(N, N),
        ).tocsr()

    def _compute_pressure_poisson(self, field: FlowField) -> np.ndarray:
        dx, dy, dt = self.grid.dx, self.grid.dy, self.grid.dt
        div_v_star = (
            (field.u_face_star[1:, :] - field.u_face_star[:-1, :]) * dy
            + (field.v_face_star[:, 1:] - field.v_face_star[:, :-1]) * dx
        )
        Q_P = (div_v_star / dt).ravel()
        P_prime = self._lu_M.solve(Q_P).reshape((self.grid.nx, self.grid.ny))
        field.P_prime = P_prime
        return P_prime

    def correct(self, field: FlowField, t_next: float) -> None:

        dx, dy, dt = self.grid.dx, self.grid.dy, self.grid.dt

        P_prime = self._compute_pressure_poisson(field)

        # 1. Pressure update
        field.P = field.P + P_prime

        # 2. Cell-centered velocity update using ghost-padded P'
        Pp_pad_x = self._Pp_pad_x
        Pp_pad_x[1:-1, :] = P_prime
        Pp_pad_x[0, :] = P_prime[0, :]       # West: P'_W = P'_P
        Pp_pad_x[-1, :] = -P_prime[-1, :]    # East: P'_E = -P'_P

        Pp_pad_y = self._Pp_pad_y
        Pp_pad_y[:, 1:-1] = P_prime
        Pp_pad_y[:, 0] = P_prime[:, 0]       # South: P'_S = P'_P
        Pp_pad_y[:, -1] = P_prime[:, -1]     # North: P'_N = P'_P

        dPp_dx = 0.5 * (Pp_pad_x[2:, :] - Pp_pad_x[:-2, :])
        dPp_dy = 0.5 * (Pp_pad_y[:, 2:] - Pp_pad_y[:, :-2])

        field.U = field.U_star - (dt / dx) * dPp_dx
        field.V = field.V_star - (dt / dy) * dPp_dy

        # 3. Mass-conserving face-centered velocity update
        field.u_face[0, :] = self.grid.u_inlet(t_next)
        field.u_face[1:-1, :] = field.u_face_star[1:-1, :] - (dt / dx) * (P_prime[1:, :] - P_prime[:-1, :])
        field.u_face[-1, :] = field.u_face_star[-1, :] + (2.0 * dt / dx) * P_prime[-1, :]

        field.v_face[:, 0] = 0.0
        field.v_face[:, 1:-1] = field.v_face_star[:, 1:-1] - (dt / dy) * (P_prime[:, 1:] - P_prime[:, :-1])
        field.v_face[:, -1] = 0.0

class FractionalStepSolver:

    def __init__(
        self,
        grid: SimConfig,
        scheme: AdvectionScheme,
        assembler_cls: Type[ComputationalCellAssemble] = ComputationalCellAssemble,
    ) -> None:
        self._grid = grid
        self._scheme = scheme
        self._field = FlowField.zeros(grid)

        self._assembler = assembler_cls(grid, scheme)
        self._momentum_solver = MomentumSolver(grid, self._assembler.A_d)
        self._rhie_chow = RhieChowInterpolator(grid, self._momentum_solver.A.diagonal())
        self._corrector = TermCorrection(grid)
        self._history: Dict[str, Any] = {}
        self._U_old = np.empty((grid.nx, grid.ny), dtype=float)
        self._V_old = np.empty((grid.nx, grid.ny), dtype=float)

    @property
    def field(self) -> FlowField:
        return self._field

    @property
    def history(self) -> Dict[str, Any]:
        return self._history

    def _step(self, n: int, t: float) -> None:
        t_next = t + self._grid.dt
        self._momentum_solver.build_momentum(self._field, self._assembler, n, t)
        self._rhie_chow.compute_face_vel(self._field, t_next)
        self._corrector.correct(self._field, t_next)

    def _compute_steady_residual(self, U_old: np.ndarray, V_old: np.ndarray) -> float:
        dt = self._grid.dt
        res_u = float(np.max(np.abs(self._field.U - U_old))) / dt
        res_v = float(np.max(np.abs(self._field.V - V_old))) / dt
        return max(res_u, res_v)

    def run(self, store_history: bool = True) -> FlowField:
        
        n_steps = int(np.ceil(self._grid.t_final / self._grid.dt))
        stride = max(1, self._grid.save_stride)

        times = [0.0]
        hist_U = [self._field.U.copy()]
        hist_V = [self._field.V.copy()]
        hist_P = [self._field.P.copy()]
        res_times: List[float] = []
        residuals: List[float] = []

        converged = False
        final_step = n_steps

        for n in range(n_steps):
            t = n * self._grid.dt
            np.copyto(self._U_old, self._field.U)
            np.copyto(self._V_old, self._field.V)

            self._step(n, t)
            t_next = (n + 1) * self._grid.dt

            if not (
                np.all(np.isfinite(self._field.U))
                and np.all(np.isfinite(self._field.V))
                and np.all(np.isfinite(self._field.P))):
                raise RuntimeError(
                    f"Solver diverged to non-finite values at step {n + 1} (t = {t_next:.4f}).")

            res = self._compute_steady_residual(self._U_old, self._V_old)
            res_times.append(t_next)
            residuals.append(res)

            if store_history and ((n + 1) % stride == 0 or (n + 1) == n_steps or res < self._grid.tol):
                times.append(t_next)
                hist_U.append(self._field.U.copy())
                hist_V.append(self._field.V.copy())
                hist_P.append(self._field.P.copy())

            if n > 10 and res < self._grid.tol:
                converged = True
                final_step = n + 1
                break

        self._history = {
            "time": np.array(times),
            "U": np.array(hist_U),
            "V": np.array(hist_V),
            "P": np.array(hist_P),
            "res_time": np.array(res_times),
            "residual": np.array(residuals),
            "x": self._grid.x,
            "y": self._grid.y,
            "Re": self._grid.Re,
            "scheme": self._scheme.name,
            "converged": converged,
            "steps": final_step,
        }
        return self._field