import os
import time
import argparse
from typing import Dict, Sequence, Tuple
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

from Solver import (
    SimConfig,
    FlowField,
    AdvectionScheme,
    UpwindScheme,
    CDSScheme,
    ComputationalCellAssemble,
    FractionalStepSolver,)

if "__file__" in globals():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    BASE_DIR = os.path.abspath(os.getcwd())

RESULTS_DIR = os.path.join(BASE_DIR, "Results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "Plots")
VIDEO_DIR = os.path.join(RESULTS_DIR, "Video")


class ChannelCellAssemble(ComputationalCellAssemble):

    def build_source(self, t: float):
        return super().build_source(t)


def get_scheme(scheme_name: str) -> AdvectionScheme:

    key = scheme_name.lower().strip()
    if key in ("uds", "upwind"):
        return UpwindScheme()
    if key in ("cds", "central"):
        return CDSScheme()
    raise ValueError(f"Unknown scheme '{scheme_name}'. Choose 'uds' or 'cds'.")


def recommended_grid_and_dt(Re: float) -> Tuple[int, int, float, float]:
    #Based on mesh independence values runs i did
    if Re <= 1.0:
        return 100, 25, 2e-3, 6.0
    if Re <= 10.0:
        return 125, 31, 2e-3, 10.0
    if Re <= 30.0:
        return 150, 41, 1e-3, 15.0
    return 200, 51, 1e-3, 22.0


def compute_entry_length(grid: SimConfig, field: FlowField, threshold: float = 0.99) -> float:

    j_mid = grid.ny // 2
    target_u = threshold * 1.5

    x_ext = np.concatenate(([0.0], grid.x))
    u_ext = np.concatenate(([1.0], field.U[:, j_mid]))

    above = np.where(u_ext >= target_u)[0]
    if len(above) == 0:
        return float("nan")

    idx = int(above[0])
    if idx == 0:
        return 0.0

    x0, x1 = x_ext[idx - 1], x_ext[idx]
    u0, u1 = u_ext[idx - 1], u_ext[idx]
    if abs(u1 - u0) < 1e-15:
        return float(x1)
    return float(x0 + (target_u - u0) / (u1 - u0) * (x1 - x0))


def plot_transient_contours(
    history: Dict,
    target_times: Sequence[float] = (0.15, 0.5, 1.5),
    plots_dir: str = PLOTS_DIR,) -> str:

    os.makedirs(plots_dir, exist_ok=True)
    save_path = os.path.join(
        plots_dir, f"contours_Re{int(history['Re'])}_{history['scheme']}.png")

    X, Y = np.meshgrid(history["x"], history["y"], indexing="ij")
    times = history["time"]

    t_indices = [int(np.argmin(np.abs(times - t))) for t in target_times]
    if t_indices[-1] != len(times) - 1:
        t_indices.append(len(times) - 1)
    t_indices = list(dict.fromkeys(t_indices))

    fig, axes = plt.subplots(len(t_indices), 3, figsize=(16, 2.7 * len(t_indices)), sharex=True, sharey=True)
    if len(t_indices) == 1:
        axes = axes[np.newaxis, :]

    u_max = max(1.55, float(np.max(history["U"])))
    v_abs = max(1e-3, float(np.max(np.abs(history["V"]))))
    v_deadzone = max(1e-4, 0.01 * v_abs)
    if v_abs <= v_deadzone:
        v_abs = 2.0 * v_deadzone
    levels_v = np.concatenate((
        np.linspace(-v_abs, -v_deadzone, 13),
        np.linspace(v_deadzone, v_abs, 13),
    ))
    V_plot = np.where(np.abs(history["V"]) < v_deadzone, 0.0, history["V"])
    p_min = float(np.min(history["P"]))
    p_max = max(1e-3, float(np.max(history["P"])))

    for row, idx in enumerate(t_indices):
        t_val = times[idx]
        state_tag = " (Steady)" if idx == len(times) - 1 else ""

        cf_u = axes[row, 0].contourf(X, Y, history["U"][idx], levels=np.linspace(0.0, u_max, 25), cmap="viridis")
        cf_v = axes[row, 1].contourf(X, Y, V_plot[idx], levels=levels_v, cmap="RdBu_r")
        cf_p = axes[row, 2].contourf(X, Y, history["P"][idx], levels=np.linspace(p_min, p_max, 25), cmap="plasma")

        for col, (cf, title) in enumerate(zip((cf_u, cf_v, cf_p), (r"$\bar{u}$", r"$\bar{v}$", r"$\bar{p}$"))):
            ax = axes[row, col]
            ax.set_aspect("equal")
            if row == 0:
                ax.set_title(f"{title} ($Re={history['Re']:g}$, {history['scheme']})", fontsize=11)
            if col == 0:
                ax.set_ylabel(rf"$\bar{{t}}={t_val:.2f}${state_tag}" + "\n" + r"$\bar{y}$")
            if row == len(t_indices) - 1:
                ax.set_xlabel(r"$\bar{x}$")
            cbar = fig.colorbar(cf, ax=ax, fraction=0.02, pad=0.02)
            cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


def plot_velocity_profiles(
    grid: SimConfig,
    field: FlowField,
    history: Dict,
    plots_dir: str = PLOTS_DIR,) -> str:

    os.makedirs(plots_dir, exist_ok=True)
    save_path = os.path.join(
        plots_dir, f"velocity_profiles_Re{int(grid.Re)}_{history['scheme']}.png"
    )

    x_stations = [0.2, 0.5, 1.0, 2.0, 4.0]
    y_stations = [0.10, 0.25, 0.50, 0.75, 0.90]
    y_styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))

    # (0, 0): u(x, y) vs y at different x-stations
    ax = axes[0, 0]
    for xs in x_stations:
        i_idx = int(np.argmin(np.abs(grid.x - xs)))
        ax.plot(field.U[i_idx, :], grid.y, lw=1.7, label=rf"$\bar{{x}} = {grid.x[i_idx]:.2f}$")
    ax.set_xlabel(r"$\bar{u}(\bar{x}, \bar{y})$")
    ax.set_ylabel(r"$\bar{y}$")
    ax.set_title(rf"Streamwise Velocity $\bar{{u}}$ vs $\bar{{y}}$ ($Re={grid.Re:g}$, {history['scheme']})")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8)

    # (0, 1): v(x, y) vs y at different x-stations
    ax = axes[0, 1]
    for xs in x_stations:
        i_idx = int(np.argmin(np.abs(grid.x - xs)))
        ax.plot(field.V[i_idx, :], grid.y, lw=1.7, label=rf"$\bar{{x}} = {grid.x[i_idx]:.2f}$")
    ax.set_xlabel(r"$\bar{v}(\bar{x}, \bar{y})$")
    ax.set_ylabel(r"$\bar{y}$")
    ax.set_title(rf"Transverse Velocity $\bar{{v}}$ vs $\bar{{y}}$ ($Re={grid.Re:g}$, {history['scheme']})")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8)

    # (1, 0): u(x, y) vs x at different y-stations
    ax = axes[1, 0]
    for ys, ls in zip(y_stations, y_styles):
        j_idx = int(np.argmin(np.abs(grid.y - ys)))
        y_actual = grid.y[j_idx]
        ax.plot(
            grid.x,
            field.U[:, j_idx],
            linestyle=ls,
            lw=1.8,
            label=rf"$\bar{{y}} = {y_actual:.2f}$",
        )
    ax.set_xlabel(r"$\bar{x}$")
    ax.set_ylabel(r"$\bar{u}(\bar{x}, \bar{y})$")
    ax.set_title(rf"Streamwise Velocity $\bar{{u}}$ vs $\bar{{x}}$ ($Re={grid.Re:g}$, {history['scheme']})")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, loc="lower right")

    # (1, 1): v(x, y) vs x at different y-stations
    ax = axes[1, 1]
    for ys, ls in zip(y_stations, y_styles):
        j_idx = int(np.argmin(np.abs(grid.y - ys)))
        ax.plot(
            grid.x,
            field.V[:, j_idx],
            linestyle=ls,
            lw=1.8,
            label=rf"$\bar{{y}} = {grid.y[j_idx]:.2f}$",
        )
    ax.set_xlabel(r"$\bar{x}$")
    ax.set_ylabel(r"$\bar{v}(\bar{x}, \bar{y})$")
    ax.set_title(rf"Transverse Velocity $\bar{{v}}$ vs $\bar{{x}}$ ($Re={grid.Re:g}$, {history['scheme']})")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


def plot_centerline(
    grid: SimConfig,
    field: FlowField,
    history: Dict,
    plots_dir: str = PLOTS_DIR,) -> str:

    os.makedirs(plots_dir, exist_ok=True)
    save_path = os.path.join(
        plots_dir, f"centerline_Re{int(grid.Re)}_{history['scheme']}.png")

    j_mid = grid.ny // 2
    x_entry = compute_entry_length(grid, field, threshold=0.99)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: Centerline u(x, y=0.5) vs x
    ax = axes[0]
    ax.plot(grid.x, field.U[:, j_mid], "b-", lw=2.0, label=r"Numerical $\bar{u}(\bar{x}, 0.5)$")
    if np.isfinite(x_entry):
        ax.axvline(x_entry, color="g", linestyle=":", lw=1.7, label=rf"Entry Length $\bar{{x}}_e = {x_entry:.2f}$ (99%)")
    ax.set_xlabel(r"$\bar{x}$")
    ax.set_ylabel(r"$\bar{u}(\bar{x}, 0.5)$")
    ax.set_title(rf"Centerline Velocity Development Along Channel ($Re={grid.Re:g}$, {history['scheme']})")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5)

    # Right: Centerline pressure P(x, y=0.5)
    ax = axes[1]
    ax.plot(grid.x, field.P[:, j_mid], "r-", lw=2.0, label=r"Numerical $\bar{p}(\bar{x}, 0.5)$")
    ax.set_xlabel(r"$\bar{x}$")
    ax.set_ylabel(r"$\bar{p}(\bar{x}, 0.5)$")
    ax.set_title(rf"Centerline Pressure Drop Along Channel ($Re={grid.Re:g}$, {history['scheme']})")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


def animate_result(
    history: Dict,
    video_dir: str = VIDEO_DIR,
    video_format: str = "gif",
    fps: int = 15,) -> str:

    fmt = video_format.lower().strip().lstrip(".")
    if fmt not in ("gif", "mp4"):
        raise ValueError(f"Unsupported animation format '{video_format}'. Choose 'gif' or 'mp4'.")

    os.makedirs(video_dir, exist_ok=True)
    save_path = os.path.join(
        video_dir, f"animation_Re{int(history['Re'])}_{history['scheme']}.{fmt}")

    X, Y = np.meshgrid(history["x"], history["y"], indexing="ij")
    times = history["time"]
    U_hist = history["U"]
    V_hist = history["V"]
    P_hist = history["P"]

    max_frames = 120
    step = max(1, len(times) // max_frames)
    frame_indices = list(range(0, len(times), step))
    if frame_indices[-1] != len(times) - 1:
        frame_indices.append(len(times) - 1)

    u_max = max(1.55, float(np.max(U_hist)))
    v_abs = max(1e-3, float(np.max(np.abs(V_hist))))
    v_deadzone = max(1e-4, 0.01 * v_abs)
    if v_abs <= v_deadzone:
        v_abs = 2.0 * v_deadzone
    levels_v = np.concatenate((
        np.linspace(-v_abs, -v_deadzone, 13),
        np.linspace(v_deadzone, v_abs, 13),
    ))
    V_plot = np.where(np.abs(V_hist) < v_deadzone, 0.0, V_hist)
    p_min = float(np.min(P_hist))
    p_max = max(1e-3, float(np.max(P_hist)))

    levels_u = np.linspace(0.0, u_max, 25)
    levels_p = np.linspace(p_min, p_max, 25)

    fig, axes = plt.subplots(3, 1, figsize=(10.0, 7.5), sharex=True)

    cf_u = axes[0].contourf(X, Y, U_hist[0], levels=levels_u, cmap="viridis")
    cf_v = axes[1].contourf(X, Y, V_plot[0], levels=levels_v, cmap="RdBu_r")
    cf_p = axes[2].contourf(X, Y, P_hist[0], levels=levels_p, cmap="plasma")

    for ax, cf, label in zip(axes, (cf_u, cf_v, cf_p), (r"$\bar{u}$", r"$\bar{v}$", r"$\bar{p}$")):
        ax.set_aspect("equal")
        ax.set_ylabel(r"$\bar{y}$")
        cbar = fig.colorbar(cf, ax=ax, fraction=0.02, pad=0.02)
        cbar.set_label(label)
        cbar.ax.tick_params(labelsize=8)

    axes[2].set_xlabel(r"$\bar{x}$")
    suptitle = fig.suptitle(
        rf"$Re={history['Re']:g}$, {history['scheme']} | $\bar{{t}}={times[0]:.2f}$",
        fontsize=12,)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])

    def update(frame_pos: int):
        idx = frame_indices[frame_pos]
        for ax in axes:
            ax.clear()
        axes[0].contourf(X, Y, U_hist[idx], levels=levels_u, cmap="viridis")
        axes[1].contourf(X, Y, V_plot[idx], levels=levels_v, cmap="RdBu_r")
        axes[2].contourf(X, Y, P_hist[idx], levels=levels_p, cmap="plasma")
        for ax in axes:
            ax.set_aspect("equal")
            ax.set_ylabel(r"$\bar{y}$")
        axes[2].set_xlabel(r"$\bar{x}$")
        suptitle.set_text(
            rf"$Re={history['Re']:g}$, {history['scheme']} | $\bar{{t}}={times[idx]:.2f}$")
        return axes

    anim = FuncAnimation(fig, update, frames=len(frame_indices), interval=1000 // fps, blit=False)
    if fmt == "gif":
        anim.save(save_path, writer=PillowWriter(fps=fps))
    else:
        anim.save(save_path, writer=FFMpegWriter(fps=fps))
    plt.close(fig)
    return save_path


def main(
    Re: float,
    scheme_name: str,
    nx: int | None,
    ny: int | None,
    dt: float | None,
    t_final: float | None,
    video_format: str = "gif",
    plots_dir: str = PLOTS_DIR,
    video_dir: str = VIDEO_DIR,
) -> None:
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)

    rec_nx, rec_ny, rec_dt, rec_tf = recommended_grid_and_dt(Re)
    grid = SimConfig(
        L=5.0,
        H=1.0,
        nx=nx if nx is not None else rec_nx,
        ny=ny if ny is not None else rec_ny,
        Re=Re,
        tau=0.4,
        dt=dt if dt is not None else rec_dt,
        t_final=t_final if t_final is not None else rec_tf,
        tol=1e-6,
        save_stride=max(1, int(0.05 / (dt if dt is not None else rec_dt))),)

    scheme = get_scheme(scheme_name)
    solver = FractionalStepSolver(grid, scheme, assembler_cls=ChannelCellAssemble)
    field = solver.run(store_history=True)
    hist = solver.history

    plot_transient_contours(hist, plots_dir=plots_dir)
    plot_velocity_profiles(grid, field, hist, plots_dir=plots_dir)
    plot_centerline(grid, field, hist, plots_dir=plots_dir)
    anim_path = animate_result(hist, video_dir=video_dir, video_format=video_format)
    print(f"Plots saved in: {os.path.abspath(plots_dir)}")
    print(f"Animation saved in: {os.path.abspath(anim_path)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ME 605 Project VI: 2D Incompressible Channel Flow")
    parser.add_argument("-Re", type=float, default=30.0, help="Reynolds number (default: 30.0)")
    parser.add_argument("-sh", "--scheme", type=str, default="uds", help="Advection scheme: 'uds' or 'cds'")
    parser.add_argument("-Nx", "--Xcells", type=int, default=None, help="Number of cells in x")
    parser.add_argument("-Ny", "--Ycells", type=int, default=None, help="Number of cells in y")
    parser.add_argument("-dt", type=float, default=None, help="Non-dimensional time step")
    parser.add_argument("-tf", "--tfinal", type=float, default=None, help="Final simulation time")
    parser.add_argument("-vf", "--video-format", type=str, default="gif", choices=["gif", "mp4"], help="Animation format: 'gif' or 'mp4' (default: 'gif')")
    args = parser.parse_args()

    t_start = time.perf_counter()
    main(
        args.Re,
        args.scheme,
        args.Xcells,
        args.Ycells,
        args.dt,
        args.tfinal,
        args.video_format,
        PLOTS_DIR,
        VIDEO_DIR,)
    elapsed = time.perf_counter() - t_start
    print(f"Total elapsed time: {elapsed:.2f} s ({elapsed / 60.0:.2f}) min")