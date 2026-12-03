import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib.pyplot as plt

from Solver import (
    SimConfig,
    FractionalStepSolver,)
from Run_File import (
    PLOTS_DIR,
    ChannelCellAssemble,
    get_scheme,)

def compute_total_pressure_drop(
    conv_scheme: str,
    Nx: int,
    Ny: int,
    dt: float,
    Re: float = 50.0,
    tau: float = 0.4,
    L: float = 5.0,
    H: float = 1.0,
    t_transient: float = 0.5,
    steady_tol: float = -1.0,) -> float:

    config = SimConfig(
        L=L,
        H=H,
        nx=Nx,
        ny=Ny,
        Re=Re,
        tau=tau,
        dt=dt,
        t_final=t_transient,
        tol=steady_tol,)
    scheme = get_scheme(conv_scheme)
    solver = FractionalStepSolver(config, scheme, assembler_cls=ChannelCellAssemble)
    field = solver.run(store_history=False)

    # Outlet pressure at x = L is 0; average across the inlet cell column (i = 0)
    return float(np.mean(field.P[0, :]))

def _eval_dp_task(task):
    try:
        return compute_total_pressure_drop(*task)
    except RuntimeError:
        # Only catch numerical blow-up on overly coarse grids/large dt
        return np.nan

def run_independence_stage(
    param_list,
    fixed_params,
    vary_param,
    conv_scheme,
    Re,
    tau=0.4,
    tol=0.5,
    L=5.0,
    H=1.0,
    t_transient=0.5,):
    
    tasks = []
    for val in param_list:
        params = dict(fixed_params)
        params[vary_param] = val
        tasks.append((
            conv_scheme,
            params["Nx"],
            params["Ny"],
            params["dt"],
            Re,
            tau,
            L,
            H,
            t_transient,))

    with ProcessPoolExecutor() as executor:
        dp_list = list(executor.map(_eval_dp_task, tasks))

    rel_change_list = [None]
    optimal_val = None

    for idx in range(1, len(dp_list)):
        prev_dp = dp_list[idx - 1]
        curr_dp = dp_list[idx]

        if not (np.isfinite(prev_dp) and np.isfinite(curr_dp)) or abs(prev_dp) < 1e-14:
            rel_change_list.append(np.nan)
            continue

        rel_change = (abs(curr_dp - prev_dp) / abs(prev_dp)) * 100.0
        rel_change_list.append(rel_change)

        if rel_change < tol and optimal_val is None:
            optimal_val = param_list[idx]

    if optimal_val is None:
        optimal_val = param_list[-1]

    return dp_list, rel_change_list, optimal_val

def mesh_independence(
    Nx_list,
    Ny_list,
    dt_list,
    Ny_init=41,
    dt_init=1e-3,
    conv_scheme="uds",
    Re=50.0,
    tau=0.4,
    L=5.0,
    H=1.0,
    t_transient=0.5,
    tol=0.5,
    save_path=None,):
    
    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, f"mesh_independence_Re{int(Re)}_{conv_scheme}.png")
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    dp_x, rel_x, Nx_opt = run_independence_stage(
        Nx_list,
        {"Ny": Ny_init, "dt": dt_init},
        vary_param="Nx",
        conv_scheme=conv_scheme,
        Re=Re,
        tau=tau,
        tol=tol,
        L=L,
        H=H,
        t_transient=t_transient,)

    dp_y, rel_y, Ny_opt = run_independence_stage(
        Ny_list,
        {"Nx": Nx_opt, "dt": dt_init},
        vary_param="Ny",
        conv_scheme=conv_scheme,
        Re=Re,
        tau=tau,
        tol=tol,
        L=L,
        H=H,
        t_transient=t_transient,)

    dp_dt, rel_dt, dt_opt = run_independence_stage(
        dt_list,
        {"Nx": Nx_opt, "Ny": Ny_opt},
        vary_param="dt",
        conv_scheme=conv_scheme,
        Re=Re,
        tau=tau,
        tol=tol,
        L=L,
        H=H,
        t_transient=t_transient,)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))

    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.plot(Nx_list[1:], rel_x[1:], "s-", color="b", label=rf"$N_y={Ny_init}, \Delta\bar{{t}}={dt_init}$")
    ax1.axhline(tol, color="gray", linestyle="--", alpha=0.7, label=f"Tol ({tol}%)")
    ax1.axvline(Nx_opt, color="g", linestyle=":", label=rf"Optimal $N_x^*$ = {Nx_opt}")
    ax1.set_xlabel(r"Axial Grid Resolution ($N_x$)")
    ax1.set_ylabel(r"Relative (%) Change in $\Delta\bar{P}$")
    ax1.set_title(r"Stage 1: $N_x$ Independence")
    ax1.legend()

    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.plot(Ny_list[1:], rel_y[1:], "s-", color="r", label=rf"$N_x^*={Nx_opt}, \Delta\bar{{t}}={dt_init}$")
    ax2.axhline(tol, color="gray", linestyle="--", alpha=0.7, label=f"Tol ({tol}%)")
    ax2.axvline(Ny_opt, color="g", linestyle=":", label=rf"Optimal $N_y^*$ = {Ny_opt}")
    ax2.set_xlabel(r"Vertical Grid Resolution ($N_y$)")
    ax2.set_ylabel(r"Relative (%) Change in $\Delta\bar{P}$")
    ax2.set_title(r"Stage 2: $N_y$ Independence")
    ax2.legend()

    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.plot(dt_list[1:], rel_dt[1:], "s-", color="m", label=rf"$N_x^*={Nx_opt}, N_y^*={Ny_opt}$")
    ax3.axhline(tol, color="gray", linestyle="--", alpha=0.7, label=f"Tol ({tol}%)")
    ax3.axvline(dt_opt, color="g", linestyle=":", label=rf"Optimal $\Delta\bar{{t}}^*$ = {dt_opt}")
    ax3.set_xscale("log")
    ax3.invert_xaxis()
    ax3.set_xlabel(r"Dimensionless Time Step ($\Delta\bar{t}$)")
    ax3.set_ylabel(r"Relative (%) Change in $\Delta\bar{P}$")
    ax3.set_title(r"Stage 3: $\Delta\bar{t}$ Independence")
    ax3.legend()

    fig.suptitle(rf"$Re = {Re}$ | {conv_scheme.upper()} Scheme | $\Delta\bar{{P}}(\bar{{t}}={t_transient})$ Convergence (Tol = {tol}%)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)

    summary = {
        "dp_x": dp_x,
        "rel_x": rel_x,
        "dp_y": dp_y,
        "rel_y": rel_y,
        "dp_dt": dp_dt,
        "rel_dt": rel_dt,
    }
    return Nx_opt, Ny_opt, dt_opt, summary, fig


def main():
    scheme_tolerances = {
        "uds": 0.5,
        "cds": 0.5,
    }
    # Test at highest Re = 50 (thinnest boundary layers & strictest CFL/Peclet limits)
    Re = 50.0
    tau = 0.4
    L = 5.0
    H = 1.0
    t_transient = 0.5

    print(f"Measuring Delta_P at fixed transient time t = {t_transient}")

    # Odd Ny ensures a cell center lies directly on the channel centerline (y = 0.5)
    Nx_list = [50, 75, 100, 125, 150, 200, 250]
    Ny_list = [15, 21, 31, 41, 51, 61, 81]
    dt_list = [4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4]

    optimal_results = {}
    figs = []
    for conv_scheme, tol in scheme_tolerances.items():
        Nx_opt, Ny_opt, dt_opt, summary, fig = mesh_independence(
            Nx_list=Nx_list,
            Ny_list=Ny_list,
            dt_list=dt_list,
            Ny_init=41,
            dt_init=1e-3,
            conv_scheme=conv_scheme,
            Re=Re,
            tau=tau,
            L=L,
            H=H,
            t_transient=t_transient,
            tol=tol,)
        idx_opt = dt_list.index(dt_opt)
        optimal_results[conv_scheme] = (Nx_opt, Ny_opt, dt_opt, summary["dp_dt"][idx_opt])
        figs.append(fig)

    for conv_scheme, (Nx_opt, Ny_opt, dt_opt, dp_opt) in optimal_results.items():
        print(
            f"[{conv_scheme.upper()}] Optimum Mesh & Time Step at t = {t_transient} (tol = {scheme_tolerances[conv_scheme]}%): "
            f"Nx = {Nx_opt}, Ny = {Ny_opt}, dt = {dt_opt} | Optimal Delta_P = {dp_opt:.5f}"
        )
    plt.show()
    for fig in figs:
        plt.close(fig)

if __name__ == "__main__":
    start_time = time.perf_counter()
    main()
    elapsed = time.perf_counter() - start_time
    print(f"Total elapsed time: {elapsed:.2f} s ({elapsed / 60.0:.2f}) min")