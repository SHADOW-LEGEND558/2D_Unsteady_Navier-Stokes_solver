# 2D Unsteady Navier-Stokes Solver

A modular, finite-volume 2D Computational Fluid Dynamics (CFD) solver for unsteady incompressible laminar channel flow ($\bar{u}, \bar{v}, \bar{p}$) in Python. Uses a uniform collocated Cartesian grid with the Finite Volume Method, Rhie-Chow face velocity interpolation, and a fractional-step projection algorithm.

## Simulation Preview

<p align="center">
  <img src="Results/demo_animation.gif" alt="Simulation Preview" width="700">
</p>

## Problem Domain & Boundary Conditions

<p align="center">
  <img src="Results/Domain.png" alt="Computational Domain and Boundary Conditions" width="700">
</p>

---

## Features

* **Data Containers:** `SimConfig` and `FlowField` encapsulate channel geometry ($\bar{L}, \bar{H}$), uniform Cartesian grids ($N_x, N_y$), dimensionless parameters ($Re, \bar{\tau}$), time-stepping controls, and cell-centered/face-centered velocity and pressure fields.
* **Flexible Spatial Discretization:** Matrix-free convective flux evaluation and sparse discrete operators supporting both first-order **Upwind (`UpwindScheme`)** and second-order **Central Differencing (`CDSScheme`)** schemes.
* **Fractional-Step Time Integration & Pressure-Velocity Coupling:**
  * `MomentumSolver`: Predictor step combining Crank-Nicolson implicit diffusion with Explicit Euler ($n = 0$), 2nd-order Adams-Bashforth ($n = 1$), and 3rd-order Adams-Bashforth ($n \ge 2$) for convection.
  * `RhieChowInterpolator` & `TermCorrection`: Collocated-grid pressure-velocity coupling via Rhie-Chow interpolation and a pre-factored sparse Pressure Poisson solver to enforce mass conservation.
* **Built-in Post-Processing & Diagnostics:** Tools for computing the 99% hydrodynamic entry length ($\bar{x}_e$), multi-time transient contour plots ($\bar{u}, \bar{v}, \bar{p}$), streamwise/transverse velocity profiles, centerline development plots, and `.gif`/`.mp4` animations.

$$\bar{u}_{\text{in}}(\bar{t}) = 1 - e^{-\bar{t}/\bar{\tau}}$$

$$\max\left(\frac{\|\bar{u}^{n+1} - \bar{u}^n\|_\infty}{\Delta \bar{t}}, \, \frac{\|\bar{v}^{n+1} - \bar{v}^n\|_\infty}{\Delta \bar{t}}\right) < \text{tol}$$

---

## Governing Equations

The solver models the dimensionless 2D incompressible continuity and Navier-Stokes momentum equations:

$$\frac{\partial \bar{u}}{\partial \bar{x}} + \frac{\partial \bar{v}}{\partial \bar{y}} = 0$$

$$\frac{\partial \bar{u}}{\partial \bar{t}} + \frac{\partial (\bar{u}\bar{u})}{\partial \bar{x}} + \frac{\partial (\bar{v}\bar{u})}{\partial \bar{y}} = -\frac{\partial \bar{p}}{\partial \bar{x}} + \frac{1}{Re}\left(\frac{\partial^2 \bar{u}}{\partial \bar{x}^2} + \frac{\partial^2 \bar{u}}{\partial \bar{y}^2}\right)$$

$$\frac{\partial \bar{v}}{\partial \bar{t}} + \frac{\partial (\bar{u}\bar{v})}{\partial \bar{x}} + \frac{\partial (\bar{v}\bar{v})}{\partial \bar{y}} = -\frac{\partial \bar{p}}{\partial \bar{y}} + \frac{1}{Re}\left(\frac{\partial^2 \bar{v}}{\partial \bar{x}^2} + \frac{\partial^2 \bar{v}}{\partial \bar{y}^2}\right)$$

where $Re = \frac{U_0 H}{\nu}$ is the Reynolds number, subject to an exponentially ramping uniform inlet velocity ($\bar{u} = \bar{u}_{\text{in}}(\bar{t}), \, \bar{v} = 0$ at $\bar{x} = 0$), no-slip top and bottom walls ($\bar{u} = \bar{v} = 0$ at $\bar{y} = 0, 1$), and zero-gradient outflow with reference pressure $\bar{p} = 0$ at $\bar{x} = \bar{L}$.

---

## Project Structure

```text
├── Results/
│   ├── Plots/                     # Contour plots, velocity profiles, centerline, and mesh independence figures
│   ├── Video/                     # Rendered transient flow animations (.gif / .mp4)
│   └── demo_animation.gif
├── Project_6.py                   # Core SimConfig, FlowField, spatial operators, Rhie-Chow, and FractionalStepSolver
├── Run_File_6.py                  # Driver script for running simulations and generating plots and animations
├── Mesh_Independence_6.py         # Parallel grid and time-step independence verification
├── LICENSE                        # Apache License 2.0
└── README.md                      # Project documentation
```

---

## Installation

Clone the repository and install the required scientific Python dependencies:

```bash
git clone https://github.com/SHADOW-LEGEND558/2D_Unsteady_Navier-Stokes_solver.git
cd 2D_Unsteady_Navier-Stokes_solver
pip install numpy scipy matplotlib
```

*(Optional: Install `ffmpeg` if exporting transient animations to `.mp4` format.)*

---

## Quick Start

Configure a 2D unsteady channel flow simulation at $Re = 30$ and generate static plots and a `.gif` animation:

```python
from Project_6 import SimConfig, CDSScheme, FractionalStepSolver
from Run_File_6 import (
    ChannelCellAssemble,
    plot_transient_contours,
    plot_velocity_profiles,
    plot_centerline,
    animate_result,
)

# 1. Define simulation parameters and grid resolution
grid = SimConfig(
    L=5.0,
    H=1.0,
    nx=150,
    ny=41,
    Re=30.0,
    tau=0.4,
    dt=1e-3,
    t_final=15.0,
    tol=1e-6,
    save_stride=50,
)

# 2. Instantiate and run the solver
scheme = CDSScheme()  # Options: UpwindScheme(), CDSScheme()
solver = FractionalStepSolver(grid, scheme, assembler_cls=ChannelCellAssemble)
field = solver.run(store_history=True)
history = solver.history

# 3. Generate diagnostic plots and transient animation
plot_transient_contours(history)
plot_velocity_profiles(grid, field, history)
plot_centerline(grid, field, history)
animate_result(history, video_format="gif")
```

You can also run simulations directly from the command line using `Run_File_6.py`:

```bash
python Run_File_6.py -Re 30 -sh cds -vf gif
```

---

## Numerical Guidelines

* **Grid Resolution & Cell Péclet Criterion:** When using Central Differencing (`CDSScheme` / `-sh cds`), ensure the cell Péclet number satisfies $Pe_{\Delta x} = Re \, |\bar{u}| \, \Delta \bar{x} \le 2$ to avoid non-physical spatial oscillations. Using the recommended grids on $\bar{L} = 5$ ($N_x = 150, N_y = 41$ for $Re = 30$; $N_x = 200, N_y = 51$ for $Re = 50$) keeps $\Delta \bar{x} \le 0.033$ and $Pe_{\Delta x} \le 2$.
* **Transient Startup & Steady-State Convergence:** The inlet velocity ramps smoothly with time constant $\bar{\tau} = 0.4$. Running up to $\bar{t}_{\text{final}} \in [6.0, 22.0]$ (scaled with $Re$) or until the velocity residual drops below $10^{-6}$ captures both startup transients and fully developed parabolic Poiseuille flow ($\bar{u}_{\max} = 1.5$).
* **Mesh Independence Logic:** Mesh and time-step independence (`Mesh_Independence_6.py`) is evaluated at the highest Reynolds number ($Re = 50$) by computing the relative percentage change in total channel pressure drop $\Delta \bar{P}(\bar{t} = 0.5)$ across successively refined $N_x$, $N_y$, and $\Delta \bar{t}$ stages until the change falls below the prescribed $0.5\%$ tolerance in every dimension.

---