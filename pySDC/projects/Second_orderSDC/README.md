# Spectral Deferred Correction Methods for Second-Order Problems

Python code for the plots of the paper *Spectral Deferred Correction Methods for Second-Order Problems* by Akramov, Götschel, Minion, Ruprecht and Speck ([SIAM Journal on Scientific Computing, 2024](https://doi.org/10.1137/23M1592596)).

You are welcome to use and adapt this code under the terms of the BSD license.
If you use it, in whole or in part, for a publication, please cite the paper:

> I. Akramov, S. Götschel, M. Minion, D. Ruprecht, R. Speck. Spectral deferred correction methods for second-order problems. *SIAM Journal on Scientific Computing* 46(3), A1690–A1713, 2024. DOI: [10.1137/23M1592596](https://doi.org/10.1137/23M1592596), preprint: [arXiv:2310.08352](https://arxiv.org/abs/2310.08352)

[![DOI](https://img.shields.io/badge/DOI-10.1137%2F23M1592596-blue)](https://doi.org/10.1137/23M1592596)

## Second-order SDC in a nutshell

Spectral deferred corrections (SDC) can be seen as a Picard iteration for a fully implicit collocation problem, preconditioned by a cheap low-order time-stepping method.
For first-order problems, SDC is well studied and gives methods of arbitrary order with good stability properties.
Before this paper, SDC for second-order problems had only been tested numerically, in the Boris-SDC method of Winkel et al. for the Lorentz equations, and there was no theory for general second-order problems.

The paper considers second-order initial value problems

$$x'' = f(t, x, x'), \qquad \text{written as} \qquad x' = v,\quad v' = f(t, x, v),$$

and analyses the convergence and stability of SDC that uses **velocity-Verlet** as the base method:

- **Collocation problem.** Position and velocity are written in integral (Picard) form on $M$ Gauss–Legendre nodes. For the position, the force is integrated twice, using the matrix $QQ = Q \cdot Q$; for the velocity, it is integrated once, using the quadrature matrix $Q$.
- **Sweeps.** Each SDC iteration is a velocity-Verlet sweep through the nodes, plus correction terms with the integrals of the previous iterate. If $f$ does not depend on $v$, the sweep is fully explicit. In the Penning trap, the velocity-dependent Lorentz force $v \times B$ is handled with the Boris trick.
- **Convergence order.** Each iteration increases the order by **two** if the force $f$ does not depend on the velocity, but only by **one** if it does. The order is capped by the order of the underlying collocation method ($2M$ for Gauss–Legendre nodes).
- **Stability.** The SDC iteration converges if and only if the spectral radius of its iteration matrix $K_{sdc}$ is less than one. For the damped harmonic oscillator, this depends only on $\Delta t\,\kappa$ and $\Delta t\,\mu$.
- **Efficiency.** SDC can be more efficient than plain Picard iteration and than the classical fourth-order Runge–Kutta–Nyström method (RKN-4).

The code is built on the [`boris_2nd_order`](../../implementations/sweeper_classes/boris_2nd_order.py) sweeper of pySDC.

## Test problems

Two test problems are used:

- **Damped harmonic oscillator** $x'' + \mu x' + \kappa x = 0$ — used to compute linear stability domains.
- **Penning trap** — a charged particle in an electric field $E$ and a constant magnetic field $B$,
  $x' = v,\; v' = \alpha\,[E(x) + v \times B]$, with $\omega_E = 4.9$ and $\omega_B = 25$.
  The magnetic field points in the vertical direction, so the Lorentz force $v \times B$ acts only in the horizontal plane ($x_1, x_2$). There the force depends on the velocity, and the particle gyrates quickly around the field lines. In the vertical direction ($x_3$) the force depends only on the position, and the motion is a slow harmonic oscillation. This makes the problem a natural test of both convergence results above.

The figures below were produced with the scripts in this folder. All scripts write their data and plots (as PDF) to a `data/` folder relative to the directory they are run from.

## Project overview

| File | Description |
| --- | --- |
| [`penningtrap_Simulation.py`](penningtrap_Simulation.py) | Core of the project: `compute_error` (convergence and work–precision data), `plotmanager` (plotting) and `Stability_implementation` (stability domains). |
| [`penningtrap_params.py`](penningtrap_params.py) | Default problem, sweeper and level parameters for the Penning trap. |
| [`penningtrap_HookClass.py`](penningtrap_HookClass.py) | Hook class collecting particle positions, velocities and energy during the run. |
| [`dampedharmonic_oscillator_run_stability.py`](dampedharmonic_oscillator_run_stability.py) | Stability domains of SDC, Picard iteration and RKN-4 (Figs. 1 and 2). |
| [`penningtrap_run_error.py`](penningtrap_run_error.py) | Local and global convergence order (Figs. 3–5, Table 1). |
| [`penningtrap_run_Hamiltonian_error.py`](penningtrap_run_Hamiltonian_error.py) | Long-time Hamiltonian (energy) error (Fig. 6). |
| [`penningtrap_run_work_precision.py`](penningtrap_run_work_precision.py) | Work–precision diagrams (Fig. 7). |
| [`check_data_folder.py`](check_data_folder.py) | Creates the `data/` folder if it does not exist. |

The sweeper itself is implemented in [`boris_2nd_order.py`](../../implementations/sweeper_classes/boris_2nd_order.py), the Penning trap problem in [`PenningTrap_3D.py`](../../implementations/problem_classes/PenningTrap_3D.py), the harmonic oscillator in [`HarmonicOscillator.py`](../../implementations/problem_classes/HarmonicOscillator.py), and RKN-4 / Velocity–Verlet in [`Runge_Kutta_Nystrom.py`](../../implementations/sweeper_classes/Runge_Kutta_Nystrom.py).
The tests for this project are in [`pySDC/tests/test_projects/test_second_orderSDC`](../../tests/test_projects/test_second_orderSDC).

## Stability

For the damped harmonic oscillator, one SDC step can be written as $u_{n+1} = R(\Delta t\,\kappa, \Delta t\,\mu)\,u_n$.
The plots show contour lines of the spectral radius of $R$ over the $(\Delta t\,\kappa, \Delta t\,\mu)$ plane; the method is stable where the value is at most 1.
They are generated with [`dampedharmonic_oscillator_run_stability.py`](dampedharmonic_oscillator_run_stability.py) using three Gauss–Legendre nodes ($M=3$).

**Converged methods (Fig. 1).** With many iterations ($K=50$) SDC and Picard iteration both converge to the underlying collocation method, but only where the iteration itself converges.
SDC has a much larger stability region than Picard iteration and RKN-4.
The last plot shows the spectral radius of the SDC iteration matrix $K_{sdc}$: SDC converges where it is below 1.

<p align="center">
  <img src="figures/stability_SDC_M3_K50.png" width="24%" alt="SDC stability region, M=3, K=50"/>
  <img src="figures/stability_Picard_M3_K50.png" width="24%" alt="Picard stability region, M=3, K=50"/>
  <img src="figures/stability_RKN4.png" width="24%" alt="RKN-4 stability region"/>
  <img src="figures/spectral_radius_Ksdc_M3.png" width="24%" alt="Spectral radius of the SDC iteration matrix"/>
</p>

To reproduce, set `kappa_max=18` and `mu_max=18` in `Stability_implementation`.

**Fixed number of iterations (Fig. 2).** With only a few iterations, SDC is no longer bounded by the convergence region of the iteration. Its stability domain changes with $K$, as the plots for $K=2$ and $K=4$ show.

<p align="center">
  <img src="figures/stability_SDC_M3_K2.png" width="32%" alt="SDC stability region, M=3, K=2"/>
  <img src="figures/stability_SDC_M3_K4.png" width="32%" alt="SDC stability region, M=3, K=4"/>
</p>

To reproduce, set `kappa_max=30`, `mu_max=30` and `maxiter` in `dampedharmonic_oscillator_params()` to 1, 2, 3 or 4, and run each value separately.

## Convergence order

The following plots use the Penning trap with $M=5$ Gauss–Legendre nodes and the parameters from [`penningtrap_params.py`](penningtrap_params.py). The initial guess at the nodes is random, because the choice of initial guess affects the observed order.
Markers are the relative errors for $K$ iterations; the black lines show the expected order.
They are generated with [`penningtrap_run_error.py`](penningtrap_run_error.py) through `compute_error.run_local_error()` and `compute_error.run_global_error()`.

**Local order (Figs. 3 and 4).** For a single time step, the error in the position is one order higher than the error in the velocity, because the position is obtained by integrating twice.
In the horizontal direction (left pair), the force depends on the velocity, and the local order grows by one per iteration.
In the vertical direction (right pair), the force does not depend on the velocity, and the local order grows by two per iteration, as predicted by the theory.

<p align="center">
  <img src="figures/local_conv_pos_axis1.png" width="24%" alt="Local convergence, position, horizontal axis"/>
  <img src="figures/local_conv_vel_axis1.png" width="24%" alt="Local convergence, velocity, horizontal axis"/>
  <img src="figures/local_conv_pos_axis3.png" width="24%" alt="Local convergence, position, vertical axis"/>
  <img src="figures/local_conv_vel_axis3.png" width="24%" alt="Local convergence, velocity, vertical axis"/>
</p>

Settings: `dt=0.015625/4` with `axes=(0,)` for the horizontal axis, and `dt=0.015625*4` with `axes=(2,)` for the vertical axis.

**Global order (Fig. 5).** After integrating up to $T_{end}=2$, the observed global order is $K$ in the horizontal direction and $2K$ in the vertical direction, until it is capped by the collocation order $2M$.
For $K=10$ the collocation order $2M=10$ is reached, and the errors approach machine precision.

<p align="center">
  <img src="figures/global_conv_pos_axis1.png" width="32%" alt="Global convergence, position, horizontal axis"/>
  <img src="figures/global_conv_pos_axis3.png" width="32%" alt="Global convergence, position, vertical axis"/>
</p>

Settings: `dt=0.015625*2`, run once with `axes=(0,)` and once with `axes=(2,)`. The y-axis limits are set by hand in `plotmanager.plot_convergence`.
The velocity plots are also written to the `data/` folder.

**Table 1.** `run_global_error()` also fits the observed order and writes it next to the expected order in `data/global_order_vs_approx_order.csv`. Use `K_iter=(2, 3, 4, 10)` with:

- `M=2`: `dt=0.015625/2`, `num_nodes=2`
- `M=3`: `dt=0.015625`, `num_nodes=3`
- `M=4`: `dt=0.015625*4`, `num_nodes=4`

## Long-time energy error (Fig. 6)

[`penningtrap_run_Hamiltonian_error.py`](penningtrap_run_Hamiltonian_error.py) integrates an undamped harmonic oscillator for $10^6$ periods and records the relative error of the Hamiltonian for SDC with $K=2, 3, 4$ and for RKN-4.
The plot shows how the energy error of each method develops over very long times.
This run takes many hours. Run each case (`main(...)` call) separately, then call `plot_Hamiltonian_error(K, M, dt)` to make the plot from the saved data in `data/`.

## Work–precision (Fig. 7)

The work–precision diagrams compare the relative error against the number of right-hand side evaluations.
Boris-SDC (solid lines) is compared with Picard iteration (dashed lines) for the same number of iterations, and with RKN-4.
Boris-SDC reaches the same accuracy with fewer function evaluations than Picard iteration. With enough iterations it is also more efficient than RKN-4, especially in the vertical direction, where SDC gains two orders per iteration.

<p align="center">
  <img src="figures/work_precision_pos_axis1.png" width="32%" alt="Work-precision, position, horizontal axis"/>
  <img src="figures/work_precision_pos_axis3.png" width="32%" alt="Work-precision, position, vertical axis"/>
</p>

Generated with [`penningtrap_run_work_precision.py`](penningtrap_run_work_precision.py):

- Horizontal axis (left): `dt=0.015625*4`, `K_iter=(2, 4, 6)`, `dt_cont=2` and `axes=(0,)`.
- Vertical axis (right): `dt=0.015625*2`, `K_iter=(1, 2, 3)` and `axes=(2,)`.

`dt_cont` shifts the RKN-4 (and Velocity–Verlet, `VV=True`) time steps so that their curves are in a comparable range.

## Who do I talk to?

This code is written by [Ikrom Akramov](https://www.mat.tuhh.de/home/iakramov/?homepage_id=iakramov).
