# Hydraulic fracturing simulation

This [PERD](https://perd.app) workflow simulates the width of a hydraulic fracture with the linearised Nordgren equation. It solves the equation twice, with a physics-informed neural network (PINN) and with an implicit finite-difference scheme, and it measures the error of the network against a reference solution. It adapts the [Nordgren-FracSim notebooks](https://github.com/DennisWayo/Nordgren-FracSim) of Dennis Delali Kwesi Wayo, the code of the preprint "Nordgren Physics-Informed Neural Networks to Variational Quantum Eigensolver: Advancing Hydraulic Fracturing Simulations in Shale Reservoirs" (Wayo et al., 2025, [doi:10.21203/rs.3.rs-5947578/v1](https://doi.org/10.21203/rs.3.rs-5947578/v1)). The original README is in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md), and the original notebooks keep their place at the root.

## Method

The notebooks solve the equation

$$\frac{\partial w}{\partial t} = D \frac{\partial^2 w}{\partial x^2} + \frac{8 C_L}{\pi \sqrt{t}}, \qquad D = \frac{E'}{128 \mu H}$$

where:

- $w(x, t)$ is the fracture width at the position $x$ and the time $t$,
- $E'$ is the plane-strain modulus, $\mu$ the fluid viscosity and $H$ the fracture height,
- $C_L$ is the leak-off coefficient of Carter's model,
- $x$ runs from 0 to the fracture length $L$, with $w = 0$ at both ends.

Nordgren's model of 1972 diffuses $w^4$ rather than $w$, so this equation is a linearised form for a fracture of fixed length. The last term has the size of Carter's leak-off rate but enters with a positive sign, as in the original code. It therefore acts as a fluid supply spread along the fracture, and the fracture widens over time. All quantities are dimensionless, as in the notebooks.

- **Implicit scheme.** A backward Euler step in time with central differences in space, as in the notebook `Implicitvalid.ipynb`.
- **PINN.** A fully connected network with three hidden layers of 256 tanh neurons, as in `nordgren_pinn.ipynb`. It minimises the squared residual of the equation on 5,000 random collocation points, first with 1,000 Adam epochs and then with 300 L-BFGS iterations. Its output form meets the boundary and the initial conditions exactly.

## Operations

| Operation | Purpose | Answers |
| --- | --- | --- |
| `simulate` | Solves the equation with the implicit scheme | A CSV text with the width profiles at several times |
| `train` | Trains the PINN and scores it against the reference and the benchmarks | A stream of losses, scores and width profiles |

The page runs both operations with the case of `Implicitvalid.ipynb` as the default, so a first run needs no input. It draws the width profiles, the width at the middle of the fracture over time and the training loss, and it exports the profiles of the scheme as a CSV file.

## Accuracy

The PINN is scored on a grid of 101 by 101 points that it never trained on. The reference is an implicit grid of 401 by 4,001 points, or the exact solution when there is no source. The table gives the relative L2 error, the norm of the error over the norm of the reference, for the default case ($E' = 30$, $\mu = 8$, $H = 2$, $C_L = 1$, $L = 1$, two time units).

| Solution | Relative L2 error |
| --- | --- |
| PINN, default seed 1234 | 3.3 % |
| PINN, seeds 1, 2 and 3 | 2.3 %, 16.9 % and 2.4 % |
| Implicit scheme, 11 by 11 grid | 5.1 % |
| Implicit scheme, 100 by 100 grid of the notebook | 0.17 % |
| Zero width | 100 % |

The PINN beats the coarse 11 by 11 grid for three of the four seeds. It loses to the 100 by 100 grid of the notebook for all four seeds, and that grid solves in a few milliseconds while the PINN trains for three to five minutes. The PINN is therefore a demonstration of the method and not a faster or more accurate solver for this problem.

## Reproduction of the published results

The original README reports training losses of 3.17e-9 for the Adam run and 7.06e-8 for the Adam and L-BFGS run, but no error against a reference.

- The Adam setting of the notebook (output form $x (1 - x) N$, 1,000 epochs) reaches losses from 7.4e-10 to 5.7e-9 over three seeds in this port. The Adam and L-BFGS setting (a boundary penalty on two points) reaches 1.8e-7 with 200 L-BFGS iterations for one seed.
- These losses are small because the PINN notebook has no source term ($C_L = 0$) and no initial condition, and its boundary widths are zero. The width $w = 0$ then solves the problem exactly. The trained networks stay below 6e-4 everywhere, which is the trivial solution. The curve $x^2 t^{1/3}$ that the notebook draws as the analytical solution does not satisfy the equation or the boundary condition at $x = 1$.
- The implicit scheme of this port repeats the notebook to within 1e-9 with the option **Time grid of the notebook**. That grid evaluates the source at $t = 10^{-6}$ in the first step, which adds a width of about 51 at once. The notebook therefore shows a width of 53 at the middle after two time units, while the converged solution is 6.9. The default scheme takes the mean of the source over each step and converges to the reference.

## Differences from the notebooks

- **Framework.** The PINN runs on PyTorch instead of TensorFlow, with the same layers, the same Glorot initial weights and the same learning-rate decay of 10 % per 500 epochs. L-BFGS runs for a fixed number of iterations instead of to the default limit of SciPy.
- **A problem with a non-trivial solution.** The default PINN includes the source term and the initial condition, so its error can be measured. The two output forms of the notebook remain as options.
- **Weighted residual.** With a source, the residual is weighted by $\sqrt{t / T}$, because the source is singular at $t = 0$.
- **Source in the scheme.** The default scheme takes the mean of the source over each time step and uses the same step for the times and the labels.
- **Quantum computing.** The notebook `nordgren_vqe.ipynb` needs Qiskit and minimises a placeholder Hamiltonian that is not derived from the equation, so the workflow leaves it out. It stays in the repository.

## Local tests

```bash
python -m venv .venv && source .venv/bin/activate
pip install "perd-worker[page]" pytest -r requirements.txt
pytest
```

The suite takes a few seconds. It checks the port of the implicit scheme against the loop of the notebook and the convergence of the scheme to the exact solution.

## Licence and credits

The code is under the MIT licence of the original repository, with the copyright line "Copyright (c) 2025 DeepNerd" in [LICENSE](LICENSE). The workflow uses no measured data. All data are synthetic and come from the equations in the code of the repository. Please cite the preprint and the software record of the original ([doi:10.5281/zenodo.15043799](https://doi.org/10.5281/zenodo.15043799)) when you use the method.
