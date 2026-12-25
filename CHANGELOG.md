# Changelog

## 0.2.0

- The workflow is built with perd-worker 0.10, so its worker and its page have read-only files, `/tmp` in memory and 50 MiB of scratch disk each.
- The operations, the page and all answers are unchanged.

## 0.1.0

- First version as a PERD workflow, ported from the Nordgren-FracSim notebooks of Dennis Delali Kwesi Wayo.
- The PINN runs on PyTorch instead of TensorFlow, and the implicit scheme on numpy alone.
- The PINN now carries the source term and an initial condition, and its error is measured against a fine implicit grid or the exact solution.
- The implicit scheme takes the mean of the source over each time step by default. An option restores the time grid of the notebook.
- Two implicit grids and a zero field stand beside the PINN as benchmarks.
- The quantum computing notebook is kept in the repository but is not part of the workflow.
