"""Hydraulic fracture width simulation as a PERD workflow.

Two operations serve the method of the Nordgren-FracSim notebooks of Dennis
Delali Kwesi Wayo. ``simulate`` solves the linearised Nordgren equation with
the implicit scheme and returns the widths as a CSV table. ``train`` fits a
physics-informed neural network (PINN) to the same equation and scores it
against a reference solution, beside two simple benchmarks. The method itself
lives in ``nordgren_frac.py``.
"""

from __future__ import annotations

import asyncio
import io
import math
import threading
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowStreamOutput, workflow


def _check(name: str, value: float, low: float, high: float) -> None:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low:g} and {high:g}, not {value}.")


def _problem(e_prime: float, mu: float, height: float, leakoff: float, length: float, t_end: float, initial_width: float):
    import nordgren_frac as nf

    problem = nf.Problem(e_prime, mu, height, leakoff, length, t_end, initial_width)
    problem.check()
    return problem


async def _from_thread(items: Iterator[Any]) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive.

    The thread stops at its next item after the caller cancels the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


@workflow.unary
async def simulate(
    e_prime: float = 30.0,
    mu: float = 8.0,
    height: float = 2.0,
    leakoff: float = 1.0,
    length: float = 1.0,
    t_end: float = 2.0,
    initial_width: float = 0.0,
    nx: int = 100,
    nt: int = 100,
    upstream_grid: bool = False,
    snapshots: int = 11,
) -> str:
    """Solve the linearised Nordgren equation with the implicit scheme.

    The defaults are the case of ``Implicitvalid.ipynb``. ``leakoff`` scales
    the source term of the original code, and ``initial_width`` is the
    amplitude of a half sine at the start. With ``upstream_grid`` the scheme
    repeats the time grid of the notebook. The answer is a CSV text with the
    columns ``x`` and one width column per snapshot time, named ``t=...``.
    """
    import nordgren_frac as nf

    problem = _problem(e_prime, mu, height, leakoff, length, t_end, initial_width)
    _check("nx", nx, 3, 2001)
    _check("nt", nt, 2, 20001)
    _check("snapshots", snapshots, 2, 101)
    field = await asyncio.to_thread(nf.implicit_scheme, problem, int(nx), int(nt), upstream_grid)
    columns = sorted({round(i * (len(field.t) - 1) / (snapshots - 1)) for i in range(snapshots)})
    out = io.StringIO()
    out.write(",".join(["x"] + [f"t={field.t[n]:.4g}" for n in columns]) + "\n")
    for i, x in enumerate(field.x):
        out.write(",".join([f"{x:.6g}"] + [f"{field.width[i, n]:.6g}" for n in columns]) + "\n")
    return out.getvalue()


def _train(problem, settings) -> Iterator[tuple]:
    import nordgren_frac as nf

    fitted = None
    for item in nf.train_pinn(problem, settings):
        if isinstance(item, nf.Fitted):
            fitted = item
        else:
            stage, step, loss = item
            yield "loss", step, loss, 0.0, 0.0, stage
    yield "fitted", 0, fitted.loss, fitted.seconds, 0.0, settings.ansatz
    comparison = nf.compare(problem, fitted.model)
    for rank, s in enumerate(comparison.scores, 1):
        relative = 100.0 * s.relative_l2 if math.isfinite(s.relative_l2) else -1.0
        yield "score", rank, s.rmse, s.max_error, relative, s.name
    pinn = comparison.predictions[nf.PINN_NAME]
    coarse = comparison.predictions[nf.COARSE_NAME]
    for label, n in (("mid", len(comparison.t) // 2), ("end", len(comparison.t) - 1)):
        for i, x in enumerate(comparison.x):
            yield f"profile_{label}", i, float(x), float(comparison.truth[i, n]), float(pinn[i, n]), f"{comparison.t[n]:.4g}"
            yield f"coarse_{label}", i, float(x), float(comparison.truth[i, n]), float(coarse[i, n]), f"{comparison.t[n]:.4g}"
    middle = len(comparison.x) // 2
    for n, t in enumerate(comparison.t):
        yield "centre", n, float(t), float(comparison.truth[middle, n]), float(pinn[middle, n]), ""


@workflow.output_stream
async def train(
    e_prime: float = 30.0,
    mu: float = 8.0,
    height: float = 2.0,
    leakoff: float = 1.0,
    length: float = 1.0,
    t_end: float = 2.0,
    initial_width: float = 0.0,
    width: int = 256,
    depth: int = 3,
    points: int = 5000,
    adam_epochs: int = 1000,
    learning_rate: float = 0.001,
    lbfgs_steps: int = 300,
    ansatz: str = "constrained",
    seed: int = 1234,
) -> WorkflowStreamOutput[str, int, float, float, float, str]:
    """Train a PINN on the linearised Nordgren equation and score it against a reference.

    The physical arguments are those of ``simulate``. The reference is the
    exact solution when ``leakoff`` is zero and a fine implicit grid of 401 by
    4001 points otherwise. ``ansatz`` is ``"constrained"``, the default with
    exact boundary and initial conditions, or ``"upstream_hard"`` and
    ``"upstream_soft"``, the two output forms of the notebook without an
    initial condition.

    The answers are rows of six fields, and field 0 names their kind.

    - ``("loss", step, loss, 0, 0, stage)`` with the stage ``adam`` or ``lbfgs``
    - ``("fitted", 0, final loss, seconds, 0, ansatz)``
    - ``("score", rank, RMSE, maximum error, relative L2 error in percent or -1, model)``
    - ``("profile_mid" or "profile_end", index, x, reference, PINN, time)``
    - ``("coarse_mid" or "coarse_end", index, x, reference, coarse grid, time)``
    - ``("centre", index, t, reference, PINN, "")`` at the middle of the fracture
    """
    import nordgren_frac as nf

    problem = _problem(e_prime, mu, height, leakoff, length, t_end, initial_width)
    for name, value in (("width", width), ("depth", depth), ("points", points), ("adam_epochs", adam_epochs)):
        _check(name, value, 0, 50000)
    settings = nf.PinnSettings(
        int(width), int(depth), int(points), int(adam_epochs), float(learning_rate), int(lbfgs_steps), ansatz, int(seed)
    )
    settings.check()
    async for row in _from_thread(_train(problem, settings)):
        yield row
