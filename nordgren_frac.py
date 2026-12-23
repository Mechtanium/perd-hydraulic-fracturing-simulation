"""Fracture width under the linearised Nordgren equation, by an implicit scheme and by a PINN.

This module ports the method of the notebooks ``nordgren_pinn.ipynb`` and
``Implicitvalid.ipynb`` of Dennis Delali Kwesi Wayo. It needs numpy for the
implicit scheme and torch for the physics-informed neural network (PINN), and
it runs without PERD.

The notebooks solve

.. math::

    \\frac{\\partial w}{\\partial t} = D \\frac{\\partial^2 w}{\\partial x^2} + q(t), \\qquad D = \\frac{E'}{128 \\mu H}, \\qquad q(t) = \\frac{8 C_L}{\\pi \\sqrt{t}}

where:

- :math:`w(x, t)` is the fracture width,
- :math:`E'` is the plane-strain modulus, :math:`\\mu` the fluid viscosity and :math:`H` the fracture height,
- :math:`C_L` is the leak-off coefficient of Carter's model,
- :math:`x` runs from 0 to the length :math:`L`, with :math:`w = 0` at both ends.

The notebooks write the diffusion term for :math:`w` itself, while Nordgren's
equation of 1972 diffuses :math:`w^4`, so the problem here is a linearised
form. The term :math:`q` has the size of Carter's leak-off rate but enters
with a positive sign, as in the original code, so it acts as a fluid supply
spread along the fracture. A run with :math:`C_L = 0` and no initial width has
the trivial solution :math:`w = 0`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Iterator

import numpy as np

ANSATZES = ("constrained", "upstream_hard", "upstream_soft")
"""Output forms of the PINN.

``constrained`` meets the boundary and initial conditions exactly and is the
default. ``upstream_hard`` is the form of the Adam cell of the notebook,
:math:`w = x (1 - x) N`, with no initial condition. ``upstream_soft`` is the
form of the Adam and L-BFGS cell, :math:`w = N`, with a boundary penalty on two
points and no initial condition.
"""

PINN_NAME = "PINN"
COARSE_NAME = "Implicit scheme, 11 x 11 grid"
NOTEBOOK_NAME = "Implicit scheme, 100 x 100 grid"
ZERO_NAME = "Zero width"
REFERENCE_NAME = "Implicit scheme, fine grid"


# ----------------------------------------------------------------- the problem
@dataclass(frozen=True)
class Problem:
    """A fracture, its fluid and the simulated period.

    The defaults are the case of ``Implicitvalid.ipynb``.
    """

    e_prime: float = 30.0
    mu: float = 8.0
    height: float = 2.0
    leakoff: float = 1.0
    length: float = 1.0
    t_end: float = 2.0
    initial_width: float = 0.0

    @property
    def diffusivity(self) -> float:
        return self.e_prime / (128.0 * self.mu * self.height)

    @property
    def source_scale(self) -> float:
        """The factor :math:`8 C_L / \\pi` of the source term."""
        return 8.0 * self.leakoff / math.pi

    def check(self) -> None:
        for name, low, high in (
            ("e_prime", 1e-6, 1e6),
            ("mu", 1e-6, 1e6),
            ("height", 1e-6, 1e6),
            ("leakoff", 0.0, 1e3),
            ("length", 1e-3, 1e4),
            ("t_end", 1e-3, 1e4),
            ("initial_width", 0.0, 1e3),
        ):
            value = getattr(self, name)
            if not (math.isfinite(value) and low <= value <= high):
                raise ValueError(f"{name} must lie between {low:g} and {high:g}, not {value}.")

    def initial(self, x: np.ndarray) -> np.ndarray:
        """The initial width, a half sine of amplitude ``initial_width``."""
        return self.initial_width * np.sin(np.pi * x / self.length)


@dataclass
class Field:
    """Widths on a grid, with ``width[i, n]`` at ``x[i]`` and ``t[n]``."""

    x: np.ndarray
    t: np.ndarray
    width: np.ndarray


def analytical(problem: Problem, x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The exact solution without source, a decaying half sine.

    Valid for ``leakoff = 0`` only. Returns the widths on the grid of ``x`` by ``t``.
    """
    if problem.leakoff != 0:
        raise ValueError("The analytical solution needs leakoff = 0.")
    rate = problem.diffusivity * (math.pi / problem.length) ** 2
    return problem.initial_width * np.outer(np.sin(np.pi * x / problem.length), np.exp(-rate * t))


# ------------------------------------------------------------ implicit scheme
def implicit_scheme(problem: Problem, nx: int = 100, nt: int = 100, upstream_grid: bool = False) -> Field:
    """Solve the problem with the backward Euler scheme of the notebooks.

    The default grid has ``nt`` equally spaced times from 0 to ``t_end``, and
    the source enters as its mean over a time step, which stays finite at
    :math:`t = 0`. With ``upstream_grid`` the function repeats the notebook
    line by line. The step is then ``t_end / nt`` while the times are labelled
    ``linspace(0, t_end, nt)``, and the source is taken at the start of a step
    with an offset of :math:`10^{-6}`.
    """
    problem.check()
    if not (3 <= nx <= 2001 and 2 <= nt <= 20001):
        raise ValueError(f"nx must lie between 3 and 2001 and nt between 2 and 20001, not {nx} and {nt}.")
    x = np.linspace(0.0, problem.length, nx)
    t = np.linspace(0.0, problem.t_end, nt)
    dx = problem.length / (nx - 1)
    dt = problem.t_end / nt if upstream_grid else problem.t_end / (nt - 1)
    alpha = problem.diffusivity / dx**2
    beta = 1.0 / dt
    width = np.zeros((nx, nt))
    width[:, 0] = problem.initial(x)
    width[0, 0] = width[-1, 0] = 0.0

    if upstream_grid:
        a = np.zeros((nx, nx))
        for i in range(1, nx - 1):
            a[i, i - 1] = -alpha
            a[i, i] = 2 * alpha + beta
            a[i, i + 1] = -alpha
        a[0, 0] = a[-1, -1] = 1
        for n in range(nt - 1):
            b = np.zeros(nx)
            b[1:-1] = beta * width[1:-1, n] + problem.source_scale / np.sqrt(t[n] + 1e-6)
            width[:, n + 1] = np.linalg.solve(a, b)
        return Field(x, t, width)

    m = nx - 2
    a = np.diag(np.full(m, 2 * alpha + beta)) - alpha * (np.eye(m, k=1) + np.eye(m, k=-1))
    inverse = np.linalg.inv(a)
    roots = np.sqrt(t)
    for n in range(nt - 1):
        source = problem.source_scale * 2.0 * (roots[n + 1] - roots[n]) / dt
        width[1:-1, n + 1] = inverse @ (beta * width[1:-1, n] + source)
    return Field(x, t, width)


def interpolate(field: Field, x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of a field onto the grid of ``x`` by ``t``."""
    along_x = np.stack([np.interp(x, field.x, field.width[:, n]) for n in range(len(field.t))], axis=1)
    return np.stack([np.interp(t, field.t, row) for row in along_x], axis=0)


def reference(problem: Problem, x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The reference widths, exact without source and a fine implicit grid with one."""
    if problem.leakoff == 0:
        return analytical(problem, x, t)
    return interpolate(implicit_scheme(problem, nx=401, nt=4001), x, t)


@dataclass(frozen=True)
class Score:
    name: str
    rmse: float
    max_error: float
    relative_l2: float
    """The norm of the error over the norm of the reference, NaN when the reference is zero."""


def score(name: str, predicted: np.ndarray, truth: np.ndarray) -> Score:
    error = predicted - truth
    norm = float(np.linalg.norm(truth))
    return Score(
        name,
        float(np.sqrt(np.mean(error**2))),
        float(np.max(np.abs(error))),
        float(np.linalg.norm(error) / norm) if norm > 0 else float("nan"),
    )


def evaluation_grid(problem: Problem, nx: int = 101, nt: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """The scoring grid, separate from the random collocation points of the PINN."""
    return np.linspace(0.0, problem.length, nx), np.linspace(0.0, problem.t_end, nt)


# ------------------------------------------------------------------------ PINN
@dataclass(frozen=True)
class PinnSettings:
    """Settings of the network and its training. The defaults follow the notebook."""

    width: int = 256
    depth: int = 3
    points: int = 5000
    adam_epochs: int = 1000
    learning_rate: float = 1e-3
    lbfgs_steps: int = 300
    ansatz: str = "constrained"
    seed: int = 1234

    def check(self) -> None:
        for name, low, high in (
            ("width", 4, 1024),
            ("depth", 1, 8),
            ("points", 100, 50000),
            ("adam_epochs", 0, 20000),
            ("lbfgs_steps", 0, 5000),
            ("seed", 0, 2**31 - 1),
        ):
            value = getattr(self, name)
            if not low <= value <= high:
                raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")
        if not (math.isfinite(self.learning_rate) and 1e-6 <= self.learning_rate <= 0.1):
            raise ValueError(f"learning_rate must lie between 1e-06 and 0.1, not {self.learning_rate}.")
        if self.ansatz not in ANSATZES:
            raise ValueError(f"ansatz must be one of {', '.join(ANSATZES)}, not {self.ansatz!r}.")
        if self.adam_epochs + self.lbfgs_steps == 0:
            raise ValueError("adam_epochs and lbfgs_steps are both zero. Give one of them a positive value.")


@dataclass
class Fitted:
    """The end of a training, with the network and the final loss."""

    model: object
    loss: float
    seconds: float


def _network(settings: PinnSettings):
    import torch
    from torch import nn

    layers: list = []
    size = 2
    for _ in range(settings.depth):
        layers += [nn.Linear(size, settings.width), nn.Tanh()]
        size = settings.width
    layers.append(nn.Linear(size, 1))
    net = nn.Sequential(*layers)
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)  # the Glorot default of Keras
            nn.init.zeros_(layer.bias)
    return net.to(torch.float32)


class Pinn:
    """A network with the output form of one ansatz, in physical units."""

    def __init__(self, problem: Problem, settings: PinnSettings):
        self.problem = problem
        self.settings = settings
        self.net = _network(settings)

    def __call__(self, x, t):
        import torch

        p = self.problem
        xs, ts = x / p.length, t / p.t_end
        raw = self.net(torch.cat([xs, ts], dim=1))
        if self.settings.ansatz == "upstream_soft":
            return raw
        if self.settings.ansatz == "upstream_hard":
            return xs * (1 - xs) * raw
        factor = torch.sqrt(ts.clamp_min(1e-8)) if p.leakoff > 0 else ts
        initial = p.initial_width * torch.sin(math.pi * xs)
        return initial + xs * (1 - xs) * factor * raw

    def predict(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The widths on the grid of ``x`` by ``t``."""
        import torch

        gx, gt = np.meshgrid(x, t, indexing="ij")
        with torch.no_grad():
            xs = torch.tensor(gx.reshape(-1, 1), dtype=torch.float32)
            ts = torch.tensor(gt.reshape(-1, 1), dtype=torch.float32)
            return self(xs, ts).numpy().reshape(gx.shape).astype(float)


def _residual(model: Pinn, x, t):
    import torch

    w = model(x, t)
    w_t, w_x = torch.autograd.grad(w.sum(), (t, x), create_graph=True)
    w_xx = torch.autograd.grad(w_x.sum(), x, create_graph=True)[0]
    p = model.problem
    source = p.source_scale / torch.sqrt(t + 1e-6) if p.leakoff > 0 else 0.0
    return w_t - p.diffusivity * w_xx - source


def train_pinn(problem: Problem, settings: PinnSettings) -> Iterator[tuple[str, int, float] | Fitted]:
    """Train a PINN, yielding ``(stage, step, loss)`` and at last a :class:`Fitted`.

    The loss is the mean square residual of the equation on random collocation
    points, plus 30 times the boundary error for the ``upstream_soft`` ansatz.
    Adam runs first with a learning rate that falls by 10 % every 500 epochs,
    then L-BFGS for ``lbfgs_steps`` iterations, as in the notebook.
    """
    import torch

    problem.check()
    settings.check()
    torch.manual_seed(settings.seed)
    start = time.perf_counter()
    model = Pinn(problem, settings)
    x = (torch.rand(settings.points, 1) * problem.length).requires_grad_(True)
    t = (torch.rand(settings.points, 1) * problem.t_end).requires_grad_(True)
    x_edge = torch.tensor([[0.0], [problem.length]])
    t_edge = torch.rand(2, 1) * problem.t_end

    # The source term is singular at t = 0, and so is the residual near the
    # two ends of the fracture. The constrained form weights the residual by
    # the square root of time, which keeps the loss finite.
    weight = torch.sqrt(t.detach() / problem.t_end) if settings.ansatz == "constrained" and problem.leakoff > 0 else 1.0

    def loss_of():
        loss = torch.mean((weight * _residual(model, x, t)) ** 2)
        if settings.ansatz == "upstream_soft":
            loss = loss + 30.0 * torch.mean(model(x_edge, t_edge) ** 2)
        return loss

    adam = torch.optim.Adam(model.net.parameters(), lr=settings.learning_rate)
    decay = torch.optim.lr_scheduler.LambdaLR(adam, lambda epoch: 0.9 ** (epoch / 500))
    loss = float("nan")
    every = max(1, settings.adam_epochs // 200)
    for epoch in range(settings.adam_epochs):
        adam.zero_grad()
        value = loss_of()
        value.backward()
        adam.step()
        decay.step()
        loss = float(value.detach())
        if not math.isfinite(loss):
            raise ValueError("The training diverged. Lower the learning rate or the number of points.")
        if epoch % every == 0 or epoch == settings.adam_epochs - 1:
            yield "adam", epoch + 1, loss

    if settings.lbfgs_steps:
        lbfgs = torch.optim.LBFGS(
            model.net.parameters(), lr=1.0, max_iter=10, history_size=50, line_search_fn="strong_wolfe"
        )

        def closure():
            lbfgs.zero_grad()
            value = loss_of()
            value.backward()
            return value

        for step in range(0, settings.lbfgs_steps, 10):
            lbfgs.step(closure)
            loss = float(loss_of().detach())
            yield "lbfgs", step + 10, loss
    yield Fitted(model, loss, time.perf_counter() - start)


@dataclass
class Comparison:
    """The scores of the PINN and the benchmarks against the reference."""

    scores: list[Score]
    x: np.ndarray
    t: np.ndarray
    truth: np.ndarray
    predictions: dict[str, np.ndarray]


def compare(problem: Problem, model: Pinn) -> Comparison:
    """Score the PINN, two implicit grids and a zero field on the evaluation grid."""
    x, t = evaluation_grid(problem)
    truth = reference(problem, x, t)
    predictions = {
        PINN_NAME: model.predict(x, t),
        COARSE_NAME: interpolate(implicit_scheme(problem, nx=11, nt=11), x, t),
        NOTEBOOK_NAME: interpolate(implicit_scheme(problem, nx=100, nt=100), x, t),
        ZERO_NAME: np.zeros_like(truth),
    }
    scores = [score(name, values, truth) for name, values in predictions.items()]
    return Comparison(scores, x, t, truth, predictions)


def upstream_case() -> tuple[Problem, PinnSettings]:
    """The case of the PINN notebook, with no source and no initial width on the unit square."""
    return Problem(e_prime=30.0, mu=5.0, height=1.0, leakoff=0.0, t_end=1.0), PinnSettings(lbfgs_steps=0, ansatz="upstream_hard")


def with_seed(settings: PinnSettings, seed: int) -> PinnSettings:
    return replace(settings, seed=seed)
