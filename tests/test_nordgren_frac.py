"""Tests of the method, without PERD."""

import math
from dataclasses import replace

import numpy as np
import pytest

import nordgren_frac as nf


def notebook_scheme(e_prime, mu, height, c_l, t_end, nx, nt):
    """The loop of Implicitvalid.ipynb, copied with its plots removed."""
    t_0 = 0.0
    dx = 1.0 / (nx - 1)
    dt = t_end / nt
    t = np.linspace(0, t_end, nt)
    w0 = np.zeros((nx, nt))
    alpha = e_prime / (128 * mu * height * dx**2)
    beta = 1 / dt
    for n in range(0, nt - 1):
        a = np.zeros((nx, nx))
        b = np.zeros(nx)
        for i in range(1, nx - 1):
            a[i, i - 1] = -alpha
            a[i, i] = 2 * alpha + beta
            a[i, i + 1] = -alpha
            b[i] = beta * w0[i, n] + (8 * c_l) / (np.pi * np.sqrt(t[n] - t_0 + 1e-6))
        a[0, 0] = a[-1, -1] = 1
        b[0] = b[-1] = 0
        w0[:, n + 1] = np.linalg.solve(a, b)
    return w0


def test_the_upstream_grid_repeats_the_notebook():
    field = nf.implicit_scheme(nf.Problem(), nx=100, nt=100, upstream_grid=True)
    expected = notebook_scheme(30.0, 8.0, 2.0, 1.0, 2.0, 100, 100)
    np.testing.assert_allclose(field.width, expected, rtol=1e-9, atol=1e-9)


def test_the_scheme_converges_to_the_exact_solution():
    problem = nf.Problem(leakoff=0.0, initial_width=1.0)
    errors = []
    for n in (21, 81):
        field = nf.implicit_scheme(problem, nx=n, nt=n)
        exact = nf.analytical(problem, field.x, field.t)
        errors.append(np.max(np.abs(field.width - exact)))
    assert errors[1] < errors[0] / 3 and errors[1] < 2e-3


def test_the_default_case_grows_symmetrically_and_converges():
    problem = nf.Problem()
    coarse = nf.implicit_scheme(problem, nx=101, nt=101)
    fine = nf.implicit_scheme(problem, nx=401, nt=4001)
    assert np.all(coarse.width >= 0)
    np.testing.assert_allclose(coarse.width, coarse.width[::-1], atol=1e-10)
    assert np.all(np.diff(coarse.width[50]) > 0)  # the middle widens at all times
    # Without diffusion the middle would reach 16 C_L sqrt(T) / pi.
    assert coarse.width[50, -1] == pytest.approx(16 * math.sqrt(2) / math.pi, rel=0.05)
    gap = np.max(np.abs(nf.interpolate(fine, coarse.x, coarse.t) - coarse.width))
    assert gap < 0.05


def test_without_source_and_initial_width_the_solution_is_zero():
    field = nf.implicit_scheme(nf.Problem(leakoff=0.0), nx=20, nt=20)
    assert not field.width.any()


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(mu=0.0), "mu"),
        (dict(leakoff=-1.0), "leakoff"),
        (dict(t_end=float("nan")), "t_end"),
    ],
)
def test_bad_problems_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        nf.implicit_scheme(replace(nf.Problem(), **change))


def test_bad_settings_are_refused():
    with pytest.raises(ValueError, match="ansatz"):
        nf.PinnSettings(ansatz="other").check()
    with pytest.raises(ValueError, match="both zero"):
        nf.PinnSettings(adam_epochs=0, lbfgs_steps=0).check()


def fit(problem, settings):
    items = list(nf.train_pinn(problem, settings))
    assert isinstance(items[-1], nf.Fitted)
    return items[:-1], items[-1]


SMALL = nf.PinnSettings(width=32, depth=2, points=500, adam_epochs=60, lbfgs_steps=20, seed=7)


def test_the_constrained_pinn_meets_the_boundary_and_initial_conditions():
    problem = nf.Problem(initial_width=0.5)
    model = nf.Pinn(problem, SMALL)
    x, t = np.linspace(0, 1, 11), np.linspace(0, 2, 11)
    w = model.predict(x, t)
    assert np.abs(w[[0, -1], :]).max() < 1e-6
    np.testing.assert_allclose(w[:, 0], problem.initial(x), atol=1e-3)  # float32 and a clamp at t = 1e-8


def test_training_lowers_the_loss_and_beats_the_zero_field():
    progress, fitted = fit(nf.Problem(), SMALL)
    assert [p[0] for p in progress][-1] == "lbfgs"
    adam = [p[2] for p in progress if p[0] == "adam"]
    assert fitted.loss < adam[0] / 10
    comparison = nf.compare(nf.Problem(), fitted.model)
    scores = {s.name: s for s in comparison.scores}
    assert scores[nf.ZERO_NAME].relative_l2 == pytest.approx(1.0)
    assert scores[nf.PINN_NAME].relative_l2 < 0.5
    assert scores[nf.NOTEBOOK_NAME].relative_l2 < 0.01


def test_training_repeats_itself_for_one_seed():
    a = fit(nf.Problem(), replace(SMALL, adam_epochs=5, lbfgs_steps=0))[0]
    b = fit(nf.Problem(), replace(SMALL, adam_epochs=5, lbfgs_steps=0))[0]
    assert a == b


def test_the_notebook_case_reaches_the_trivial_solution():
    """The loss of the notebook falls to about 1e-9 because w = 0 solves its problem."""
    problem, settings = nf.upstream_case()
    _, fitted = fit(problem, replace(settings, width=64, points=1000, adam_epochs=300))
    assert fitted.loss < 1e-6
    w = fitted.model.predict(*nf.evaluation_grid(problem))
    assert np.abs(w).max() < 0.01


def test_the_soft_ansatz_runs_with_its_boundary_penalty():
    problem, settings = nf.upstream_case()
    _, fitted = fit(problem, replace(SMALL, ansatz="upstream_soft", lbfgs_steps=0))
    assert math.isfinite(fitted.loss)
