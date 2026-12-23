"""Tests of the operations."""

import asyncio
import csv
import io

import pytest
from perd_worker.compiler import compile_contract

import workflow


def collect(stream):
    async def run():
        return [item async for item in stream]

    return asyncio.run(run())


def test_the_operations_compile_as_on_perd():
    assert compile_contract("hydraulic_fracturing_simulation", workflow.workflow) is not None
    assert sorted(workflow.workflow.ops) == ["simulate", "train"]


def test_simulate_returns_the_profiles_as_csv():
    text = asyncio.run(workflow.simulate(nx=21, nt=41, snapshots=5))
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0] == ["x", "t=0", "t=0.5", "t=1", "t=1.5", "t=2"]
    assert len(rows) == 22
    values = [[float(v) for v in row] for row in rows[1:]]
    assert all(row[1] == 0 for row in values)
    assert values[10][-1] > values[10][1] > 0 or values[10][-1] > 0


def test_train_streams_losses_scores_and_profiles():
    rows = collect(workflow.train(width=16, depth=2, points=300, adam_epochs=20, lbfgs_steps=10, seed=3))
    types = workflow.workflow.ops["train"].output_item_types
    assert all(tuple(type(v) for v in row) == types for row in rows)
    kinds = [row[0] for row in rows]
    assert kinds.count("fitted") == 1 and kinds.count("score") == 4
    assert kinds.count("profile_end") == 101 and kinds.count("centre") == 101
    scores = {row[5]: row for row in rows if row[0] == "score"}
    assert scores["Zero width"][4] == pytest.approx(100.0)


def test_a_zero_reference_has_no_relative_error():
    rows = collect(
        workflow.train(leakoff=0.0, t_end=1.0, mu=5.0, height=1.0, width=8, depth=1, points=200, adam_epochs=5,
                       lbfgs_steps=0, ansatz="upstream_hard")
    )
    scores = [row for row in rows if row[0] == "score"]
    assert all(row[4] == -1.0 for row in scores)


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: workflow.simulate(nx=2), "nx"),
        (lambda: workflow.simulate(mu=-1.0), "mu"),
        (lambda: workflow.train(ansatz="free"), "ansatz"),
        (lambda: workflow.train(learning_rate=float("nan")), "learning_rate"),
        (lambda: workflow.train(adam_epochs=0, lbfgs_steps=0), "both zero"),
    ],
)
def test_bad_arguments_are_refused(call, message):
    with pytest.raises(ValueError, match=message):
        result = call()
        if hasattr(result, "__aiter__"):
            collect(result)
        else:
            asyncio.run(result)
