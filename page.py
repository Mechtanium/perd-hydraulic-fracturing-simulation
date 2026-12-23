"""The page of the hydraulic fracturing workflow, with the fracture and the settings on the left.

The PINN tab runs ``train`` and compares the network with the reference
solution and two implicit grids. The implicit tab runs ``simulate`` and draws
the width profiles of the scheme.
"""

import csv
import io

import perdlit as pl

from workflow import simulate, train

ANSATZ_LABELS = {
    "constrained": "Exact boundary and initial conditions (default)",
    "upstream_hard": "Notebook, Adam cell: x(1 - x) N, no initial condition",
    "upstream_soft": "Notebook, Adam and L-BFGS cell: N with a boundary penalty",
}


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The charts fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.0f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


# --------------------------------------------------------------------- sidebar
with pl.sidebar:
    pl.header("Fracture and fluid")
    e_prime = pl.number_input("Plane-strain modulus E'", 0.001, 1e6, 30.0, 1.0, key="e_prime")
    mu = pl.number_input("Fluid viscosity μ", 0.001, 1e6, 8.0, 0.5, key="mu")
    height = pl.number_input("Fracture height H", 0.001, 1e6, 2.0, 0.5, key="height")
    leakoff = pl.number_input(
        "Source coefficient C_L",
        0.0,
        1000.0,
        1.0,
        0.1,
        key="leakoff",
        help="Scales the term 8 C_L / (π √t) of the original code, which adds fluid along the fracture.",
    )
    initial_width = pl.number_input(
        "Initial width (half-sine amplitude)", 0.0, 1000.0, 0.0, 0.1, key="initial_width"
    )
    length = pl.number_input("Fracture length L", 0.001, 1e4, 1.0, 0.1, key="length")
    t_end = pl.number_input("Simulated time", 0.001, 1e4, 2.0, 0.1, key="t_end")
    pl.caption("All quantities are in consistent, dimensionless units, as in the notebooks.")

    pl.header("PINN")
    ansatz = pl.selectbox("Output form", list(ANSATZ_LABELS), key="ansatz", help=" | ".join(ANSATZ_LABELS.values()))
    adam_epochs = pl.number_input("Adam epochs", 0, 20000, 1000, 100, key="adam_epochs")
    lbfgs_steps = pl.number_input("L-BFGS iterations", 0, 5000, 300, 10, key="lbfgs_steps")
    seed = pl.number_input("Random seed", 0, 2**31 - 1, 1234, 1, key="seed")
    with pl.expander("Network"):
        points = pl.number_input("Collocation points", 100, 50000, 5000, 500, key="points")
        width = pl.number_input("Neurons per layer", 4, 1024, 256, 16, key="width")
        depth = pl.number_input("Hidden layers", 1, 8, 3, 1, key="depth")
        learning_rate = pl.number_input("Learning rate", 0.000001, 0.1, 0.001, 0.0001, key="learning_rate")

    pl.header("Implicit scheme")
    nx = pl.number_input("Grid points in x", 3, 2001, 100, 10, key="nx")
    nt = pl.number_input("Time steps", 2, 20001, 100, 10, key="nt")
    upstream_grid = pl.checkbox(
        "Time grid of the notebook",
        False,
        key="upstream_grid",
        help="Repeats the notebook, whose step is t_end / nt while its times are labelled with the step t_end / (nt - 1).",
    )

physics = {
    "e_prime": e_prime,
    "mu": mu,
    "height": height,
    "leakoff": leakoff,
    "length": length,
    "t_end": t_end,
    "initial_width": initial_width,
}

# ------------------------------------------------------------------------ page
pl.title("Hydraulic fracture width, PINN and implicit scheme")
pl.markdown(
    "The width of a hydraulic fracture of fixed length under the **linearised Nordgren equation** "
    "$\\partial w / \\partial t = D \\, \\partial^2 w / \\partial x^2 + q(t)$, with $D = E' / (128 \\mu H)$, "
    "zero width at both ends and the source $q = 8 C_L / (\\pi \\sqrt{t})$ of the original code. "
    "A physics-informed neural network (PINN) and a backward Euler scheme solve the same problem."
)

pinn_tab, implicit_tab = pl.tabs(["PINN against the reference", "Implicit scheme"], key="tabs")

with pinn_tab:
    run = pl.button(
        "Train the PINN",
        callable=train,
        kwargs={
            **physics,
            "width": width,
            "depth": depth,
            "points": points,
            "adam_epochs": adam_epochs,
            "learning_rate": learning_rate,
            "lbfgs_steps": lbfgs_steps,
            "ansatz": ansatz,
            "seed": seed,
        },
        key="train",
    )
    run_line(run, "A training takes about 3 to 5 minutes on 2 vCPU with the default settings.")
    pl.progress(run, total=adam_epochs + lbfgs_steps, field=1, where=(0, "loss"), key="train_progress")

    columns = pl.columns(4)
    names = ["PINN", "Implicit scheme, 11 x 11 grid", "Implicit scheme, 100 x 100 grid", "Zero width"]
    titles = ["PINN error (%)", "11 x 11 grid error (%)", "100 x 100 grid error (%)", "Zero width error (%)"]
    for column, name, title in zip(columns, names, titles):
        column.metric(title, run, field=4, fmt=".2f", where=[(0, "score"), (5, name)])
    pl.caption(
        "Relative L2 errors against the reference on a 101 x 101 grid that the PINN never trained on. "
        "The reference is the exact solution without source and an implicit grid of 401 x 4001 points with one. "
        "With the defaults the PINN error spans 2.3 % to 17 % over four seeds. It beats the 11 x 11 grid for three of "
        "the four seeds and loses to the 100 x 100 grid of the notebook, which solves in a few milliseconds, for all four. "
        "An error of -1 means a zero reference, where only the absolute errors in the table count."
    )
    pl.feed(
        run,
        fields=[5, 4, 2, 3],
        labels=["Model", "Relative L2 error (%)", "RMSE", "Maximum error"],
        where=(0, "score"),
        height=200,
        key="scores",
        empty="The scores appear after the training.",
    )

    a, b = pl.columns(2)
    with a:
        pl.subheader("Width at the end time")
        pl.line_chart(
            run,
            x=2,
            y=[3, 4],
            where=(0, "profile_end"),
            labels=["x", "Width"],
            legend=["Reference", "PINN"],
            key="profile_end",
        )
    with b:
        pl.subheader("Width at the middle of the fracture")
        pl.line_chart(
            run,
            x=2,
            y=[3, 4],
            where=(0, "centre"),
            labels=["Time", "Width"],
            legend=["Reference", "PINN"],
            key="centre",
        )
    a, b = pl.columns(2)
    with a:
        pl.subheader("Width at half time")
        pl.line_chart(
            run,
            x=2,
            y=[3, 4],
            where=(0, "profile_mid"),
            labels=["x", "Width"],
            legend=["Reference", "PINN"],
            key="profile_mid",
        )
    with b:
        pl.subheader("Training loss")
        pl.line_chart(run, x=1, y=2, where=(0, "loss"), labels=["Step", "Loss"], y_scale="log", key="loss")
    pl.caption(
        "The loss counts Adam epochs and then L-BFGS iterations. A low loss alone does not show a useful network, "
        "because the notebook case without source and initial width has the solution w = 0, which any network near zero "
        "fits with a loss of about 1e-9."
    )

with implicit_tab:
    solved = pl.button(
        "Solve",
        callable=simulate,
        kwargs={**physics, "nx": nx, "nt": nt, "upstream_grid": upstream_grid},
        key="simulate",
    )
    run_line(solved, "The scheme solves the default grid in well under a second.")
    if solved.state == "done" and isinstance(solved.result, str):
        rows = list(csv.reader(io.StringIO(solved.result)))
        header, body = rows[0], [[float(v) for v in row] for row in rows[1:]]
        pl.subheader("Width profiles")
        pl.line_chart(
            [tuple(row) for row in body],
            x=0,
            y=list(range(1, len(header))),
            labels=["x", "Width"],
            legend=header[1:],
            height=360,
            key="profiles",
        )
        middle = len(body) // 2
        pl.metric("Largest width at the end time", max(row[-1] for row in body))
        pl.metric("Width at the middle at the end time", body[middle][-1])
        pl.download(
            "Download the profiles", solved.result.encode(), filename="profiles.csv", mime="text/csv", key="csv"
        )
    pl.caption(
        "The defaults are the case of the notebook Implicitvalid.ipynb, E' = 30, μ = 8, H = 2 and C_L = 1 over 2 time units."
    )
