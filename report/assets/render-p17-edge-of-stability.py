"""Replay the P17 seed-0 task at every step, save the trace and render the report figure.

The replay uses the P17 checker's own trajectories and dense Hessians. Before
anything is written, the ratios at the checker's checkpoints must agree with
``results/checker_results.json``.
"""

from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from math_of_computing.landscapes.mlp import MlpLandscape
from math_of_computing.problems import _sharpness as sharpness
from math_of_computing.problems import p17_edge_of_stability as p17


ASSETS = Path(__file__).resolve().parent
RESULTS = ASSETS.parents[1] / "results"
TRACE = RESULTS / "P17-trace-seed-0.json"


def top_eigenvalue(matrix):
    return sharpness.dense_top_eigenpair(matrix)[0]


def build_trace(task):
    landscape = MlpLandscape(task.inputs, task.targets, task.hidden_width)
    dense_task = replace(task, checkpoint_every=1)
    gd_params = p17._gd_checkpoint_params(dense_task)
    rms_params, averages = p17._rmsprop_checkpoints(dense_task)
    rms_hessians = [landscape.hessian(params) for params in rms_params]
    gd_sharpness = np.array([top_eigenvalue(landscape.hessian(p)) for p in gd_params])
    raw_sharpness = np.array([top_eigenvalue(h) for h in rms_hessians])
    preconditioned = np.array([
        top_eigenvalue(sharpness.dense_preconditioned_matrix(h, s, task.rmsprop_epsilon))
        for h, s in zip(rms_hessians, averages)
    ])
    return {
        "gd": {
            "ratio": task.learning_rate * gd_sharpness / 2,
            "loss": np.array([landscape.loss(p) for p in gd_params]),
        },
        "rmsprop": {
            "ratio": task.rmsprop_learning_rate * preconditioned / 2,
            "raw_ratio": task.rmsprop_learning_rate * raw_sharpness / 2,
            "loss": np.array([landscape.loss(p) for p in rms_params]),
            "raw_sharpness": raw_sharpness,
            "gradient_norm": np.array([np.linalg.norm(landscape.grad(p)) for p in rms_params]),
            "mean_root_square_avg": np.array([np.sqrt(s).mean() for s in averages]),
        },
    }


def check_against_saved(trace, task):
    problems = json.loads((RESULTS / "checker_results.json").read_text())["problems"]
    (problem,) = [item for item in problems if item["problem_id"] == "P17"]
    (case,) = [item for item in problem["cases"] if item["case_id"] == f"seed-{task.seed}"]
    saved = case["diagnostics"]
    for name, key in (("gd", "reference_ratios"), ("rmsprop", "rmsprop_reference_ratios")):
        replayed = trace[name]["ratio"][:: task.checkpoint_every]
        np.testing.assert_allclose(replayed, saved[key], rtol=1e-6, err_msg=name)


def coordinates(values):
    return " ".join(f"({step},{value:.6g})" for step, value in enumerate(values))


def figure_source(trace):
    gd, rms = trace["gd"], trace["rmsprop"]
    return rf"""\documentclass[border=2pt]{{standalone}}
\usepackage{{amsmath,pgfplots}}
\usepgfplotslibrary{{groupplots}}
\usetikzlibrary{{calc}}
\pgfplotsset{{compat=1.18}}
\definecolor{{gd}}{{HTML}}{{C27C00}}
\definecolor{{rmsprop}}{{HTML}}{{00875F}}
\begin{{document}}
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=2 by 1, horizontal sep=54pt}},
  scale only axis, width=186pt, height=80pt,
  xmin=0, xmax=1000, xticklabel style={{/pgf/number format/1000 sep={{}}}}, xtick={{0,200,400,600,800,1000}}, xlabel={{Training step}},
  axis line style={{black!70}}, tick align=outside, xtick pos=bottom, ytick pos=left,
  tick label style={{font=\footnotesize}}, label style={{font=\small}},
  legend style={{font=\footnotesize, draw=none, column sep=3pt, /tikz/every even column/.append style={{column sep=10pt}}}},
  ymajorgrids, grid style={{black!12}}, every axis plot/.append style={{line width=0.9pt}},
]
\nextgroupplot[ylabel={{Ratio $r$}}, ymin=-0.12, ymax=4, ytick={{0,1,2,3,4}},
  legend columns=3, legend to name=shared]
\addplot[black, line width=0.4pt, forget plot] coordinates {{(0,1) (1000,1)}};
\addplot[gd] coordinates {{{coordinates(gd["ratio"])}}};
\addlegendentry{{GD}}
\addplot[rmsprop, densely dashed] coordinates {{{coordinates(rms["ratio"])}}};
\addlegendentry{{RMSProp}}
\addplot[black!55, densely dotted] coordinates {{{coordinates(rms["raw_ratio"])}}};
\addlegendentry{{RMSProp run, raw $H$}}
\node[anchor=south east, font=\footnotesize] at (axis cs:1000,1.25) {{stability threshold $r=1$}};
\node[anchor=south east, font=\footnotesize, black!65] at (axis cs:1000,0.02) {{raw $H$ stays below 0.02}};
\nextgroupplot[ylabel={{Training loss}}, ymode=log, ymin=2e-3, ymax=4e-1]
\addplot[gd] coordinates {{{coordinates(gd["loss"])}}};
\addplot[rmsprop, densely dashed] coordinates {{{coordinates(rms["loss"])}}};
\end{{groupplot}}
\node[anchor=south] at ($(group c1r1.north)!0.5!(group c2r1.north)+(0,3pt)$) {{\pgfplotslegendfromname{{shared}}}};
\end{{tikzpicture}}
\end{{document}}
"""


def main():
    task = p17.P17EdgeOfStability().generate(0)
    trace = build_trace(task)
    check_against_saved(trace, task)
    record = {
        "problem_id": "P17",
        "seed": task.seed,
        "steps": task.steps,
        "gd_learning_rate": task.learning_rate,
        "rmsprop_learning_rate": task.rmsprop_learning_rate,
        "rmsprop_rho": task.rmsprop_rho,
        "rmsprop_epsilon": task.rmsprop_epsilon,
        **{name: {key: values.tolist() for key, values in run.items()} for name, run in trace.items()},
    }
    TRACE.write_text(json.dumps(record) + "\n")
    with TemporaryDirectory() as directory:
        build = Path(directory)
        (build / "figure.tex").write_text(figure_source(trace))
        for _ in range(2):  # the shared legend is placed on the second pass
            subprocess.run(
                ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "figure.tex"],
                cwd=build, check=True, stdout=subprocess.DEVNULL,
            )
        shutil.copyfile(build / "figure.pdf", ASSETS / "p17-edge-of-stability.pdf")


if __name__ == "__main__":
    main()
