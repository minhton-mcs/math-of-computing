"""Render the report's P06 figure from the saved seed-0 experiment."""

import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


ASSETS = Path(__file__).resolve().parent
RESULT = ASSETS.parents[1] / "results" / "P06-experiment-seed-0.json"
SERIES = (
    ("adam", "Adam, corrected", "blue!65!black, solid"),
    ("adam_uncorrected", "Adam, raw", "red!65!black, dashed"),
    ("adagrad", "AdaGrad", "teal!70!black, dotted"),
    ("adamw", r"AdamW ($\lambda=0.1$)", "violet!75!black, dashdotted"),
)


def render_axis(config, metrics, *, show_gap=False):
    options = (
        r"ylabel={Loss gap}, ymode=log, ytick={1e-9,1e-6,1e-3},"
        r"xlabel={Training step (log scale)}"
        if show_gap
        else r"ylabel={Cross-entropy}, ytick={0.63,0.66,0.69}, xticklabels={},"
        r"legend columns=2, legend style={at={(0.5,1.08)}, anchor=south, draw=none}"
    )
    commands = [rf"\nextgroupplot[{options}]"]
    baseline = config["minimum_loss"] if show_gap else 0.0
    early_steps = config["early_loss_steps"]
    interval = config["loss_interval"]

    for key, label, style in SERIES:
        run = metrics[key]
        points = list(enumerate(run["early_losses"]))
        points.extend(
            (index * interval, loss)
            for index, loss in enumerate(run["losses"])
            if index * interval > early_steps
        )
        coordinates = " ".join(
            f"({math.log1p(step):.10g},{loss - baseline:.15g})"
            for step, loss in points
        )
        commands.append(rf"\addplot[{style}] coordinates {{{coordinates}}};")
        if not show_gap:
            commands.append(rf"\addlegendentry{{{label}}}")
        if (rise := run["first_loss_increase"]) is not None:
            loss = run["early_losses"][rise] - baseline
            color = style.split(",", 1)[0]
            commands.append(
                rf"\addplot[{color}, only marks, mark=o, mark size=1.7pt, "
                rf"mark options={{fill=white}}, forget plot] "
                rf"coordinates {{({math.log1p(rise):.10g},{loss:.15g})}};"
            )

    return "\n".join(commands)


def main():
    (result,) = json.loads(RESULT.read_text())
    config, metrics = result["configuration"], result["metrics"]
    assert metrics["adam"]["losses"] == metrics["adamw_no_decay"]["losses"]
    assert metrics["adam"]["early_losses"] == metrics["adamw_no_decay"]["early_losses"]
    ticks = (0, 2, 5, 10, 20, 50, config["iterations_per_optimizer"])
    source = rf"""\documentclass[border=2pt]{{standalone}}
\usepackage{{pgfplots}}
\usepgfplotslibrary{{groupplots}}
\pgfplotsset{{compat=1.18}}
\begin{{document}}
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=1 by 2, vertical sep=8pt}},
  scale only axis, width=157pt, height=58pt,
  xmin=-0.04, xmax={math.log1p(ticks[-1]) + 0.04},
  xtick={{{','.join(f'{math.log1p(step):.10g}' for step in ticks)}}},
  xticklabels={{{','.join(map(str, ticks))}}},
  axis line style={{black!70}}, tick align=outside,
  tick label style={{font=\footnotesize}}, label style={{font=\small}},
  legend style={{font=\footnotesize, column sep=3pt}},
  ymajorgrids, grid style={{black!15}}, every axis plot/.append style={{thick}},
]
{render_axis(config, metrics)}
{render_axis(config, metrics, show_gap=True)}
\end{{groupplot}}
\end{{tikzpicture}}
\end{{document}}
"""
    with TemporaryDirectory() as directory:
        build = Path(directory)
        (build / "figure.tex").write_text(source)
        subprocess.run(
            ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "figure.tex"],
            cwd=build,
            check=True,
        )
        shutil.copyfile(build / "figure.pdf", ASSETS / "p06-learning-curves.pdf")


if __name__ == "__main__":
    main()
