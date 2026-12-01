"""Renders a ChartProblem's bar chart as a PIL.Image, in memory, no file
I/O required. No bar is color-coded by the answer here, unlike the
sibling portfolio's agent-task-environment-state-benchmark multimodal
extension: the whole point of this task is that the model has to compare
bar heights itself, not read a highlighted label off the chart.
"""

from __future__ import annotations

import io

from PIL import Image

from .chart_problems import ChartProblem


def render_chart(problem: ChartProblem) -> Image.Image:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(range(len(problem.domain.pool)), problem.heights, color="#4472C4")
    ax.set_xticks(range(len(problem.domain.pool)))
    ax.set_xticklabels(problem.domain.pool, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(problem.domain.metric, fontsize=8)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")
