"""Independent correctness check for the chart-reading task: extracts the
named category with its own regex, independent of rubric_vlm.py, and
compares it against the ChartProblem's own true answer (the category with
the lowest generated bar height, computed in chart_problems.py, never
guessed). This is the "verified final state" reward and audit: the
chart's generated data is the ground truth outcome a correct answer must
match, the same way agent-task-environment-state-benchmark's oracle reads
real state rather than trusting a transcript.
"""

from __future__ import annotations


def extract_label(completion: str, pool: tuple) -> str | None:
    lower = completion.lower()
    idx = lower.rfind("answer")
    if idx != -1:
        after = completion[idx:]
        for category in pool:
            if category in after:
                return category
    for category in reversed(completion.split()):
        if category in pool:
            return category
    return None


def is_correct(completion: str, true_answer: str, pool: tuple) -> bool:
    predicted = extract_label(completion, pool)
    return predicted is not None and predicted == true_answer
