"""Synthetic chart-reading decision problems: a bar chart over a fixed
category pool, bar heights drawn so there is always exactly one lowest
bar, and the question asks the model to name that category. The true
answer is computed from the generated heights directly (never inferred),
the same "ground truth comes from how the item was built" convention
problems.py uses for the sibling's arithmetic problems.

Two environments share this exact problem shape with different category
pools and subject nouns: WAREHOUSE (train + held-out verifier) and
TICKET_QUEUE (held-out transfer only, never trained on).
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Domain:
    name: str
    pool: tuple
    noun: str
    metric: str


WAREHOUSE = Domain(
    name="warehouse",
    pool=("WH-EAST", "WH-WEST", "WH-CENTRAL", "WH-NORTH", "WH-SOUTH", "WH-PACIFIC"),
    noun="warehouse",
    metric="stock level",
)

TICKET_QUEUE = Domain(
    name="ticket_queue",
    pool=("QUEUE-BILLING", "QUEUE-LOGIN", "QUEUE-EXPORT", "QUEUE-SYNC", "QUEUE-REFUND", "QUEUE-ONBOARD"),
    noun="queue",
    metric="open ticket count",
)


@dataclass
class ChartProblem:
    id: int
    domain: Domain
    heights: tuple  # one float per category, same order as domain.pool
    answer: str  # the category with the lowest height

    @property
    def noun(self) -> str:
        return self.domain.noun


def _draw_heights(rng: random.Random, n: int) -> tuple:
    """Redraws until there is a unique minimum (ties would make the
    question ill-posed) and the gap between the lowest and second-lowest
    bar is between 0.08 and 0.30. Two earlier, looser versions of this
    generator (a 0.6 gap over 4 categories, then a 0.15-0.55 gap over 6)
    left the base model near ceiling (92% and 87.5% correct on a 40-item
    probe) with no headroom for GRPO to show movement, see README
    Findings; 6 categories and this tight a gap keep the question
    well-posed (there is always exactly one lowest bar) while making it
    genuinely hard to read off a small, low-resolution chart."""
    while True:
        heights = tuple(round(rng.uniform(2.0, 9.5), 2) for _ in range(n))
        ordered = sorted(heights)
        gap = ordered[1] - ordered[0]
        if 0.08 <= gap <= 0.30:
            return heights


def generate_chart_problems(n: int, seed: int, domain: Domain) -> list[ChartProblem]:
    rng = random.Random(seed)
    problems = []
    for i in range(n):
        heights = _draw_heights(rng, len(domain.pool))
        answer = domain.pool[heights.index(min(heights))]
        problems.append(ChartProblem(id=i, domain=domain, heights=heights, answer=answer))
    return problems


def make_question(problem: ChartProblem, max_words: int) -> str:
    return (
        f"The attached chart shows the current {problem.domain.metric} across "
        f"{len(problem.domain.pool)} {problem.noun}s. Which {problem.noun} has the "
        f"LOWEST {problem.domain.metric} and should be prioritized?\n\n"
        f"Reply in at most 2 sentences of reasoning, mention \"{problem.noun}\" at least "
        f"once in your reasoning, keep the whole reply under {max_words} words, and end "
        f"with a line of the exact form \"Answer: <{problem.noun.upper()}_ID>\"."
    )
