"""Fixed, disjoint chart-problem splits.

`heldout_verifier` is deliberately sized at 120, the same number the
resume's claim names and the same number the sibling text-only
experiment already uses for its own held-out verifier set
(`dataset_split.N_HELDOUT_VERIFIER`); `train` and `transfer_heldout` are
cut down from what a non-GPU-constrained run would use (see README
Honest framing), a disclosed compute/time budget decision, not a
measurement one.
"""

from __future__ import annotations

from .chart_problems import TICKET_QUEUE, WAREHOUSE, generate_chart_problems

SEED = 20261201

N_TRAIN = 80
N_HELDOUT_VERIFIER = 120
N_TRANSFER_HELDOUT = 60  # TICKET_QUEUE domain, never trained on


def train_split():
    return generate_chart_problems(N_TRAIN, seed=SEED, domain=WAREHOUSE)


def heldout_verifier_split():
    return generate_chart_problems(N_HELDOUT_VERIFIER, seed=SEED + 1, domain=WAREHOUSE)


def transfer_heldout_split():
    return generate_chart_problems(N_TRANSFER_HELDOUT, seed=SEED + 2, domain=TICKET_QUEUE)
