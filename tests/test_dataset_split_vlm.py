from vlm.chart_problems import TICKET_QUEUE, WAREHOUSE
from vlm.dataset_split_vlm import (
    N_HELDOUT_VERIFIER,
    N_TRAIN,
    N_TRANSFER_HELDOUT,
    heldout_verifier_split,
    train_split,
    transfer_heldout_split,
)


def test_split_sizes_match_the_constants():
    assert len(train_split()) == N_TRAIN == 80
    assert len(heldout_verifier_split()) == N_HELDOUT_VERIFIER == 120
    assert len(transfer_heldout_split()) == N_TRANSFER_HELDOUT == 60


def test_train_and_heldout_verifier_share_the_warehouse_domain():
    assert all(p.domain is WAREHOUSE for p in train_split())
    assert all(p.domain is WAREHOUSE for p in heldout_verifier_split())


def test_transfer_split_uses_a_disjoint_domain_never_trained_on():
    assert all(p.domain is TICKET_QUEUE for p in transfer_heldout_split())


def test_train_and_heldout_verifier_are_disjoint_problem_sets():
    train_ids = {(p.id, p.heights) for p in train_split()}
    heldout_ids = {(p.id, p.heights) for p in heldout_verifier_split()}
    assert train_ids.isdisjoint(heldout_ids)
