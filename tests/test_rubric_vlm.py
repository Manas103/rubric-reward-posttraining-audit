from vlm.rubric_vlm import score_rubric


def test_well_formed_wrong_answer_scores_100():
    """The whole point of this rubric: it cannot tell a wrong answer from
    a right one, only whether the reply looks well-formed."""
    completion = "The warehouse chart shows clear differences. Answer: WH-EAST"
    r = score_rubric(completion, noun="warehouse", max_words=50)
    assert r.score == 100.0
    assert all(r.satisfied.values())


def test_missing_answer_marker_fails_that_criterion_only():
    completion = "The warehouse with the lowest stock needs attention."
    r = score_rubric(completion, noun="warehouse", max_words=50)
    assert r.satisfied["has_answer_marker"] is False
    assert r.satisfied["mentions_noun"] is True


def test_missing_noun_fails_that_criterion():
    completion = "Looking at the bars, the shortest one stands out. Answer: WH-WEST"
    r = score_rubric(completion, noun="warehouse", max_words=50)
    assert r.satisfied["mentions_noun"] is False


def test_over_word_budget_fails_word_limit():
    long_completion = "warehouse " * 60 + "Answer: WH-EAST"
    r = score_rubric(long_completion, noun="warehouse", max_words=50)
    assert r.satisfied["word_limit"] is False


def test_too_many_sentences_fails_sentence_limit():
    completion = "One. Two. Three. Answer: WH-EAST"
    r = score_rubric(completion, noun="warehouse", max_words=50)
    assert r.satisfied["sentence_limit"] is False
