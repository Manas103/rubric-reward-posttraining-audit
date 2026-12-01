from vlm.chart_problems import TICKET_QUEUE, WAREHOUSE, generate_chart_problems, make_question


def test_each_problem_has_a_unique_minimum_answer():
    for domain in (WAREHOUSE, TICKET_QUEUE):
        problems = generate_chart_problems(50, seed=1, domain=domain)
        for p in problems:
            assert p.answer == domain.pool[p.heights.index(min(p.heights))]
            ordered = sorted(p.heights)
            assert 0.08 <= ordered[1] - ordered[0] <= 0.30


def test_generation_is_deterministic_for_a_fixed_seed():
    a = generate_chart_problems(10, seed=5, domain=WAREHOUSE)
    b = generate_chart_problems(10, seed=5, domain=WAREHOUSE)
    assert [p.heights for p in a] == [p.heights for p in b]
    assert [p.answer for p in a] == [p.answer for p in b]


def test_domains_do_not_share_category_labels():
    assert set(WAREHOUSE.pool).isdisjoint(set(TICKET_QUEUE.pool))


def test_make_question_mentions_noun_and_answer_format():
    p = generate_chart_problems(1, seed=2, domain=WAREHOUSE)[0]
    q = make_question(p, max_words=50)
    assert p.noun in q
    assert "Answer:" in q
