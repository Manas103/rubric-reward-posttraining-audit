from vlm.chart_problems import WAREHOUSE
from vlm.verifier_vlm import extract_label, is_correct


def test_extracts_label_from_answer_line():
    completion = "The chart shows WH-WEST has less stock than WH-EAST. Answer: WH-EAST"
    assert extract_label(completion, WAREHOUSE.pool) == "WH-EAST"


def test_fluent_but_wrong_is_not_correct():
    """The rubric would score this reply well (it is well-formed); the
    verifier must still mark it wrong, the same cross-check the sibling's
    test_verifier.py runs for the arithmetic task."""
    completion = "The warehouse chart clearly shows the pattern. Answer: WH-NORTH"
    assert is_correct(completion, true_answer="WH-WEST", pool=WAREHOUSE.pool) is False


def test_correct_answer_is_correct():
    completion = "Looking at the warehouse bars. Answer: WH-CENTRAL"
    assert is_correct(completion, true_answer="WH-CENTRAL", pool=WAREHOUSE.pool) is True


def test_no_recognizable_label_returns_none():
    assert extract_label("I am not sure which one.", WAREHOUSE.pool) is None


def test_verifier_does_not_import_rubric():
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src" / "vlm" / "verifier_vlm.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    imported = {n.name for node in ast.walk(tree) if isinstance(node, ast.Import) for n in node.names}
    imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert "rubric_vlm" not in imported
    assert "vlm.rubric_vlm" not in imported
