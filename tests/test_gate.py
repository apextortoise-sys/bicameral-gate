import json
from pathlib import Path

from bicameral_gate import check_citations, gate_response

FIXTURE = Path(__file__).parent / "fixtures" / "trap_pairs.jsonl"


def test_trap_fixtures_offline() -> None:
    rows = [json.loads(line) for line in FIXTURE.read_text().splitlines() if line.strip()]
    for row in rows:
        res = gate_response(row["answer"], row["chunks"], mode="flag")
        assert res.passed is row["expect_pass"], f"Failed on {row['id']}: {res}"


def test_strip_mode_marks_ungrounded_citation() -> None:
    res = gate_response(
        "Gold was $35 [1].",
        ["Unrelated chunk."],
        mode="strip",
    )
    assert not res.passed
    assert "(from general knowledge, not from your documents)" in res.output
    assert check_citations("Gold was $35 [1].", ["Unrelated chunk."]).mismatched_sentences


def test_per_chunk_and_currency_normalization() -> None:
    chunks = ["The fee is 35 dollars.", "The deadline is 2027."]
    ok = gate_response("The fee is $35 [1].", chunks)
    assert ok.passed
    wrong_chunk = gate_response("The deadline is 2027 [1].", chunks)
    assert not wrong_chunk.passed
    assert "false_citation_grounding" in wrong_chunk.violations
