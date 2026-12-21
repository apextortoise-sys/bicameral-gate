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
    assert "(unverified)" in res.output
    assert check_citations("Gold was $35 [1].", ["Unrelated chunk."]).mismatched_sentences
