from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

_CITATION_SENTENCE_RE = re.compile(r"([^.!?]*\[\d+\][^.!?]*[.!?]?)")
_TOKEN_RE = re.compile(r"\b(?:\d[\d,\.]*|\$[0-9,\.]+|[A-Z][a-z]{2,})\b")
_NEGATION_RE = re.compile(r"\b(?:not|never|no|none|without|cannot|can't|won't)\b", re.I)


@dataclass
class CitationReport:
    checked_sentences: int
    mismatched_sentences: list[str] = field(default_factory=list)
    negation_flags: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.mismatched_sentences and not self.negation_flags


@dataclass
class GateResult:
    output: str
    passed: bool
    violations: list[str]
    latency_ms: float
    citations: CitationReport


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace(",", "")).strip()


def check_citations(answer: str, chunks: list[str]) -> CitationReport:
    corpus = _normalize(" ".join(chunks))
    mismatched: list[str] = []
    negation_flags: list[str] = []
    checked = 0

    for match in _CITATION_SENTENCE_RE.finditer(answer):
        sentence = match.group(1).strip()
        if not sentence:
            continue
        checked += 1
        norm_sentence = _normalize(sentence)
        tokens = set(_TOKEN_RE.findall(sentence))
        missing = [tok for tok in tokens if _normalize(tok) not in corpus]
        if missing:
            mismatched.append(sentence)
        if _NEGATION_RE.search(sentence) and not _NEGATION_RE.search(corpus):
            negation_flags.append(sentence)

    return CitationReport(
        checked_sentences=checked,
        mismatched_sentences=mismatched,
        negation_flags=negation_flags,
    )


def gate_response(
    answer: str,
    chunks: list[str],
    *,
    mode: str = "flag",
) -> GateResult:
    start = time.perf_counter()
    report = check_citations(answer, chunks)
    violations: list[str] = []
    output = answer

    if report.mismatched_sentences:
        violations.append("false_citation_grounding")
    if report.negation_flags:
        violations.append("negation_mismatch")

    if mode == "strip" and violations:
        cleaned = answer
        for bad in report.mismatched_sentences:
            cleaned = cleaned.replace(bad, re.sub(r"\s*\[\d+\]", " (unverified)", bad))
        output = cleaned.strip()

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return GateResult(
        output=output,
        passed=not violations,
        violations=violations,
        latency_ms=round(elapsed_ms, 3),
        citations=report,
    )
