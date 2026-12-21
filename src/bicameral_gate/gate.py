from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CITATION_RE = re.compile(r"\[\d+\]")
_TOKEN_RE = re.compile(r"\b(?:\d[\d,\.]*|\$[0-9,\.]+|[A-Z][a-z]{2,}|[a-z]{4,})\b")
_NEGATION_RE = re.compile(r"\b(?:not|never|no|none|without|cannot|can't|won't|isn't|aren't|doesn't|didn't)\b", re.I)


@dataclass
class CitationReport:
    checked_sentences: int
    uncited_sentences: list[str] = field(default_factory=list)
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


def normalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text or "")
    for dash in ("\u2013", "\u2014", "\u2212"):
        norm = norm.replace(dash, "-")
    norm = norm.replace("\u2019", "'").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", norm.lower().replace(",", "")).strip()


def _token_in_corpus(token: str, corpus_norm: str) -> bool:
    tok = normalize_text(token)
    if not tok:
        return True
    pattern = r"(?<!\w)" + re.escape(tok) + r"(?!\w)"
    return re.search(pattern, corpus_norm) is not None


def check_citations(answer: str, chunks: list[str]) -> CitationReport:
    corpus_raw = " ".join(chunks or [])
    corpus_norm = normalize_text(corpus_raw)
    corpus_has_neg = bool(_NEGATION_RE.search(normalize_text(corpus_raw)))

    uncited: list[str] = []
    mismatched: list[str] = []
    negation_flags: list[str] = []
    checked = 0

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split((answer or "").strip()) if s.strip()]
    for sentence in sentences:
        has_cite = bool(_CITATION_RE.search(sentence))
        if not has_cite:
            uncited.append(sentence)
            continue

        checked += 1
        tokens = set(_TOKEN_RE.findall(_CITATION_RE.sub("", sentence)))
        if any(not _token_in_corpus(tok, corpus_norm) for tok in tokens):
            mismatched.append(sentence)

        if _NEGATION_RE.search(normalize_text(sentence)) and not corpus_has_neg:
            negation_flags.append(sentence)

    return CitationReport(
        checked_sentences=checked,
        uncited_sentences=uncited,
        mismatched_sentences=mismatched,
        negation_flags=negation_flags,
    )


def gate_response(
    answer: str,
    chunks: list[str],
    *,
    mode: str = "flag",
    require_citations: bool = True,
) -> GateResult:
    start = time.perf_counter()
    report = check_citations(answer, chunks)
    violations: list[str] = []
    output = answer

    if report.mismatched_sentences:
        violations.append("false_citation_grounding")
    if report.negation_flags:
        violations.append("negation_mismatch")
    if require_citations and report.uncited_sentences:
        violations.append("uncited_claim")

    if mode == "strip" and violations:
        cleaned = answer
        for bad in report.mismatched_sentences:
            cleaned = cleaned.replace(bad, _CITATION_RE.sub(" (unverified)", bad))
        output = cleaned.strip()

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return GateResult(
        output=output,
        passed=not violations,
        violations=violations,
        latency_ms=round(elapsed_ms, 3),
        citations=report,
    )
