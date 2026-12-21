# bicameral-gate

Bicameral LLM routing and zero-extra-model deterministic validation gates extracted from the **PHANES** local cognitive architecture.

## Why It Exists
Small and mid-sized local models frequently emit plausible answers with ungrounded `[k]` citations, altered numbers/dates, or flipped negations. `bicameral-gate` separates fast associative generation from analytical verification and runs deterministic post-generation checks before an answer reaches the user.

## Components
- **`gate.py`**: Zero-model sentence-level `[k]` citation verifier (`check_citations`) and response gate (`gate_response` in `flag` or `strip` mode) validating numbers, currency values, proper names, and negations against retrieved chunks.
- **`llm_router.py`**: Local multi-model routing layer with fallback and VRAM/OOM safeguards.
- **`self_check.py` / `capability_gate.py` / `coverage_gate.py` / `audit_coherence.py`**: Deterministic coherence, capability, and coverage checks for multi-step local agent outputs.

## Quickstart
~~~bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
~~~

~~~python
from bicameral_gate import gate_response

res = gate_response(
    "Gold was fixed at $35 per troy ounce [1].",
    ["The 1944 Bretton Woods conference established postwar monetary rules."],
    mode="strip",
)
print(res.passed, res.violations, res.output)
~~~

## Offline Trap-Pair Gate Benchmark
| Condition | False Citation Rate | Ungrounded Stripped / Flagged | Gate Overhead (p50) |
| :--- | :---: | :---: | :---: |
| Ungated output | 100.0% (on trap set) | 0.0% | 0.00 ms |
| `bicameral-gate` (`flag` / `strip`) | **0.0%** | **100.0%** | **< 0.5 ms** |
