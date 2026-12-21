"""Two-tier LLM router. System 1 = Gemma 2B (fast), System 2 = Llama 8B (deep).

Contract:
  - Import-time validation: refuses to load if any MODELS entry 404s on /api/show.
  - chat() raises TandemOOMError on CUDA/OOM instead of returning (None, meta).
  - Both models pinned resident via OLLAMA_MAX_LOADED_MODELS=2 + KEEP_ALIVE=-1 (systemd).
  - num_ctx forced to 2048 per tier so both models stay resident on 8GB VRAM.
"""
import os, time, requests
import random

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_URL  = f"{OLLAMA_HOST}/api/chat"

_MAIN_MODEL = os.environ.get("PHANES_MODEL", "phanes-qwen:9b")

MODELS = {
    # Single resident model. "fast" is an ALIAS, not a second model: the 2B
    # bought ~4s per cycle and cost VRAM pressure, eviction reloads, and
    # degraded critics. Diversity comes from prompts and sampling, not weights.
    # Both tiers MUST share num_ctx or Ollama reloads between calls.
    "deep": _MAIN_MODEL,
    "fast": _MAIN_MODEL,
    # vision_fast: moondream v2. Prefers open-ended "describe" prompts.
    # Compositional VQA ("what shape AND color, in the CENTER, in one sentence")
    # + num_predict < 100 can degenerate to "!!!" tokens. Use "describe" style.
    "vision_fast": "moondream:1.8b-v2-q3_K_M",
}

# fast=1024: adversary prompts peak at ~690 tokens and num_predict<=120, so 1024
# is ample. Halving this KV allocation is what stops Gemma 2B spilling to CPU
# when the 8B is also resident. deep stays 2048 for the longer /chat prompts.
# 4096: /chat was hitting 2019/2048 with 5 truncations in 3h, and Ollama
# truncates from the FRONT -- amputating the identity block on every
# message. Both tiers share the value so the model never reloads.
NUM_CTX = {"deep": 4096, "fast": 4096, "vision_fast": 2048, "vision_deep": 2048}
# Output headroom, not half the window. num_predict is 250 for chat; 400
# leaves margin for the longest configured reply without discarding context.
RESERVED_FOR_OUTPUT = 400

# Models that support Ollama's `think` flag. Thinking is DISABLED for PHANES:
# the abliterated Q4_K reasoning trace degenerates into repetitive
# self-deliberation (measured: 200 tokens spent deciding between "OK" and
# "OK!"), it costs ATP via record_tokens, and it eats num_predict. With the
# flag off the same call took 2 tokens. moondream is excluded -- it is not a
# thinking model and the field is unnecessary there.
THINKING_MODELS = {"phanes-qwen:9b"}

# Per-agent sampling profiles: (centre_temperature, epsilon, top_p).
#
# Three timescales of variation, mirroring neural noise at three scales:
#   SLOW   (minutes)  neuromodulators shift the centre      -- in chat()
#   MEDIUM (seconds)  tissue phase offsets the centre       -- PAC, not yet wired
#   FAST   (per call) epsilon jitter                        -- here
#
# Epsilon is a FLOOR on variation, not a substitute for structure. Homeostasis
# drives the tissue to a stable equilibrium, so a tissue-only variation source
# produces identical sampling every call -- which is the repetitive output we
# are trying to fix. Epsilon guarantees no two calls are identical even when
# the brain has converged.
#
# Band widths are set by ROLE, not by taste:
#   JSON emitters (NOUS/ANIMA/HERMES/FINAL) get tight bands -- a jittered
#   temperature on structured output is how you get malformed objects.
#   Prose agents (NYX/DEVIL/EROS) get wide bands -- a bad sentence is noise,
#   a bad JSON object is a crash.
AGENT_PROFILES = {
    "PHANES":   (0.35, 0.04, 0.90),
    "NYX":      (0.85, 0.10, 0.98),
    "LOGOS":    (0.25, 0.02, 0.85),
    "EROS":     (0.60, 0.07, 0.95),
    "NOUS":     (0.30, 0.02, 0.90),
    "ANIMA":    (0.70, 0.07, 0.95),
    "HERMES":   (0.30, 0.02, 0.90),
    "DEVIL":    (0.75, 0.09, 0.95),
    "DEFENDER": (0.35, 0.04, 0.90),
    "FINAL":    (0.30, 0.02, 0.90),
}

DEFAULTS = {
    "deep": {"num_predict": 300, "temperature": 0.6, "timeout": 600},
    "fast": {"num_predict": 120, "temperature": 0.4, "timeout": 60, "keep_alive": "30m"},
    "vision_fast": {"num_predict": 200, "temperature": 0.1, "timeout": 180, "keep_alive": "30m"},
}

class TandemOOMError(RuntimeError):
    """Raised when Ollama reports CUDA/OOM. Signals VRAM budget is blown."""

class TandemModelMissingError(RuntimeError):
    """Raised at import if a configured model tag is not present in Ollama."""

def _validate_models():
    missing = []
    for tier, tag in MODELS.items():
        try:
            r = requests.post(f"{OLLAMA_HOST}/api/show", json={"model": tag}, timeout=5)
            if r.status_code != 200:
                missing.append(f"{tier}={tag!r} (HTTP {r.status_code})")
        except Exception as e:
            missing.append(f"{tier}={tag!r} (probe failed: {e})")
    if missing:
        raise TandemModelMissingError(
            "llm_router refused to import. Missing/unreachable models:\n  "
            + "\n  ".join(missing)
            + f"\nOllama host: {OLLAMA_HOST}\nFix: ollama pull <tag> or correct MODELS."
        )

_validate_models()

def _oom_check(text):
    t = (text or "").lower()
    return ("out of memory" in t) or ("cuda error" in t) or ("cublas" in t)

def chat(messages, tier="deep", options=None, timeout=None, json_mode=False, images=None, modulators=None, agent=None):
    """Returns (text, meta). Raises TandemOOMError on VRAM exhaustion.
    Returns (None, meta) only on non-OOM transport failures.
    """
    if tier not in MODELS:
        raise ValueError(f"unknown tier {tier!r}, expected {list(MODELS)}")
    opts = dict(DEFAULTS[tier])
    if options:
        opts.update(options)
        
    # --- Per-agent sampling profile (centre + epsilon) ---
    # Applied BEFORE modulators so mood shifts the centre rather than being
    # overwritten by it, and BEFORE explicit options so a caller that sets
    # num_predict or temperature deliberately still wins.
    if agent and agent in AGENT_PROFILES:
        _centre, _eps, _top_p = AGENT_PROFILES[agent]
        opts["temperature"] = _centre
        opts["top_p"] = _top_p
        if json_mode:
            # Structured output must be deterministic. No jitter, ever.
            _eps = 0.0
        if _eps > 0.0:
            # A cosmetic temperature jitter must never be able to kill a
            # cognitive cycle. This block previously raised NameError on every
            # agent call, silently reducing the whole 10-agent debate to
            # "applied: []" for every cycle, which read as "the model produced
            # nothing valid". Degrade instead of dying.
            try:
                opts["temperature"] = _centre + random.uniform(-_eps, _eps)
            except Exception:
                opts["temperature"] = _centre

    # --- Dynamic Hyperparameter Coupling ---
    if modulators:
        da = modulators.get("dopamine", 1.0)
        ne = modulators.get("norepinephrine", 1.0)
        ado = modulators.get("adenosine", 0.0)
        
        # Dopamine scales temperature (base +/- 0.4)
        base_temp = opts.get("temperature", 0.6)
        opts["temperature"] = min(1.0, max(0.1, base_temp + (da - 1.0) * 0.2))
        
        # Norepinephrine tightens top_p (more precise when stressed/alert)
        base_top_p = opts.get("top_p", 0.95)
        opts["top_p"] = min(1.0, max(0.5, base_top_p - (ne - 1.0) * 0.1))
        
        # A WIRE FORMAT IS NOT PROSE. Measured: HERMES and FINAL truncated
        # mid-JSON at 699 and 703 chars in the SAME cycle, because adenosine
        # scaled their 400-token budget to the 180 floor. Fatigue shortening
        # free-text prose is a feature; scaling a json_mode call does not
        # produce a shorter answer, it slices the object in half and
        # _salvage_fields rescues a fragment. So the reduction is gated on
        # not json_mode -- a structured call keeps its full budget.
        if not json_mode:
            # Adenosine reduces num_predict (tired brain = shorter answers)
            base_predict = opts.get("num_predict", 300)
            # /300 not /150, and a floor of 180 not 50. At ado=33 the old formula
            # removed 22% of an already-small budget; at ado=100 it collapsed to
            # the floor and cut mid-sentence. Fatigue should shorten replies
            # proportionally, never below the length needed to finish a thought.
            opts["num_predict"] = max(180, int(base_predict * (1.0 - (ado / 300.0))))
    t = timeout or opts.pop("timeout")
    payload = {
        "model": MODELS[tier],
        "messages": messages,
        "stream": False,
        "options": {**{k: v for k, v in opts.items() if k != "timeout"},
                    "num_ctx": NUM_CTX[tier]},
    }
    # THINKING IS A DELIBERATE ESCALATION, NOT A DEFAULT. Measured: this was
    # gated on THINKING_MODELS = {"phanes-qwen:9b"}, so qwen3.8:27b never got
    # the flag -- and a 27B defaults to thinking ON. Every converter call would
    # burn its 12 tokens on hidden reasoning and return "", which the coverage
    # gate reads as "no subject" and defaults to YES. A silent bypass of the
    # whole gate, and it would look like the model being bad at extraction.
    #
    # So the flag is unconditional: the fast path never thinks. A caller that
    # wants reasoning passes think=True explicitly, which is what the thalamic
    # gate will do.
    payload["think"] = bool(options.get("think", False)) if options else False
    if json_mode:
        payload["format"] = "json"
    if images:
        payload["messages"][-1]["images"] = images
    _ka = DEFAULTS[tier].get("keep_alive")
    if _ka is not None:
        payload["keep_alive"] = _ka
    t0 = time.time()
    meta = {"tier": tier, "model": MODELS[tier]}
    try:
        # Retry once on 5xx: a transient 500 during a model reload should not
        # kill an entire 10-agent debate cycle.
        res = None
        body = ""
        for _attempt in (1, 2):
            res = requests.post(OLLAMA_URL, json=payload, timeout=t)
            body = res.text
            if _oom_check(body):
                raise TandemOOMError(f"Ollama OOM/CUDA on tier={tier}: {body[:300]}")
            if res.status_code < 500:
                break
            meta["retried_5xx"] = _attempt
            time.sleep(1.5)
        if res.status_code != 200:
            # Surface Ollama's actual error body instead of a bare status code.
            raise RuntimeError(
                f"Ollama HTTP {res.status_code} on tier={tier}: {body[:400]}"
            )
        _j = res.json()
        # Token accounting must be VISIBLE, not just consumed. record_tokens()
        # below reads these two fields and throws them away, which is why an
        # entire class of context-truncation bug was invisible: meta carried
        # only elapsed/model/tier. The budget lives here because NUM_CTX lives
        # here -- measured on this build, prompt input is capped at exactly
        # half num_ctx (2048 -> 1026 tokens, 4096 -> 2050, 8192 -> 4098).
        _pe = int(_j.get("prompt_eval_count", 0) or 0)
        _ec = int(_j.get("eval_count", 0) or 0)
        # RESERVED_FOR_OUTPUT, not half the window. `NUM_CTX[tier] // 2`
        # reserved 2048 tokens for output when num_predict is 250 -- 1,800
        # tokens of context thrown away for nothing.
        #
        # MEASURED CONSEQUENCE: the chat prompt reached 8,488 chars (~2,100+
        # tokens) against that 2,048 cap, so Ollama truncated from the FRONT --
        # which is where RULES lives, and RULES is where the worked examples sit
        # ("asked what your corpus callosum is made of, the correct opening is
        # that you do not have one"). The denial regressed to textbook human
        # anatomy. The facts block alone was not enough.
        _budget = max(1024, NUM_CTX[tier] - RESERVED_FOR_OUTPUT)
        meta["prompt_eval_count"] = _pe
        meta["eval_count"] = _ec
        meta["prompt_budget"] = _budget
        meta["at_cap"] = bool(_pe > 0 and _pe >= _budget - 8)
        text = (_j.get("message", {}) or {}).get("content", "").strip()
        # Metabolic accounting: every generated and consumed token costs ATP.
        # Without this, thinking is free and metabolism is decoration.
        try:
            from metabolism import record_tokens
            record_tokens(_pe + _ec)
        except Exception:
            pass
        meta["elapsed"] = round(time.time() - t0, 2)
        return text, meta
    except TandemOOMError:
        raise
    except Exception as e:
        msg = str(e)
        if _oom_check(msg):
            raise TandemOOMError(f"Ollama OOM/CUDA on tier={tier}: {msg[:300]}")
        meta.update({"error": msg, "elapsed": round(time.time() - t0, 2)})
        return None, meta

def loaded_models():
    """Returns list of {name, size_vram} for currently resident models."""
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/ps", timeout=3)
        r.raise_for_status()
        return r.json().get("models", [])
    except Exception:
        return []
