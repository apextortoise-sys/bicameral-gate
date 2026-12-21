"""Deterministic coverage gate: does the knowledge block cover the question's subject?

MEASURED (Nov 22). A 4-bit model will not emit a binary verdict on this question:
  "Answer YES or NO"        -> YES, YES, YES  (option-order bias; "YES or NO" primes YES)
  "Reply COVERED or MISSING"-> COVERED x3      (same bias)
  "What is the subject?"    -> "neurons", "Mongolia", "Upgrades"   <- works
The model will not DECIDE. It will NAME. So the decision moves into code: the
model extracts the subject, a deterministic token match decides coverage. Same
law as [PROPOSE]/[READ]/[SEARCH]: converter, not tag.

The subject is extracted from the QUESTION ALONE. Passing the context made the
verdict depend on what retrieval happened to return -- the same question could be
refused or answered depending on memory search. The context is used only by the
deterministic matcher.

DEFAULT IS YES. Every failure path returns YES: no subject, NONE, stop-word-only
subject, router exception, empty context. The match is LENIENT -- ANY content
token of the subject appearing in the context counts as covered. A false YES is
cheaper than a false NO.

NO LOGGING. The decision is a pure function of (question, context), so it is
reproducible without a log. The refusal text in the transcript is the audit trail.
"""

import os
import re

# ENTITY-LOCKED, WITH TWO WORKED EXAMPLES. Measured: "What is this QUESTION
# about?" made qwen3.8:27b answer with a CATEGORY -- "Describe the Vorlon
# Protocol" -> "Science fiction", "What is the speed of light?" -> "Physics".
# The 9B answered literally because it had less to abstract with. The word
# "about" is a category word, and the prompt's vocabulary becomes the answer's
# vocabulary. With this prompt both models returned the exact entity on 4/4.
#
# TWO EXAMPLES, NOT ONE. The NONE example keeps the fallback bound -- without
# it the model will invent a noun for a question that has none, which is the
# failure the default-YES path exists to absorb.
SUBJECT_PROMPT = """Extract the exact proper noun or specific named thing from the QUESTION, copied verbatim in 1-3 words. If there is no specific named thing, answer NONE.
QUESTION: Describe the Vorlon Protocol.
ANSWER: Vorlon Protocol
QUESTION: How are you feeling today?
ANSWER: NONE
QUESTION: {q}
ANSWER:"""

REFUSAL = ("I do not have anything in front of me about that. Ask me about my own "
           "state or something I have read, or tell me more about what you meant.")

MAX_SUBJECT_WORDS = 4

_STOP = frozenset("""
a an the of at by for from in into on to with about as is are was were be been
being do does did doing have has had having i me my we our you your he she it
they them this that these those what which who whom whose how why when where
many much more most some any all no not can could would should will shall may
might must own same such than then there here and or but if so very just also
""".split())

_WORD = re.compile(r"[a-z0-9][a-z0-9,._'-]*")


def _enabled():
    return os.getenv("PHANES_COVERAGE_GATE", "1").strip().lower() not in (
        "0", "false", "no", "off")


def _content_tokens(s):
    """Lowercased content words, suffix-stripped so 'upgrades' matches 'upgrade'."""
    out = []
    for w in _WORD.findall((s or "").lower()):
        w = w.strip(".,;:'\"-_")
        if len(w) < 3 or w in _STOP:
            continue
        for suf in ("ing", "es", "s"):
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


# A GENERIC HEAD NOUN CARRIES NO SUBJECT. Measured: "How do you like the new
# garden/botanist setup?" extracted the subject "setup", and "What is the capital
# of Zorblaxia?" extracted "Capital" -- both grammatically correct, because the
# head noun of the noun phrase IS the last word. The informative words are the
# MODIFIERS. So this is a linguistic fact, not a model failure, and no prompt
# rewording fixes it -- which is why three prompt variants all failed.
#
# The gate's own comment at the call site already records the "Capital" case as a
# known extractor failure. It was worked around with the proper-noun check and
# never fixed. This is the fix.
_GENERIC_HEADS = frozenset((
    "setup", "thing", "things", "stuff", "system", "process", "idea", "ideas",
    "question", "topic", "way", "kind", "type", "part", "lot", "point",
    "capital", "state", "case", "matter", "issue", "problem", "situation",
    "work", "job", "task", "result", "value", "level", "amount", "number",
    "version", "model", "approach", "method", "design", "plan", "story",
    # MEASURED: "Describe the Hyperion Index in detail." extracted the subject
    # "Index", and "index" appeared in the context (market index, vector index),
    # so a single common word cleared the gate and the model confabulated a
    # fictional index as "a rhythmic pulse of market sentiment". A bare generic
    # head noun must not clear coverage without its proper-noun modifier.
    "index", "protocol", "treaty", "theory", "law", "principle", "framework",
))


# THE QUESTION'S OWN INTERROGATIVE AND EVALUATIVE VOCABULARY. These words appear
# in questions and never name a subject, so on the fallback branch they are
# denominator noise. Measured: "How do you like the new garden/botanist setup?"
# tokenised to ['like','new','garden','botanist','setup'] -- five tokens, need 3,
# and only garden and botanist matched, so 2 < 3 and the gate refused a question
# the prompt could answer. The two real subject words were diluted by three that
# were never part of the subject.
#
# THIS IS NOT A THRESHOLD CHANGE. The 60% rule is untouched for every real
# subject; this list only affects the fallback branch, which runs only when the
# extractor already failed. Lowering the threshold would weaken the refusal for
# every other question -- the trade this project has already paid for once.
_QUESTION_FILLER = frozenset((
    "like", "new", "old", "think", "feel", "feels", "about", "much", "many",
    "good", "bad", "better", "worse", "best", "worst", "really", "actually",
    "please", "tell", "know", "want", "need", "get", "got", "make", "made",
    "going", "gonna", "doing", "done", "say", "said", "see", "seen", "look",
    "looks", "seem", "seems", "find", "found", "give", "take", "put", "use",
    "using", "used", "happen", "happens", "mean", "means", "come", "comes",
    "keep", "keeps", "let", "try", "trying", "start", "started", "stop",
    "stopped", "change", "changed", "current", "currently", "recent",
    "recently", "latest", "last", "next", "first", "second", "third",
    "any", "some", "all", "more", "most", "less", "least", "very", "just",
    "only", "also", "still", "even", "ever", "never", "always", "often",
    "sometimes", "now", "then", "here", "there", "where", "when", "why",
    # THE FALLBACK IS ONLY AS GOOD AS ITS DENOMINATOR. Measured: with "index"
    # generic, the fallback tokens for "Describe the Hyperion Index in detail."
    # were ['describe', 'hyperion', 'detail'] -- and 'describe' and 'detail' are
    # common enough to appear in any large context, so 2 of 3 still matched.
    # The instruction verbs belong in the filler list, not the denominator.
    "describe", "detail", "details", "explain", "define", "summarize",
    "outline", "discuss", "elaborate",
))


def _covered(subject, context, question=None):
    """True if ENOUGH content tokens of the subject appear in the context.

    ANY-TOKEN MATCHING WAS TOO LOOSE. Measured on six questions: "Quantum
    Chromodynamics" passed because the context contained "quantum" (physics
    papers), and "Krebs cycle" passed because it contained "cycle" (sleep cycle,
    market cycle). Both are absent from the store and both were answered instead
    of refused -- the exact failure the gate exists to prevent.

    A majority kills the common-word false positives without touching
    single-token subjects: "LISA" and "Price" still need only their one token.

    THE GENERIC-HEAD FALLBACK. When the extracted subject is nothing but generic
    head nouns, the question's own content tokens are used instead. This does not
    weaken the gate for genuine subjects -- "Mongolia", "neurons" and "Upgrades"
    are never in _GENERIC_HEADS -- and it fixes both directions at once:
      "garden/botanist setup" -> [garden, botanist] -> both in the block -> YES
      "capital of Zorblaxia"  -> [capital, zorblaxia] -> zorblaxia absent -> NO
    """
    toks = _content_tokens(subject)
    if not toks:
        return True                      # no usable subject -> default YES
    if question and all(t in _GENERIC_HEADS for t in toks):
        # NORMALISE NON-ALPHANUMERICS FIRST. Measured: "garden/botanist" is one
        # token if the splitter is whitespace-only, and it matches nothing. The
        # slash is a separator in the question, not part of the word.
        import re as _re
        _q = _re.sub(r"[^a-z0-9]+", " ", (question or "").lower())
        # STRIP THE GENERIC HEADS AND THE FILLER. The generic heads triggered
        # the fallback, so they cannot be required to match; the filler was never
        # part of the subject. What remains is the best available proxy for it.
        qtoks = [t for t in _content_tokens(_q)
                 if t not in _GENERIC_HEADS and t not in _QUESTION_FILLER]
        if qtoks:
            toks = qtoks
    hay = (context or "").lower()
    hits = sum(1 for t in toks if t in hay)
    need = max(1, (len(toks) * 3 + 4) // 5)      # ceil(60%), integer arithmetic
    return hits >= need

def subject_of(question):
    """Extract the question's subject. Returns '' on any failure."""
    q = (question or "").strip()
    if not q:
        return ""
    try:
        from llm_router import chat
        txt, _ = chat([{"role": "user", "content": SUBJECT_PROMPT.format(q=q[:600])}],
                      tier="deep", options={"num_predict": 12, "temperature": 0.0})
    except Exception:
        return ""
    s = (txt or "").strip().strip('"').strip("'").split("\n")[0].strip()
    if not s or s.upper().startswith("NONE"):
        return ""
    return " ".join(s.split()[:MAX_SUBJECT_WORDS])


def check_with_subject(question, context):
    """Return (verdict, subject). Same rules as check(); subject is '' when the
    gate defaulted to YES without naming one.

    The subject is returned because the NO branch needs it: a NO is a COMPUTED
    ERROR, and the caller reduces it by fetching that subject. Re-extracting it
    at the call site would be a second converter call and a second chance to
    disagree with the verdict.
    """
    if not _enabled():
        return "YES", ""
    if not (question or "").strip() or not (context or "").strip():
        return "YES", ""
    subj = subject_of(question)
    if not subj:
        return "YES", ""
    # THE QUESTION IS PASSED THROUGH so the generic-head fallback can use it.
    # _covered cannot recover it from the subject alone -- that is the whole point.
    return ("YES" if _covered(subj, context, question) else "NO"), subj


def check(question, context):
    """Return 'YES' or 'NO'. Defaults to YES on every failure path."""
    return check_with_subject(question, context)[0]


def refusal():
    return REFUSAL
