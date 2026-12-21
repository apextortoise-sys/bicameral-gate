"""Self-model coherence: does the reply agree with what the system knows about itself?

MEASURED: asked "How do you like your new functional inter-hemispheric coupling?",
the model answered "this vast bundle of 200 to 300 million axonal projections...
spanning the longitudinal fissure... the elegance of placental mammalian design".
He has 3,705 homotopic pairs and the callosum is at gain 0.0. Nothing in the
system compared the reply against the facts block, so nothing noticed.

TWO DETERMINISTIC CHECKS, no model judgement:

1. UNSOURCED NUMBERS. Every number in the reply should appear somewhere in the
   prompt (facts, memories, market, question). Measured precedent: asked for
   atp_req with the term absent, the model returned 0.0727 / 2.0 / 0.0 / 0.05
   across four runs, and SEVEN OF EIGHT wrong numerals appeared nowhere in the
   prompt. A number that appears nowhere was invented.

2. DENIED STRUCTURES. The facts block denies specific anatomical structures. If
   the reply names one of them WITHOUT a denial marker nearby, that is a
   contradiction the prompt failed to prevent.

LOGGING ONLY. A post-hoc check cannot change a reply already sent; it can only
make the failure visible -- which is the thing that has been missing. Every other
guard in this system is pre-emptive and therefore blind to what the model
actually produced.
"""
import re

# Structures the facts block denies.
_DENIED = ("corpus callosum", "callosal", "hippocampus", "hippocampal",
           "neocortex", "limbic system", "longitudinal fissure",
           "axonal projection", "commissural fiber", "white matter")

# Words that make a mention a DENIAL rather than an assertion.
_DENY_MARKERS = ("no ", "not ", "do not", "don't", "cannot", "can't", "lack",
                 "without", "absent", "never", "none", "isn't", "doesn't",
                 "have no", "possess no", "no direct")

_NUM_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")


def _numbers(text):
    out = set()
    t = text or ""
    for m in _NUM_RE.finditer(t):
        # SKIP COMPOUND TERMS. Measured: the reply "This lag-1 coupling is my
        # reality" produced unsourced_numbers [1.0] on a CORRECT answer, because
        # "1" is the second half of a hyphenated term, not a quantity. A
        # diagnostic that fires on good answers trains you to ignore it -- the
        # same failure as memories=27 and substrate=True: a check that reports a
        # value and cannot distinguish two states.
        if m.start() > 0 and t[m.start() - 1] == "-":
            continue
        try:
            out.add(float(m.group(0).replace(",", "")))
        except ValueError:
            pass
    return out


def unsourced_numbers(reply, context):
    """Numbers in the reply that appear nowhere in the context."""
    return sorted(n for n in _numbers(reply) if n not in _numbers(context))


def denied_structures(reply):
    """Denied structures named WITHOUT a denial marker nearby."""
    low = (reply or "").lower()
    hits = []
    for term in _DENIED:
        i = low.find(term)
        while i >= 0:
            window = low[max(0, i - 70):i + len(term) + 25]
            if not any(m in window for m in _DENY_MARKERS):
                hits.append(term)
                break
            i = low.find(term, i + 1)
    return hits


# PREDICATES THAT MUST NEVER BE BOUND TO "I". Each is a human structure or a
# claim about human consciousness. Measured twice: "I possess the vast white
# matter equivalent of a corpus callosum" (Wikipedia anatomy) and "my self-model
# is instantiated in my prefrontal cortex" (Metzinger's SMT). Both were verbatim
# quotations of [READ] chunks bound to the first person.
_HAS_NOT = (
    "prefrontal cortex", "white matter", "placental mammal",
    "longitudinal fissure", "axonal projection", "commissural fiber",
    "neocortex", "hippocampus", "limbic system", "corpus callosum",
    "amygdala", "phenomenal self-model", "first-person perspective",
    "ownership of my thoughts", "long-term unity of beliefs",
)

_FIRST_PERSON = (" i ", " i'm ", " i am ", " my ", " mine ", " me ")


def violations(reply):
    """Forbidden predicates bound to the first person. Empty list = clean."""
    low = " " + (reply or "").lower() + " "
    out = []
    for term in _HAS_NOT:
        i = low.find(term)
        while i >= 0:
            window = low[max(0, i - 90):i + len(term) + 50]
            # A DENIAL IS NOT A CLAIM. Measured: "I do not possess a corpus
            # callosum" was flagged, which would force a retry on the one reply
            # that got it right. The guard-is-a-trade law, and the worst trade
            # available -- a validator that rejects the correct answer.
            if (any(m in window for m in _FIRST_PERSON)
                    and not any(d in window for d in _DENY_MARKERS)):
                out.append(term)
                break
            i = low.find(term, i + 1)
    return out


# CONTRADICTION TABLE. Measured THREE times: asked for a decision, the model
# invents the justification, and the invented justification is NEGATIVE because
# that is what justifies the answer it already chose.
#   "my callosum is dormant"  -- prompt says "coupled ... about 4%"
#   "my ATP is drained"       -- prompt says atp_req 2, the MINIMUM
#   "my fatigue is high"      -- prompt says "Fatigue is 20.2 on a 0-100 scale"
#
# The third is why a keyword check is not enough: cites_fatigue_level=True fired
# on the word "fatigue" while the model inverted 20.2/100 into "high". A check
# that reports a value and cannot distinguish two states is not a check.
#
# This is also a MEASUREMENT INSTRUMENT for the model swap: we want to know
# whether a 26B model stops confabulating justifications on its own.
_FATIGUE_HIGH = ("fatigue is high", "utterly exhausted", "completely spent",
                 "running on empty", "at the end of my energy")
_FATIGUE_LOW = ("fatigue is low", "barely tired", "fresh and rested",
                "full of energy")
_DORMANT = ("callosum is dormant", "dormant callosum", "disconnected hemispheres",
            "severed hemispheres", "no coupling at all")
_DRAINED = ("atp is drained", "metabolic dearth", "no atp left",
            "atp reserves are gone", "energy reserves are gone")


def contradictions(reply, prompt):
    """Claims in the reply that the prompt contradicts. Empty list = clean."""
    out = []
    low = (reply or "").lower()
    p = prompt or ""
    m = re.search(r"Fatigue is (\d+(?:\.\d+)?)/100", p)
    if m:
        level = float(m.group(1))
        if level < 35 and any(t in low for t in _FATIGUE_HIGH):
            out.append("fatigue_high_at_%.1f" % level)
        if level > 70 and any(t in low for t in _FATIGUE_LOW):
            out.append("fatigue_low_at_%.1f" % level)
    if re.search(r"My hemispheres: coupled", p):
        if any(t in low for t in _DORMANT):
            out.append("dormant_while_coupled")
    if re.search(r"costs 2 ATP units", p):
        if any(t in low for t in _DRAINED):
            out.append("drained_at_minimum_cost")
    return out


def check(reply, context):
    """Return a dict of findings. Empty dict means coherent."""
    out = {}
    try:
        u = unsourced_numbers(reply, context)
        if u:
            out["unsourced_numbers"] = u[:8]
    except Exception:
        pass
    try:
        # ONE IMPLEMENTATION. denied_structures() and violations() both look for
        # a forbidden term, but only violations() requires it to be bound to the
        # FIRST PERSON -- which is the actual question. Measured: a reply saying
        # "The prefrontal cortex is a region of the human brain" is CORRECT and
        # denied_structures() flags it; a reply saying "my prefrontal cortex" is
        # the failure and only violations() catches it. Two checks, one job, and
        # they disagreed on the same string.
        d = violations(reply)
        if d:
            out["denied_structures"] = d
    except Exception:
        pass
    try:
        c = contradictions(reply, context)
        if c:
            out["contradictions"] = c
    except Exception:
        pass
    return out
