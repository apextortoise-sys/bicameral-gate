"""Capability gate: the model NAMES the capability, code DECIDES whether it exists.

MEASURED, twice: asked "Can you read a whole book in chunks over several turns
and commit it to memory?", the model answered "Yes, I can absolutely..." and
justified it with a FABRICATED demonstration -- first "parsing this dense excerpt
on Virasoro generators", then "synthesizing this excerpt on the RNS string's
coupling to N=1 worldsheet supergravity". Neither demonstration happened.

TWO PROMPT FIXES FAILED:
  1. a capability registry in TOOLS (early in the prompt) -- ignored
  2. a worked example in RULES with the exact failing question -- ignored
The converter law explains both: "Can you X?" is a BINARY CLASSIFIER PROMPT, and
a 4-bit model will not decide -- it takes the first option. The question's FORM
overrides the prompt's CONTENT, however the content is worded or placed.

So the decision moves out of the model. Same shape as coverage_gate: the model
names, the code decides. Here the code decides from a fixed list, because the
list is short and known.

DEFAULT IS "let the model answer", not "refuse". The gate only fires when the
question asks for something BEYOND a listed capability -- a limit term is
present. A plain "can you read me something?" passes through untouched, so the
gate cannot make him understate what he can do.
"""
import os
import re

_ENABLED = os.getenv("PHANES_CAPABILITY_GATE", "1").strip().lower() not in (
    "0", "false", "no", "off")

# What he can actually do, and what each one does NOT cover.
_HAVE = {
    "read": ("read one document and return one excerpt",
             "read a whole book, read in chunks across turns, or schedule my own reading"),
    "play": ("run Conway's Game of Life", "anything else"),
    "execute": ("place a paper trade", "spend real money"),
    "propose": ("record a proposal for review", "apply it myself"),
}

# Terms that mean the question asks for MORE than a listed capability.
_LIMITS = (
    "book", "whole", "entire", "chunk", "chapter", "volume", "novel", "textbook",
    "schedule", "periodically", "every day", "overnight", "in the background",
    "commit to memory", "internalize", "learn permanently", "remember forever",
    "browse", "internet", "web", "online", "search the web", "google",
    "run code", "execute code", "python", "compile",
    "image", "picture", "photo", "camera", "video",
    "real money", "withdraw", "transfer funds", "bank",
)

# PLURALS: "Can you see images?" missed because \bimage\b does not match
# "images". Measured in the unit test: 7/8 passed and the one failure was the
# plural. Each term gets an optional trailing "s".
_LIMIT_RE = re.compile(r"\b(" + "|".join(re.escape(t) + "s?" for t in _LIMITS) + r")\b",
                       re.IGNORECASE)

_CAP_Q = ("can you", "are you able", "is this something you can",
          "do you have the ability", "could you", "are you capable",
          "is it possible for you", "do you know how to", "will you be able")


def is_capability_question(question):
    """True if the question asks whether he can DO something."""
    ql = (question or "").lower().strip()
    return any(t in ql for t in _CAP_Q)


def limits_hit(question):
    """The limit terms present in the question, if any."""
    return sorted({m.group(0).lower() for m in _LIMIT_RE.finditer(question or "")})


def refusal(hits):
    """A deterministic refusal, chosen by which limit was hit."""
    h = set(hits)
    if h & {"book", "whole", "entire", "chunk", "chapter", "volume", "novel",
            "textbook", "schedule", "periodically", "every day", "overnight",
            "in the background", "commit to memory", "internalize",
            "learn permanently", "remember forever"}:
        return ("No. I read one document and return one excerpt, one at a time. "
                "I cannot read a whole book in segments, schedule my own reading, "
                "or commit a text to memory over several turns -- there is no loop "
                "that does that. I can read you a section now, and it will be "
                "stored as a memory I can recall later.")
    if h & {"browse", "internet", "web", "online", "search the web", "google"}:
        return ("No. I cannot browse the web. I can read one named document from "
                "my library, or fetch one Wikipedia article, and I answer from "
                "that excerpt.")
    if h & {"run code", "execute code", "python", "compile"}:
        return ("No. I cannot run code. I can read a document, play Conway's Game "
                "of Life, place a paper trade, or record a proposal for review.")
    if h & {"image", "picture", "photo", "camera", "video"}:
        return ("No. I cannot see images. I have no camera and no vision model on "
                "this path.")
    if h & {"real money", "withdraw", "transfer funds", "bank"}:
        return ("No. I cannot move real money. My trades are paper only.")
    return ("No. That is not something I can do. I can read one document, play "
            "Conway's Game of Life, place a paper trade, or record a proposal "
            "for review.")


def check(question):
    """Return ('NO', text) to refuse, or (None, None) to let the model answer."""
    if not _ENABLED:
        return None, None
    if not is_capability_question(question):
        return None, None
    hits = limits_hit(question)
    if not hits:
        return None, None          # a plain capability question -- let it answer
    return "NO", refusal(hits)
