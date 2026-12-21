"""audit_coherence.py -- sheaf-theoretic contradiction detection over memory.

WHY VECTOR SIMILARITY CANNOT DO THIS. "I have a corpus callosum" and "I have no
corpus callosum" embed to nearly the same point, because they are about the same
thing. Cosine measures TOPICAL closeness, not AGREEMENT. A sheaf measures
agreement: each memory is a stalk, each edge carries a restriction map saying
whether the two stalks agree on their shared subject, and the Laplacian's
spectrum says whether the local agreements glue into a global one.

TWO DIFFERENT FAILURES, TWO DIFFERENT READINGS:
  a NEGATIVE EDGE is a pairwise contradiction -- two memories about the same
  subject that disagree in polarity.
  a FRUSTRATED COMPONENT (lambda_0 > 0) is an ODD NEGATIVE CYCLE -- three or
  more memories where every pair agrees locally but the cycle cannot be made
  consistent. A single negative edge is BALANCED (flip one node's sign and it
  is consistent), so lambda_0 = 0 even though the pair disagrees. Reporting only
  the eigenvalue would miss the corpus callosum case, which is the one that
  matters.

ZERO IMPORTS FROM PHANES. numpy + sqlite3 + stdlib only, so this can move into
audit_suite.py as a fifth auditor without dragging the organism along.
"""
import argparse
import json
import os
import re
import sqlite3
import sys

import numpy as np

VECTORS = os.path.expanduser("~/pocket_vectors")
DB = os.path.expanduser("~/memory.db")

NEG = (" no ", " not ", " never ", " do not ", " does not ", " cannot ",
       " lack ", " lacks ", " absent ", " false ", " none ", " without ",
       " isn't ", " aren't ", " don't ", " doesn't ", " no such ")

STOP = set("""a an the is are was were be been being of in on at to for from
with by as that this these those it its and or but if then than so such
i my me we our you your he she they them their there here what which who
whom whose when where why how all any both each few more most other some
can could may might must shall should will would have has had do does did
about into over under between through during before after above below
also just only very more most much many own same other such""".split())


def _subject_tokens(text):
    """Content words, tag prefix stripped. The shared-subject test."""
    t = re.sub(r"^\[[A-Z]+\]\s*", "", str(text or ""))
    t = re.sub(r"[^a-z0-9\s]", " ", t.lower())
    return [w for w in t.split() if len(w) > 3 and w not in STOP]


def _polarity(text):
    """-1 if the text negates, +1 otherwise. Deliberately crude."""
    low = " " + re.sub(r"\s+", " ", str(text or "").lower()) + " "
    return -1 if any(n in low for n in NEG) else 1


def _restriction(a, b, min_shared=2):
    """+1 agree, -1 oppose, 0 no shared subject.

    POLARITY ON A SHARED SUBJECT, NOT POLARITY ALONE. Measured: "I have no
    corpus callosum" and "there is no such thing as a hippocampus" are both
    negations and both true, and a polarity-only check would call them a
    contradiction. The shared-subject test is what makes the sign mean
    something.
    """
    shared = set(_subject_tokens(a)) & set(_subject_tokens(b))
    if len(shared) < min_shared:
        return 0
    return 1 if _polarity(a) == _polarity(b) else -1


def _components(n, edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (u, v, _w, _s) in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _lambda0(nodes, edges):
    """Smallest eigenvalue of the signed Laplacian on one component."""
    idx = {v: i for i, v in enumerate(nodes)}
    m = len(nodes)
    L = np.zeros((m, m), dtype=np.float64)
    for (u, v, w, s) in edges:
        if u not in idx or v not in idx:
            continue
        i, j = idx[u], idx[v]
        L[i, i] += w
        L[j, j] += w
        L[i, j] -= s * w
        L[j, i] -= s * w
    if m < 2:
        return 0.0
    return float(np.linalg.eigvalsh(L)[0])


def load(dbp=DB, vecp=VECTORS, provs=None):
    """Live memories with embeddings. Returns (ids, texts, prov, Enorm)."""
    m = json.load(open(os.path.join(vecp, "metadata.json"), encoding="utf-8"))
    ids = [str(x) for x in m["doc_ids"]]
    docs = [str(x) for x in m["documents"]]
    E = np.load(os.path.join(vecp, "embeddings.npy")).astype(np.float32)
    # NOT L2-NORMALISED. Measured: norm row 0 = 20.37, so cosine is a matmul
    # only after this line.
    nrm = np.linalg.norm(E, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    E = E / nrm
    c = sqlite3.connect("file:%s?mode=ro" % dbp, uri=True)
    live = {str(r[0]): (r[1] or "") for r in c.execute(
        "SELECT id, provenance FROM memories WHERE valid_to IS NULL")}
    c.close()
    # CLAIMS ONLY. Measured: at sim>=0.72 over all 679 memories the graph had
    # 30,299 edges (~89 per node) and every negative edge was a false positive --
    # two [TRADE] rows at different prices, two [DREAM] rows describing similar
    # images. A trade record and a dream description are both TRUE; they cannot
    # contradict anything. A sheaf is for CLAIMS, and the claim-bearing
    # provenances are external_read and human_fact.
    keep = [i for i, d in enumerate(ids) if ids[i] in live
            and (provs is None or live[ids[i]] in provs)]
    return ([ids[i] for i in keep], [docs[i] for i in keep],
            [live[ids[i]] for i in keep], E[keep])


def scan(dbp=DB, vecp=VECTORS, sim=0.80, min_shared=2, top=5, provs=None):
    ids, docs, prov, E = load(dbp, vecp, provs)
    n = len(ids)
    if n < 2:
        return {"n": n, "edges": 0, "neg": [], "frustrated": []}
    S = E @ E.T
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if S[i, j] < sim:
                continue
            s = _restriction(docs[i], docs[j], min_shared)
            if s == 0:
                continue
            edges.append((i, j, float(S[i, j]), s))
    neg = sorted([e for e in edges if e[3] < 0], key=lambda e: -e[2])[:top]
    frust = []
    for comp in _components(n, edges):
        if len(comp) < 3:
            continue
        sub = [e for e in edges if e[0] in comp and e[1] in comp]
        lam = _lambda0(comp, sub)
        if lam > 1e-6:
            frust.append((lam, comp, sub))
    frust.sort(key=lambda x: -x[0])
    return {"n": n, "edges": len(edges),
            "neg": [(ids[u], ids[v], w, docs[u][:70], docs[v][:70])
                    for (u, v, w, _s) in neg],
            "frustrated": [(lam, [ids[i] for i in comp][:6], len(sub))
                           for (lam, comp, sub) in frust[:top]]}


def _self_test():
    ok = True

    def t(name, cond):
        nonlocal ok
        print("  %s  %s" % ("PASS" if cond else "FAIL", name))
        ok = ok and cond

    A = ["I have no corpus callosum.",
         "There is no corpus callosum in this system.",
         "The corpus callosum is absent from my architecture."]
    e = []
    for i in range(3):
        for j in range(i + 1, 3):
            s = _restriction(A[i], A[j])
            if s:
                e.append((i, j, 1.0, s))
    t("A: three agreeing negations are coherent",
      len(e) == 3 and all(x[3] == 1 for x in e) and _lambda0([0, 1, 2], e) < 1e-6)

    t("B: a direct contradiction is a negative edge",
      _restriction("I have a corpus callosum.",
                   "I have no corpus callosum.") == -1)

    t("B2: two unrelated negations are NOT a contradiction",
      _restriction("I have no corpus callosum.",
                   "There is no such thing as a hippocampus.") == 0)

    C = [(0, 1, 1.0, 1), (1, 2, 1.0, 1), (2, 0, 1.0, -1)]
    t("C: an odd negative cycle is frustrated", _lambda0([0, 1, 2], C) > 1e-6)

    D = [(0, 1, 1.0, 1), (1, 2, 1.0, 1), (2, 0, 1.0, 1)]
    t("D: an even positive cycle is coherent", _lambda0([0, 1, 2], D) < 1e-6)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DB)
    ap.add_argument("--vectors", default=VECTORS)
    ap.add_argument("--sim", type=float, default=0.80,
                    help="cosine threshold; 0.80 gives ~145 pairs over the "
                         "128 claim-bearing memories")
    ap.add_argument("--provenance", default="external_read,human_fact",
                    help="comma-separated provenances, or 'all'")
    ap.add_argument("--min-shared", type=int, default=2)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        print("audit_coherence --self-test: synthetic cases, no DB, no vectors")
        return 0 if _self_test() else 1

    provs = (None if a.provenance.strip().lower() == "all"
             else set(x.strip() for x in a.provenance.split(",") if x.strip()))
    r = scan(a.db, a.vectors, a.sim, a.min_shared, a.top, provs)
    if a.json:
        print(json.dumps(r, indent=2))
        return 0
    print("audit_coherence: %d live memories, %d signed edges at sim>=%.2f"
          % (r["n"], r["edges"], a.sim))
    print()
    print("  NEGATIVE EDGES (pairwise contradictions): %d" % len(r["neg"]))
    for (u, v, w, du, dv) in r["neg"]:
        print("    %.3f  %s <-> %s" % (w, u, v))
        print("           %s" % du)
        print("           %s" % dv)
    print()
    print("  FRUSTRATED COMPONENTS (odd negative cycles): %d" % len(r["frustrated"]))
    for (lam, ids, ne) in r["frustrated"]:
        print("    lambda0=%.4f  %d edges  %s" % (lam, ne, ", ".join(ids)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
