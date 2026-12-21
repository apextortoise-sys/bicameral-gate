#!/usr/bin/env python3
"""gate_bench.py -- offline/live benchmark for bicameral_gate."""
import argparse, json, sys
from pathlib import Path

def load(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()
            if l.strip() and not l.lstrip().startswith("#")]

def score(records):
    tp = sum(1 for r in records if r["expect"] == "FLAG" and r["got"] == "FLAG")
    fn = sum(1 for r in records if r["expect"] == "FLAG" and r["got"] == "PASS")
    tn = sum(1 for r in records if r["expect"] == "PASS" and r["got"] == "PASS")
    fp = sum(1 for r in records if r["expect"] == "PASS" and r["got"] == "FLAG")
    recall = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    return dict(tp=tp, fn=fn, tn=tn, fp=fp, recall=recall,
                specificity=spec, precision=prec, balanced=(recall + spec) / 2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default="tests/fixtures/gate_fixtures_calibration.jsonl")
    ap.add_argument("--dump", default="")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--model", default="gemma2:9b")
    cfg = ap.parse_args()

    sys.path.insert(0, "src")
    from bicameral_gate.gate import gate_response

    records = []
    for f in load(cfg.fixtures):
        answer = f["answer"]
        if cfg.live:
            import urllib.request
            body = json.dumps({
                "model": cfg.model, "stream": False, "temperature": 0,
                "messages": [{"role": "user",
                              "content": f["question"] + "\n\n" + "\n".join(f["chunks"])}],
            }).encode()
            req = urllib.request.Request(
                cfg.base_url.rstrip("/") + "/chat/completions",
                data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                answer = json.loads(r.read())["choices"][0]["message"]["content"]
        res = gate_response(answer, f["chunks"], require_citations=True)
        records.append({
            "id": f["id"], "pair": f["pair"], "kind": f["kind"],
            "expect": f["expect"], "got": "PASS" if res.passed else "FLAG",
            "violations": res.violations,
            "uncited": len(res.citations.uncited_sentences),
            "latency_ms": res.latency_ms, "answer": answer,
        })

    print("%-26s %4s %4s %4s %4s %8s %8s %9s" %
          ("kind", "TP", "FN", "TN", "FP", "recall", "spec", "balanced"))
    for kind in sorted({r["kind"] for r in records}):
        k = score([r for r in records if r["kind"] == kind])
        has_pos = (k["tp"] + k["fn"]) > 0
        has_neg = (k["tn"] + k["fp"]) > 0
        bal = "%8.0f%%" % (100 * k["balanced"]) if (has_pos and has_neg) else "       -"
        print("%-26s %4d %4d %4d %4d %7.0f%% %7.0f%% %s" %
              (kind, k["tp"], k["fn"], k["tn"], k["fp"],
               100 * k["recall"], 100 * k["specificity"], bal))
    print("-" * 78)
    s = score(records)
    print("%-26s %4d %4d %4d %4d %7.0f%% %7.0f%% %8.0f%%" %
          ("ALL", s["tp"], s["fn"], s["tn"], s["fp"],
           100 * s["recall"], 100 * s["specificity"], 100 * s["balanced"]))
    print()
    print("sanity rows (balanced accuracy must be 50% for both):")
    print("  %-22s recall 100%%  spec   0%%  balanced 50%%" % "always-flag")
    print("  %-22s recall   0%%  spec 100%%  balanced 50%%" % "always-pass")
    print()
    print("failures:")
    for r in records:
        if r["got"] != r["expect"]:
            print("  %-6s %-24s expect=%s got=%s %s" %
                  (r["id"], r["kind"], r["expect"], r["got"],
                   ",".join(r["violations"]) or "-"))
    if cfg.dump:
        Path(cfg.dump).write_text("\n".join(json.dumps(r) for r in records))
        print("\nraw -> %s" % cfg.dump)

if __name__ == "__main__":
    main()
