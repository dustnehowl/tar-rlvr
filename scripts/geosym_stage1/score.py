"""GeoSym Stage 1 — step 3: score generations. Last \\boxed{...} -> math-verify (SymPy equivalence) against gt.latex / gt.expr.
A ratio gold "a : b" is also accepted as a/b. Parse/verify timeouts and missing boxes count as wrong (strict).
Lenient variant: when there is no box, the last expression after the last "answer" is scored instead.

  PYTHONPATH=~/geosym_stage1/pylibs python score.py --run ~/geosym_stage1/run
"""
import argparse, glob, json, os, re, sys
from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--glob", default="gen_*.jsonl")
a = ap.parse_args(); a.run = os.path.expanduser(a.run)
probs = {r["pid"]: r for r in map(json.loads, open(f"{a.run}/problems.jsonl"))}
CFG = [LatexExtractionConfig(), ExprExtractionConfig()]


def last_boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j = i + 7; d = 1
    while j < len(s) and d:
        d += (s[j] == "{") - (s[j] == "}"); j += 1
    return s[i + 7:j - 1] if d == 0 else None


def golds(gt):
    out = []
    for src in ("$" + gt["latex"] + "$", "$" + gt["expr"].replace("**", "^") + "$"):
        try:
            out.append(parse(src, CFG, parsing_timeout=5))
        except Exception:
            pass
    if ":" in gt["expr"]:
        x, y = gt["expr"].split(":", 1)
        try:
            out.append(parse(f"$({x.strip()})/({y.strip()})$".replace("**", "^"), CFG, parsing_timeout=5))
        except Exception:
            pass
    return [g for g in out if g]


G = {p: golds(r["gt"]) for p, r in probs.items()}
print("problems with unparsable gold:", [p for p, g in G.items() if not g])
for f in sorted(glob.glob(f"{a.run}/{a.glob}")):
    out = f.replace("gen_", "scored_")
    recs = [json.loads(l) for l in open(f)]
    if os.path.exists(out) and sum(1 for _ in open(out)) == len(recs):
        continue
    cache = {}
    with open(out, "w") as w:
        for r in recs:
            b = last_boxed(r["text"]); key = (r["pid"], b)
            if key not in cache:
                ok = False
                if b is not None and b.strip():
                    try:
                        p = parse("$" + b + "$", CFG, parsing_timeout=5)
                        ok = bool(p) and any(verify(g, p, timeout_seconds=5) for g in G[r["pid"]])
                    except Exception:
                        ok = False
                cache[key] = ok
            # lenient: no box -> the last expression after the last "answer" (or in the last line)
            if b is None:
                t = r["text"].strip(); k = max(t.lower().rfind("answer"), t.rfind("\n"))
                tail = t[k:] if k >= 0 else t[-200:]
                try:
                    p = parse(tail[-300:], CFG, parsing_timeout=5)
                    r["correct_lenient"] = bool(p) and any(verify(g, p, timeout_seconds=5) for g in G[r["pid"]])
                except Exception:
                    r["correct_lenient"] = False
            else:
                r["correct_lenient"] = cache[key]
            r["boxed"] = b; r["correct"] = cache[key]; r["tail"] = r["text"][-160:]; del r["text"]
            w.write(json.dumps(r) + "\n")
    print(os.path.basename(out), len(recs), "acc", round(sum(r["correct"] for r in recs) / max(len(recs), 1), 3),
          "lenient", round(sum(r["correct_lenient"] for r in recs) / max(len(recs), 1), 3),
          "boxed", round(sum(r["boxed"] is not None for r in recs) / max(len(recs), 1), 3), flush=True)
