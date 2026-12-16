"""GeoSym Stage 1 — step 5: tables. Problem-level bootstrap (2000 resamples) for 95% CIs. Prints markdown, writes summary.json.

  python report.py --run ~/geosym_stage1/run
"""
import argparse, collections, glob, json, os
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--lenient", action="store_true")
a = ap.parse_args(); a.run = os.path.expanduser(a.run)
KEY = "correct_lenient" if a.lenient else "correct"
P = [json.loads(l) for l in open(f"{a.run}/problems.jsonl")]
pids = [r["pid"] for r in P]; by = {r["pid"]: r for r in P}
rng = np.random.default_rng(0)
BOOT = rng.integers(0, len(pids), size=(2000, len(pids)))
D = {}   # (cond, kind) -> {pid: [records by sample]}
for f in sorted(glob.glob(f"{a.run}/scored_*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        d = D.setdefault((r["cond"], r["kind"]), collections.defaultdict(dict))
        d[r["pid"]].setdefault(r["sample"], r)     # duplicates (two workers) -> keep the first
# display names: T_in = text-only input, IT_in = image + text input, asstGT / asstOther = rendered diagram of this / another problem
# inserted by us in the assistant turn (the model does not draw it)
NAME = {"text_only": "T_in", "text_bridge": "T_in+bridge", "oracle_S2": "T_in+asstGT_S2", "corrupt_S2": "T_in+asstOther_S2", "oracle_S0": "T_in+asstGT_S0",
        "corrupt": "T_in+asstOther_S0", "input_image": "IT_in_GT_S0", "input_corrupt": "IT_in_Other_S0", "qwen3vl_text_4k": "qwen3vl_T_in", "qwen3vl_image_4k": "qwen3vl_IT_in"}
CONDS = [c for c in NAME
         if any(k[0] == c for k in D)]


def vec(cond, kind, fn):
    d = D.get((cond, kind))
    if not d or any(p not in d for p in pids):
        return None
    need = 1 if kind == "greedy" else 8
    if any(len(d[p]) < need for p in pids):
        return None
    return np.array([fn([d[p][s] for s in sorted(d[p])[:need]]) for p in pids], float)


M = {"greedy": ("greedy", lambda rs: rs[0][KEY]), "pass@1": ("sampled", lambda rs: np.mean([r[KEY] for r in rs])), "pass@8": ("sampled", lambda rs: any(r[KEY] for r in rs)),
     "boxed": ("greedy", lambda rs: rs[0]["boxed"] is not None), "ended": ("greedy", lambda rs: rs[0]["ended"]),
     "len_greedy": ("greedy", lambda rs: rs[0]["n_tokens"]), "len_sampled": ("sampled", lambda rs: np.mean([r["n_tokens"] for r in rs]))}


def ci(v, mask=None):
    idx = np.arange(len(v)) if mask is None else np.where(mask)[0]
    if len(idx) == 0:
        return None
    b = rng.integers(0, len(idx), size=(2000, len(idx)))
    m = v[idx][b].mean(1)
    return v[idx].mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(t, pct=True):
    if t is None:
        return "–"
    k = 100 if pct else 1
    return f"{t[0] * k:.1f} [{t[1] * k:.1f}, {t[2] * k:.1f}]"


def table(title, mask=None):
    n = len(pids) if mask is None else int(mask.sum())
    print(f"\n### {title} (n = {n})\n\n| condition | greedy | pass@1 (T 0.8) | pass@8 | boxed (greedy) | tokens greedy / sampled |\n|---|---|---|---|---|---|")
    for c in CONDS:
        v = {m: vec(c, *M[m]) for m in M}
        ln = "–" if v["len_greedy"] is None else f"{(v['len_greedy'] if mask is None else v['len_greedy'][mask]).mean():.0f}"
        ls = "–" if v["len_sampled"] is None else f"{(v['len_sampled'] if mask is None else v['len_sampled'][mask]).mean():.0f}"
        bx = "–" if v["boxed"] is None else f"{(v['boxed'] if mask is None else v['boxed'][mask]).mean() * 100:.0f}%"
        print(f"| {NAME[c]} | " + " | ".join(fmt(ci(v[m], mask)) if v[m] is not None else "–" for m in ("greedy", "pass@1", "pass@8")) + f" | {bx} | {ln} / {ls} |")


PAIRS = [("oracle_S0", "corrupt"), ("oracle_S2", "corrupt_S2"), ("input_image", "input_corrupt"), ("oracle_S0", "text_only"), ("oracle_S2", "text_only"),
         ("oracle_S0", "text_bridge"), ("input_image", "text_only"), ("text_bridge", "text_only"), ("qwen3vl_image_4k", "qwen3vl_text_4k")]


def diffs(title, mask=None):
    print(f"\n### {title}: differences in points, 95% CI (n = {len(pids) if mask is None else int(mask.sum())})\n\n| A − B | greedy | pass@1 | pass@8 |\n|---|---|---|---|")
    out = {}
    for x, y in PAIRS:
        cells = []
        for m in ("greedy", "pass@1", "pass@8"):
            vx, vy = vec(x, *M[m]), vec(y, *M[m])
            t = ci(vx - vy, mask) if vx is not None and vy is not None else None
            cells.append("–" if t is None else f"{t[0] * 100:+.1f} [{t[1] * 100:+.1f}, {t[2] * 100:+.1f}]"); out[f"{x}-{y}/{m}"] = t
        if any(c != "–" for c in cells):
            print(f"| {NAME[x]} − {NAME[y]} | " + " | ".join(cells) + " |")
    return out


S = {"key": KEY}
table("All problems"); S["diff_all"] = diffs("All problems")
tier = np.array([by[p]["tier"] for p in pids]); sub = np.array([by[p]["subtype"] for p in pids])
shade = np.array([("shadow" in s) or s == "entity_area" for s in sub]); la = ~shade
for name, m in (("Entry", tier == "entry"), ("Hard", tier == "hard"), ("area / shadow subtypes", shade), ("length / perimeter / angle subtypes", la)):
    table(name, m); S[f"diff_{name}"] = diffs(name, m)
print("\n### greedy by subtype\n\n| subtype | n | " + " | ".join(NAME[c] for c in CONDS) + " |\n|---|---|" + "---|" * len(CONDS))
for s in sorted(set(sub)):
    m = sub == s
    print(f"| {s} | {m.sum()} | " + " | ".join("–" if vec(c, *M["greedy"]) is None else f"{vec(c, *M['greedy'])[m].mean() * 100:.1f}" for c in CONDS) + " |")
# text-solvability filters
flag = np.array([bool(by[p]["dep_flags"]) for p in pids])
print(f"\nrule-flagged (image-dependent wording): {flag.sum()}/{len(pids)}  " + str(dict(collections.Counter(f for p in pids for f in by[p]["dep_flags"]))))
table("Filter A: not rule-flagged", ~flag); S["diff_filterA"] = diffs("Filter A: not rule-flagged", ~flag)
q = vec("qwen3vl_text_4k", *M["greedy"])
if q is not None:
    qm = q > 0
    print(f"\nQwen3-VL-8B text-only solved: {int(qm.sum())}/{len(pids)}; with the diagram: " + (str(int(vec('qwen3vl_image_4k', *M['greedy']).sum())) if vec('qwen3vl_image_4k', *M['greedy']) is not None else "–")
          + f"; answers finished within the limit: {int(vec('qwen3vl_text_4k', *M['ended']).sum())}/{len(pids)}")
    table("Filter B: solved by Qwen3-VL-8B from text alone", qm); S["diff_filterB"] = diffs("Filter B: solved by Qwen3-VL-8B from text alone", qm)
# RL-able band from the 8 text_only samples
p1 = vec("text_only", *M["pass@1"])
if p1 is not None:
    k = np.round(p1 * 8).astype(int)
    print("\n### text_only: number of correct samples out of 8\n\n| k | " + " | ".join(map(str, range(9))) + " |\n|---|" + "---|" * 9)
    for name, m in (("all", np.ones(len(pids), bool)), ("entry", tier == "entry"), ("hard", tier == "hard")):
        print(f"| {name} | " + " | ".join(str(int((k[m] == i).sum())) for i in range(9)) + " |")
    band = (p1 >= 0.1) & (p1 <= 0.6)
    print(f"\nproblems with text_only pass rate in [0.1, 0.6] (1–4 of 8): {band.sum()}/{len(pids)} = {band.mean() * 100:.1f}%  (entry {band[tier == 'entry'].mean() * 100:.1f}%, hard {band[tier == 'hard'].mean() * 100:.1f}%); never solved {int((k == 0).sum())}, 5+ of 8 {int((k >= 5).sum())}")
    S["band"] = float(band.mean())
lab = f"{a.run}/roundtrip/labels.jsonl"
if os.path.exists(lab):
    L = [json.loads(l) for l in open(lab)]
    print("\n### label read-back by Qwen3-VL-8B (30 diagrams; gold = point labels named in the problem text)\n\n| image variant | recall | precision | diagrams with all labels | mean gold labels |\n|---|---|---|---|---|")
    for v in ("orig", "w800", "w512", "w384", "w256", "w192", "w128", "sq384", "rtS0", "rtS2"):
        rs = [r for r in L if r["variant"] == v]
        if rs:
            print(f"| {v} | {np.mean([r['recall'] for r in rs]):.3f} | {np.mean([r['precision'] for r in rs]):.3f} | {sum(r['recall'] == 1 for r in rs)}/{len(rs)} | {np.mean([len(r['gold']) for r in rs]):.1f} |")
json.dump({k: ({kk: (None if vv is None else [float(x) for x in vv]) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in S.items()}, open(f"{a.run}/summary_{KEY}.json", "w"), indent=1)
