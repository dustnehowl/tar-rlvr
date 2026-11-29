"""r06 vs r07 (또는 임의의 두 run) 학습·eval 비교 표 (markdown 을 stdout 으로).

  1. 학습 지표 창 평균 (기본 50 step 창): visual/img_frac, learning_signal/reward_mean  — metrics.jsonl
  2. held-out eval, step 0 대비 짝 검정 (같은 프롬프트):
       greedy  — McNemar exact (불일치 쌍의 이항검정)
       pass@1 / pass@k — 프롬프트 단위 paired bootstrap 95% CI (10,000회)
     전체 / 객관식 / 비객관식 (객관식 여부: logs/stage1/prompts.jsonl 의 is_mc, held-out 100 전부 포함)
  3. 학습 reward 의 객관식/비객관식 분리 (디버그 로그의 그룹 프롬프트에 보기가 있는지, cova._parse_options)

사용: /mnt/work/venv/bin/python scripts/analysis/run_compare.py --runs r06-sketch-bridge r07-tokenmean-bridgemask
"""
import argparse, collections, json, os, re, sys
import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tar_rlvr.data.cova import _parse_options

RE_ROLL = re.compile(r"\[2\. 롤아웃\] step (\d+)\s+— (\d+)개 completion")
RE_SAMPLE = re.compile(r"^\s+샘플 (\d+): reward=([+-][\d.]+)\s+adv=([+-][\d.]+)")


def load_metrics(run):
    d = collections.defaultdict(dict)
    for l in open(f"logs/runs/{run}/metrics.jsonl"):
        x = json.loads(l)
        d[x["step"]].update(x)
    return d


def windows(run, keys, w, last):
    m = load_metrics(run)
    out = {}
    for lo in range(0, last + 1, w):
        out[lo] = {}
        for k in keys:
            v = [m[s][k] for s in range(lo, lo + w) if s in m and k in m[s] and m[s][k] == m[s][k]]
            out[lo][k] = (float(np.mean(v)), len(v)) if v else (float("nan"), 0)
    return out


def load_eval(run, step):
    p = f"logs/runs/{run}/eval/step_{step:06d}.jsonl"
    if not os.path.exists(p):
        return None
    g, s = {}, collections.defaultdict(list)
    for l in open(p):
        r = json.loads(l)
        (g.__setitem__(r["qid"], r["correct"]) if r["kind"] == "greedy" else s[r["qid"]].append(r["correct"]))
    return g, dict(s)


def boot(a, b, n=10000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    if not len(d):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def eval_table(run, mc, subset):
    steps = sorted(int(f[5:11]) for f in os.listdir(f"logs/runs/{run}/eval") if f.startswith("step_"))
    g0, s0 = load_eval(run, 0)
    keep = lambda q: subset == "all" or (mc.get(q) is True) == (subset == "mc")
    rows = []
    for st in steps:
        g, s = load_eval(run, st)
        qg = [q for q in g0 if q in g and keep(q)]
        qs = [q for q in s0 if q in s and keep(q)]
        k = len(next(iter(s.values()))) if s else 0
        acc = np.mean([g[q] for q in qg]) if qg else float("nan")
        lost = sum(g0[q] and not g[q] for q in qg)
        won = sum(g[q] and not g0[q] for q in qg)
        p = binomtest(won, lost + won).pvalue if lost + won else 1.0
        p1 = [np.mean(s[q]) for q in qs]; p1_0 = [np.mean(s0[q]) for q in qs]
        pk = [float(any(s[q])) for q in qs]; pk_0 = [float(any(s0[q])) for q in qs]
        d1, d8 = boot(p1, p1_0), boot(pk, pk_0, seed=1)
        rows.append((st, len(qg), acc, lost, won, p, len(qs), np.mean(p1) if qs else np.nan, d1,
                     np.mean(pk) if qs else np.nan, d8, k))
    return rows


def train_mc_split(run, mc_of_prompt, w, calls_per_step):
    """디버그 로그 → step 별 (객관식 여부, reward 목록). 프로세스 1개 (재시작 없음) 인 run 만."""
    lines = open(f"logs/{run}.log", encoding="utf-8", errors="replace").read().split("\n")
    if sum(1 for l in lines if l.startswith("[data] ") and " rows × " in l) != 1:
        return None
    out = collections.defaultdict(lambda: {True: [], False: []})
    call, prompt, i = None, None, 0
    while i < len(lines):
        ln = lines[i]
        m = RE_ROLL.search(ln)
        if m:
            call = int(m.group(1))
            j = i + 1
            while j < len(lines) and not lines[j].startswith("--- prompt"):
                j += 1
            k = j + 1
            body = []
            while k < len(lines) and not re.match(r"^#\d+$", lines[k]):
                body.append(lines[k]); k += 1
            prompt = "\n".join(body)
            i = k
            continue
        if "[3→4. reward 합산 → advantage]" in ln and call is not None:
            is_mc = mc_of_prompt(prompt)
            j = i + 1
            rs = []
            while j < len(lines) and not RE_ROLL.search(lines[j]):
                ms = RE_SAMPLE.match(lines[j])
                if ms:
                    rs.append(float(ms.group(2)))
                elif rs and not lines[j].startswith("  "):
                    break
                j += 1
            out[(call - 1) // calls_per_step][is_mc] += rs
            call = None
            i = j
            continue
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--last", type=int, default=299)
    ap.add_argument("--mc-file", default="logs/stage1/prompts.jsonl")
    ap.add_argument("--calls-per-step", type=int, default=2)
    a = ap.parse_args()
    mc = {}
    for l in open(a.mc_file):
        r = json.loads(l)
        mc[r["qid"]] = bool(r["is_mc"])

    print(f"## 학습 지표 창 평균 ({a.window} step 창, 창 안의 step 값 단순 평균; 괄호 = step 수)\n")
    keys = ["visual/img_frac", "learning_signal/reward_mean"]
    W = {r: windows(r, keys, a.window, a.last) for r in a.runs}
    print("| steps | " + " | ".join(f"{r} {k.split('/')[1]}" for k in keys for r in a.runs) + " |")
    print("|---|" + "---|" * (len(keys) * len(a.runs)))
    for lo in range(0, a.last + 1, a.window):
        cells = []
        for k in keys:
            for r in a.runs:
                v, n = W[r][lo][k]
                cells.append(f"{v:.3f} ({n})" if n else "—")
        print(f"| {lo}–{lo + a.window - 1} | " + " | ".join(cells) + " |")

    for run in a.runs:
        for subset in ("all", "free", "mc"):
            rows = eval_table(run, mc, subset)
            k = rows[0][-1]
            name = {"all": "전체", "free": "비객관식", "mc": "객관식"}[subset]
            print(f"\n## {run} eval — {name} (step 0 대비, 같은 프롬프트)\n")
            print(f"| step | greedy (n) | 잃음/얻음 | McNemar p | pass@1 (n) | Δpass@1 [95% CI] | pass@{k} | Δpass@{k} [95% CI] |")
            print("|---|---|---|---|---|---|---|---|")
            for st, ng, acc, lost, won, p, ns, p1, d1, pk, dk, _ in rows:
                print(f"| {st} | {acc:.3f} ({ng}) | {lost}/{won} | {p:.2f} | {p1:.3f} ({ns}) | "
                      f"{d1[0]:+.3f} [{d1[1]:+.3f}, {d1[2]:+.3f}] | {pk:.3f} | {dk[0]:+.3f} [{dk[1]:+.3f}, {dk[2]:+.3f}] |")

    for run in a.runs:
        sp = train_mc_split(run, lambda p: _parse_options(p) is not None, a.window, a.calls_per_step)
        print(f"\n## {run} 학습 reward — 객관식 / 비객관식 ({a.window} step 창, 샘플 평균; 괄호 = 샘플 수)\n")
        if sp is None:
            print("디버그 로그에 프로세스가 둘 이상 (재시작) → step 배정이 모호해 생략. r06_status_2026-11-25.md §4 참고.")
            continue
        print("| steps | 객관식 | 비객관식 |\n|---|---|---|")
        for lo in range(0, a.last + 1, a.window):
            mcr = [x for s in range(lo, lo + a.window) for x in sp[s][True]] if True else []
            fr = [x for s in range(lo, lo + a.window) for x in sp[s][False]]
            f = lambda v: f"{np.mean(v):.3f} ({len(v)})" if v else "—"
            print(f"| {lo}–{lo + a.window - 1} | {f(mcr)} | {f(fr)} |")
        allm = [x for s in sp for x in sp[s][True]]; allf = [x for s in sp for x in sp[s][False]]
        print(f"| 전체 | {np.mean(allm):.3f} ({len(allm)}) | {np.mean(allf):.3f} ({len(allf)}) |")


if __name__ == "__main__":
    main()
