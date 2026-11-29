"""GSM8K (openai/gsm8k, config "main") 로더. r08 파이프라인 점검용 (text-only).

  - 답 = 풀이 마지막 "#### <수>" 의 수 (쉼표 제거). 채점은 verifiers.math_match (task "math", ref {"answer": 수}).
  - 프롬프트 = data.instruction 지시문 + 질문 (cova 와 같은 형식).
  - test_subset: N 이면 test 를 HF datasets .shuffle(seed) 후 앞 N 개 (기본 seed 0).
"""
from __future__ import annotations
import hashlib, json, re
from .synthetic import instruction

_ANS = re.compile(r"####\s*(.+?)\s*$", re.S)


def gold_answer(solution: str) -> str:
    m = _ANS.search(solution)
    if not m:
        raise ValueError(f"GSM8K 풀이에 '####' 가 없음: {solution[-80:]!r}")
    return m.group(1).replace(",", "").strip()


def load_gsm8k(cfg: dict, split: str = "train", n: int | None = None, seed: int = 0) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset(cfg.get("hf_id", "openai/gsm8k"), "main", split=split)
    if n:
        ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    system = instruction(cfg.get("instruction", "neutral"))
    rows = [{"prompts": f"{system}\n{r['question']}", "task": "math",
             "ref": json.dumps({"answer": gold_answer(r["answer"]), "numeric": True}),
             "qid": "gsm8k-" + hashlib.md5(r["question"].encode()).hexdigest()[:12]} for r in ds]
    print(f"[gsm8k] {split}: {len(rows)} rows" + (f" (shuffle seed {seed}, 앞 {n})" if n else ""))
    return rows
