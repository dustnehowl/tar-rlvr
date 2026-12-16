"""User-side image reading probe, step 2 (TPU, venv312-v2, vanilla_v2 engine, base Tar-7B without LoRA).

For every probe image (prep.py) the same question is asked with the image placed in different ways:
  no_image        question only (guessing baseline)
  user_bare       user turn = <I…> tokens + "\\n" + question          — Tar's own i2t format (i2t_inference.py), S0 there
  user_wrapped    user turn = <im_start><Sx> <I…> <im_end> + "\\n" + question
  asst_wrapped    user turn = question; assistant turn starts with <im_start><Sx> <I…> <im_end> + BRIDGE
                  — where the 2026-11-26 oracle tests put the image
each at S0 (729 tokens) and S2 (81 tokens). Greedy, short answers. Image-start tokens are masked in the output.

  python scripts/probe_read/run.py --probes logs/probe_read/probes.jsonl --out logs/probe_read
"""
import argparse, collections, dataclasses, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/tpu_v6e_7b_r09_gsm8k_v2.yaml")
ap.add_argument("--probes", default="logs/probe_read/probes.jsonl")
ap.add_argument("--out", default="logs/probe_read")
ap.add_argument("--limit", type=int, default=None, help="probes per family")
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--dp", type=int, default=4)
ap.add_argument("--tp", type=int, default=1)
a = ap.parse_args()

import jax
from flax import nnx
from tunix.utils import compat, reshard
from tunix.rl.rollout import base_rollout
from tar_rlvr.train import grpo as G
from tar_rlvr.model import qwen2_paged
qwen2_paged.install()

SYSTEM = "You are a helpful assistant."
BRIDGE = "\nLooking at the image, the answer is"
cfg = yaml.safe_load(open(a.config))
mesh = G.build_mesh(cfg["mesh"])
with compat.set_mesh(mesh):
    model, tok = G.build_model_and_tokenizer(cfg, mesh, with_lora=False)
qwen2_paged.FORBIDDEN_IDS = tuple(int(tok.convert_tokens_to_ids(n)) for n in ("<im_start>", "<S0>", "<S1>", "<S2>"))

rmesh = jax.sharding.Mesh(np.asarray(mesh.devices).reshape(a.dp, a.tp), ("dp", "tp"))
graph, state = nnx.split(model)
kind = jax.devices()[0].default_memory().kind
new_state = jax.device_put(state, reshard.get_shardings_on_mesh(state, rmesh, kind))
jax.block_until_ready(new_state)
reshard.delete_unaliased(state, new_state)
model = nnx.merge(graph, new_state)

from tunix.experimental.rollout import vanilla_rollout as vr2
MAXP = 1024
rconf = base_rollout.RolloutConfig(
    tensor_parallel_size=a.tp, data_parallel_size=a.dp, top_p=None, top_k=1, temperature=1.0, seed=0,
    max_tokens_to_generate=a.max_new, max_prompt_length=MAXP,
    rollout_vanilla_v2_hbm_utilization=0.8, rollout_vanilla_v2_max_num_seqs=128 // a.dp,
    rollout_vanilla_v2_max_num_batched_tokens=4096)
ro = vr2.VanillaRollout(model, tok, rollout_config=rconf, mesh=rmesh, max_model_len=MAXP + a.max_new)
eos_text = tok.decode([tok.eos_token_id])


def chat(user, asst_prefix=""):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + asst_prefix


def img(codes):
    return "".join(f"<I{int(c)}>" for c in codes)


def build(r):
    q = r["question"]
    out = {"no_image": chat(q)}
    for s, key in ((0, "s0"), (2, "s2")):
        bare, wrapped = img(r[key]), f"<im_start><S{s}>" + img(r[key]) + "<im_end>"
        out[f"user_bare_S{s}"] = chat(bare + "\n" + q)
        out[f"user_wrapped_S{s}"] = chat(wrapped + "\n" + q)
        out[f"asst_wrapped_S{s}"] = chat(q, wrapped + BRIDGE)
    return out


WORDS = {"count": {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}}
OPTS = {"color": ["red", "blue", "green", "yellow", "purple", "orange"], "shape": ["circle", "square", "triangle", "star"]}


def predict(family, text):
    t = text.strip()
    if family == "count":
        m = re.search(r"\d+|\b(one|two|three|four|five|six)\b", t.lower())
        return None if not m else WORDS["count"].get(m.group(0), m.group(0))
    if family in OPTS:
        hits = [(t.lower().find(o), o) for o in OPTS[family] if o in t.lower()]
        return min(hits)[1] if hits else None
    caps = re.findall(r"(?<![A-Za-z])[A-Z](?![A-Za-z])", t)
    if family == "letter":
        return caps[0] if caps else None
    return "".join(sorted(set(caps))[:6]) if caps else None


rows = [json.loads(l) for l in open(a.probes)]
if a.limit:
    seen = collections.Counter(); keep = []
    for r in rows:
        if seen[r["family"]] < a.limit:
            keep.append(r); seen[r["family"]] += 1
    rows = keep
jobs = [(r, c, p) for r in rows for c, p in build(r).items()]
lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for _, _, p in jobs]
print(f"[probe] {len(rows)} probes x {len(jobs) // len(rows)} conditions = {len(jobs)} prompts; prompt tokens max {max(lens)} (limit {MAXP})", flush=True)
assert max(lens) <= MAXP
recs = []
t0 = time.time()
for s in range(0, len(jobs), 256):
    chunk = jobs[s:s + 256]
    out = ro.generate([p for _, _, p in chunk], rconf)
    for (r, c, _), text in zip(chunk, out.text):
        text = text[:-len(eos_text)] if text.endswith(eos_text) else text
        pred = predict(r["family"], text)
        ok = pred == r["answer"] if r["family"] != "labels" else (pred is not None and set(r["answer"]) <= set(pred) and len(pred) == 3)
        recs.append({"id": r["id"], "family": r["family"], "cond": c, "answer": r["answer"], "pred": pred, "correct": bool(ok), "text": text[:300]})
    print(f"[probe] {len(recs)}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)
os.makedirs(a.out, exist_ok=True)
with open(a.out + "/records.jsonl", "w") as f:
    for x in recs:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
conds = list(build(rows[0]))
fams = list(dict.fromkeys(r["family"] for r in rows))
print("\n[probe] accuracy (n per cell = %d)" % (len(rows) // len(fams)))
print("cond".ljust(18) + "".join(f.rjust(9) for f in fams))
summ = {}
for c in conds:
    line = c.ljust(18)
    for f in fams:
        v = [x["correct"] for x in recs if x["cond"] == c and x["family"] == f]
        summ[f"{c}/{f}"] = float(np.mean(v)); line += f"{np.mean(v):9.3f}"
    print(line)
print("\n[probe] most common predictions (detects constant guessing)")
for c in conds:
    for f in fams:
        cnt = collections.Counter(str(x["pred"]) for x in recs if x["cond"] == c and x["family"] == f)
        print(f"  {c:18s} {f:7s} {cnt.most_common(4)}")
json.dump(summ, open(a.out + "/summary.json", "w"), indent=1)
print("\n[probe] sample outputs")
for c in conds:
    x = next(x for x in recs if x["cond"] == c and x["family"] == "labels")
    print(f"  {c:18s} answer={x['answer']} text={x['text'][:120]!r}")
sys.stdout.flush()
os._exit(0)
