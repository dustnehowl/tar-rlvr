"""User-side image reading probe, PyTorch / GPU version (same probes and conditions as run.py).
Uses Tar's own code path: TA-Tok encoder (tok/ta_tok.py) + Qwen2ForCausalLM, chat template as in i2t_inference.py.

  CUDA_VISIBLE_DEVICES=4 python run_torch.py --out out --n 40
"""
import argparse, collections, glob, json, os, re, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prep   # make(): renders the probe images

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="out")
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--tar-root", default=os.path.expanduser("~/Tar"))
ap.add_argument("--model", default="csuhan/Tar-7B-v0.1")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--max-new", type=int, default=32)
a = ap.parse_args()
sys.path.insert(0, a.tar_root)

import torch
from huggingface_hub import hf_hub_download
from torchvision.transforms.functional import to_tensor
from transformers import AutoTokenizer, Qwen2ForCausalLM
from tok.ta_tok import TextAlignedTokenizer

torch.set_grad_enabled(False)
import easydict
torch.serialization.add_safe_globals([easydict.EasyDict])   # ta_tok.pth stores its args as an EasyDict; keep weights_only loading
dev = "cuda"
os.makedirs(a.out + "/img", exist_ok=True)
SYSTEM = "You are a helpful assistant."
BRIDGE = "\nLooking at the image, the answer is"
N = {0: 729, 2: 81}

# ---- 1. probes + TA-Tok codes
vt = TextAlignedTokenizer.from_checkpoint(hf_hub_download("csuhan/TA-Tok", "ta_tok.pth"), load_teacher=False,
                                          input_type="indices").to(dev).eval()
rng = random.Random(0)
rows = []
for fam in ("count", "color", "shape", "letter", "labels"):
    for i in range(a.n):
        im, ans, q = prep.make(fam, rng)
        path = f"{a.out}/img/{fam}_{i:03d}.png"; im.save(path)
        x = to_tensor(im.convert("RGB")).unsqueeze(0).to(dev)
        rec = {"id": f"{fam}_{i:03d}", "family": fam, "answer": ans, "question": q, "image": path}
        for s in (0, 2):
            codes = vt.encode(x, pool_scale=s + 1)["bottleneck_rep"][0].flatten().cpu().tolist()
            assert len(codes) == N[s], (len(codes), s)
            rec[f"s{s}"] = [int(c) for c in codes]
        rows.append(rec)
# the official call (default pool_scale) must give the same codes as our S0
chk = vt(to_tensor(prep.make("letter", random.Random(1))[0]).unsqueeze(0).to(dev))["encoded"][0].flatten().cpu().tolist()
print("[probe] official forward() length:", len(chk), flush=True)
with open(a.out + "/probes.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"[probe] {len(rows)} probes encoded; unique S2 codes in first image: {len(set(rows[0]['s2']))}", flush=True)
del vt; torch.cuda.empty_cache()

# ---- 2. model
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = Qwen2ForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()
ban = [tok.convert_tokens_to_ids(t) for t in ("<im_start>", "<S0>", "<S1>", "<S2>")]
print("[probe] model loaded; banned ids", ban, "| <I0> id", tok.convert_tokens_to_ids("<I0>"), flush=True)


def chat(user, asst_prefix=""):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + asst_prefix


def img(codes):
    return "".join(f"<I{c}>" for c in codes)


def build(r):
    q = r["question"]; out = {"no_image": chat(q)}
    for s in (0, 2):
        bare, wrapped = img(r[f"s{s}"]), f"<im_start><S{s}>" + img(r[f"s{s}"]) + "<im_end>"
        out[f"user_bare_S{s}"] = chat(bare + "\n" + q)
        out[f"user_wrapped_S{s}"] = chat(wrapped + "\n" + q)
        out[f"asst_wrapped_S{s}"] = chat(q, wrapped + BRIDGE)
    return out


WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}
OPTS = {"color": list(prep.COLORS), "shape": prep.SHAPES}


def predict(family, text):
    t = text.strip()
    if family == "count":
        m = re.search(r"\d+|\b(one|two|three|four|five|six)\b", t.lower())
        return None if not m else WORDS.get(m.group(0), m.group(0))
    if family in OPTS:
        hits = [(t.lower().find(o), o) for o in OPTS[family] if o in t.lower()]
        return min(hits)[1] if hits else None
    caps = re.findall(r"(?<![A-Za-z])[A-Z](?![A-Za-z])", t)
    if family == "letter":
        return caps[0] if caps else None
    return "".join(sorted(set(caps))[:6]) if caps else None


jobs = [(r, c, p) for r in rows for c, p in build(r).items()]
jobs.sort(key=lambda j: len(j[2]))          # similar lengths per batch
ex = tok(jobs[-1][2], add_special_tokens=False)["input_ids"]
print(f"[probe] {len(jobs)} prompts; longest prompt {len(ex)} tokens", flush=True)
recs, t0 = [], time.time()
for s in range(0, len(jobs), a.batch):
    chunk = jobs[s:s + a.batch]
    enc = tok([p for _, _, p in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, suppress_tokens=ban, pad_token_id=tok.pad_token_id)
    texts = tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    for (r, c, _), text in zip(chunk, texts):
        pred = predict(r["family"], text)
        ok = pred == r["answer"] if r["family"] != "labels" else (pred is not None and len(pred) == 3 and set(pred) == set(r["answer"]))
        recs.append({"id": r["id"], "family": r["family"], "cond": c, "answer": r["answer"], "pred": pred, "correct": bool(ok), "text": text[:300]})
    if (s // a.batch) % 10 == 0:
        print(f"[probe] {len(recs)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
with open(a.out + "/records.jsonl", "w") as f:
    for x in recs:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
conds = list(build(rows[0])); fams = list(dict.fromkeys(r["family"] for r in rows))
print(f"\n[probe] accuracy (n per cell = {a.n}); chance: count 1/6, color 1/6, shape 1/4, letter 1/8, labels ~0")
print("cond".ljust(18) + "".join(f.rjust(9) for f in fams))
summ = {}
for c in conds:
    line = c.ljust(18)
    for f in fams:
        v = [x["correct"] for x in recs if x["cond"] == c and x["family"] == f]
        summ[f"{c}/{f}"] = sum(v) / len(v); line += f"{sum(v) / len(v):9.3f}"
    print(line)
print("\n[probe] most common predictions")
for c in conds:
    for f in fams:
        cnt = collections.Counter(str(x["pred"]) for x in recs if x["cond"] == c and x["family"] == f)
        print(f"  {c:18s} {f:7s} {cnt.most_common(4)}")
print("\n[probe] sample outputs")
for c in conds:
    for f in ("count", "labels"):
        x = next(x for x in recs if x["cond"] == c and x["family"] == f)
        print(f"  {c:18s} {f:7s} answer={x['answer']} text={x['text'][:110]!r}")
json.dump(summ, open(a.out + "/summary.json", "w"), indent=1)
print("[probe] peak GPU memory GiB:", round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
