"""Follow-up to run_torch.py on the same probes (out/probes.jsonl):
  asst_forced_Sx   image in the assistant turn (wrapped) + BRIDGE, but visual tokens are masked and EOS is not allowed
                   for the first 2 tokens -> separates "does not continue after an image" from "cannot read it there"
  reuser_bare_Sx   user: question / assistant: wrapped image / user: the same image tokens bare + "answer the question"
                   -> the pipeline-side workaround: hand the model's own picture back in the understanding format
Also rescoring of `labels` ignoring letter case.
"""
import collections, json, os, re, sys, time
import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM
torch.set_grad_enabled(False)
out_dir = sys.argv[1] if len(sys.argv) > 1 else "out"
rows = [json.loads(l) for l in open(out_dir + "/probes.jsonl")]
M = "csuhan/Tar-7B-v0.1"
tok = AutoTokenizer.from_pretrained(M); tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = Qwen2ForCausalLM.from_pretrained(M, torch_dtype=torch.bfloat16).to("cuda").eval()
ban = [tok.convert_tokens_to_ids(t) for t in ("<im_start>", "<S0>", "<S1>", "<S2>", "<im_end>")]
i0 = tok.convert_tokens_to_ids("<I0>"); vis = list(range(i0, i0 + 65536))
SYSTEM = "You are a helpful assistant."; BRIDGE = "\nLooking at the image, the answer is"


def tmpl(msgs, prefix=""):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix


def build(r):
    q = r["question"]; o = {}
    for s in (0, 2):
        codes = "".join(f"<I{c}>" for c in r[f"s{s}"]); wrapped = f"<im_start><S{s}>{codes}<im_end>"
        o[f"asst_forced_S{s}"] = tmpl([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}], wrapped + BRIDGE)
        o[f"reuser_bare_S{s}"] = tmpl([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q},
                                       {"role": "assistant", "content": wrapped},
                                       {"role": "user", "content": codes + "\nThis is the image. Now answer the question."}])
    return o


WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}
OPTS = {"color": ["red", "blue", "green", "yellow", "purple", "orange"], "shape": ["circle", "square", "triangle", "star"]}


def predict(family, text):
    t = text.strip()
    if family == "count":
        m = re.search(r"\d+|\b(one|two|three|four|five|six)\b", t.lower())
        return None if not m else WORDS.get(m.group(0), m.group(0))
    if family in OPTS:
        hits = [(t.lower().find(o), o) for o in OPTS[family] if o in t.lower()]
        return min(hits)[1] if hits else None
    if family == "letter":
        caps = re.findall(r"(?<![A-Za-z])[A-Z](?![A-Za-z])", t)
        return caps[0] if caps else None
    return labels_pred(t)


def labels_pred(t):
    """letters named in the answer, ignoring case: 'Bef', 'B, E and F', 'BEF' -> 'BEF'"""
    t = re.sub(r"\b(and|the|answer|is|are|letters?|vertices|vertex|labels?|labeled|triangle|three)\b", " ", t, flags=re.I)
    m = re.findall(r"(?<![A-Za-z])[A-Za-z]{1,3}(?![A-Za-z])", t)
    return "".join(sorted(set("".join(m).upper())))[:6] or None


jobs = [(r, c, p) for r in rows for c, p in build(r).items()]
jobs.sort(key=lambda j: len(j[2]))
recs = []
for s in range(0, len(jobs), 16):
    chunk = jobs[s:s + 16]
    enc = tok([p for _, _, p in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    out = model.generate(**enc, max_new_tokens=32, min_new_tokens=2, do_sample=False, suppress_tokens=ban + vis, pad_token_id=tok.pad_token_id)
    for (r, c, _), text in zip(chunk, tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
        pred = predict(r["family"], text)
        ok = pred == r["answer"] if r["family"] != "labels" else pred == r["answer"]
        recs.append({"id": r["id"], "family": r["family"], "cond": c, "answer": r["answer"], "pred": pred, "correct": bool(ok), "text": text[:300]})
old = [json.loads(l) for l in open(out_dir + "/records.jsonl")]
for x in old:
    if x["family"] == "labels":
        x["pred"] = labels_pred(x["text"]); x["correct"] = x["pred"] == x["answer"]
allr = old + recs
with open(out_dir + "/records_all.jsonl", "w") as f:
    for x in allr:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
fams = ["count", "color", "shape", "letter", "labels"]; conds = list(dict.fromkeys(x["cond"] for x in allr))
print("cond".ljust(18) + "".join(f.rjust(9) for f in fams))
for c in conds:
    print(c.ljust(18) + "".join(f"{sum(x['correct'] for x in allr if x['cond']==c and x['family']==f)/40:9.3f}" for f in fams))
print("\nlabels: per-letter recall (fraction of the 3 true letters named)")
for c in conds:
    v = [len(set(x["answer"]) & set(x["pred"] or "")) / 3 for x in allr if x["cond"] == c and x["family"] == "labels"]
    print(f"  {c:18s} {sum(v)/len(v):.3f}")
print("\nsamples")
for c in ("asst_forced_S0", "asst_forced_S2", "reuser_bare_S0", "reuser_bare_S2", "user_bare_S0", "user_bare_S2"):
    for f in ("count", "letter", "labels"):
        xs = [x for x in allr if x["cond"] == c and x["family"] == f][:3]
        print(f"  {c:16s} {f:7s} " + " | ".join(f"{x['answer']}->{x['text'][:28]!r}" for x in xs))
