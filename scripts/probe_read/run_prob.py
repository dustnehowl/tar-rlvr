"""Candidate-probability scoring on the same probes (out/probes.jsonl). No generation: one forward pass per
prompt, compare next-token logits of the answer candidates at a fixed answer position.

  user / no_image / reuser conditions: assistant prefix "The answer is"
  asst_wrapped_Sx        : assistant prefix = wrapped image + "\nLooking at the image, the answer is"  (as in run_torch.py)
  asst_wrapped_plain_Sx  : assistant prefix = wrapped image + "\nThe answer is"

count: " 1" is two tokens (space, digit), so the prefix ends with a space and the candidates are the bare digits.
score(candidate) = logsumexp of the logits of its surface forms (" blue", "blue", " Blue", "Blue"; single-token forms only)
raw  : argmax score            cal : argmax (score - score under no_image, same family)   [Zhao et al. 2021 style]
Also: next-token probability mass on the candidates, on visual tokens <I*>, and on EOS (<|im_end|>, <|endoftext|>).
Families: count, color, shape, letter (labels needs a multi-token answer, skipped).
"""
import collections, json, sys
import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM
torch.set_grad_enabled(False)
out_dir = sys.argv[1] if len(sys.argv) > 1 else "out"
rows = [r for r in map(json.loads, open(out_dir + "/probes.jsonl")) if r["family"] != "labels"]
M = "csuhan/Tar-7B-v0.1"
tok = AutoTokenizer.from_pretrained(M); tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = Qwen2ForCausalLM.from_pretrained(M, torch_dtype=torch.bfloat16).to("cuda").eval()
SYSTEM = "You are a helpful assistant."; PRE = "The answer is"
CANDS = {"count": list("123456"), "color": ["red", "blue", "green", "yellow", "purple", "orange"],
         "shape": ["circle", "square", "triangle", "star"], "letter": list("ABCDEFGH")}
CID = {}
for fam, cs in CANDS.items():
    ids = []
    for c in cs:
        forms = {" " + c, c, " " + c.capitalize(), c.capitalize()}
        ids.append(sorted({e[0] for e in (tok.encode(f, add_special_tokens=False) for f in forms) if len(e) == 1}))
    flat = [i for x in ids for i in x]
    assert len(flat) == len(set(flat)), (fam, ids)
    CID[fam] = ids
    print(f"[prob] {fam}: " + "  ".join(f"{c}={[tok.decode([i]) for i in x]}" for c, x in zip(cs, ids)), flush=True)
i0 = tok.convert_tokens_to_ids("<I0>")
EOS = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]


def tmpl(msgs, prefix):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix


def build(r):
    o = _build(r)
    return {c: p + " " for c, p in o.items()} if r["family"] == "count" else o


def _build(r):
    q = r["question"]; sy = {"role": "system", "content": SYSTEM}
    o = {"no_image": tmpl([sy, {"role": "user", "content": q}], PRE)}
    for s in (0, 2):
        codes = "".join(f"<I{c}>" for c in r[f"s{s}"]); w = f"<im_start><S{s}>{codes}<im_end>"
        o[f"user_bare_S{s}"] = tmpl([sy, {"role": "user", "content": codes + "\n" + q}], PRE)
        o[f"user_wrapped_S{s}"] = tmpl([sy, {"role": "user", "content": w + "\n" + q}], PRE)
        o[f"asst_wrapped_S{s}"] = tmpl([sy, {"role": "user", "content": q}], w + "\nLooking at the image, the answer is")
        o[f"asst_wrapped_plain_S{s}"] = tmpl([sy, {"role": "user", "content": q}], w + "\n" + PRE)
        o[f"reuser_bare_S{s}"] = tmpl([sy, {"role": "user", "content": q}, {"role": "assistant", "content": w},
                                       {"role": "user", "content": codes + "\nThis is the image. Now answer the question."}], PRE)
    return o


jobs = [(r, c, p) for r in rows for c, p in build(r).items()]
jobs.sort(key=lambda j: len(j[2]))
recs = []
for s in range(0, len(jobs), 16):
    chunk = jobs[s:s + 16]
    enc = tok([p for _, _, p in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    lg = model(**enc).logits[:, -1].float()
    pr = lg.softmax(-1)
    for k, (r, c, _) in enumerate(chunk):
        ids = CID[r["family"]]
        sc = [torch.logsumexp(lg[k, x], 0).item() for x in ids]
        recs.append({"id": r["id"], "family": r["family"], "cond": c, "answer": r["answer"], "scores": [round(v, 3) for v in sc],
                     "p_cand": pr[k, [i for x in ids for i in x]].sum().item(), "p_vis": pr[k, i0:i0 + 65536].sum().item(),
                     "p_eos": pr[k, EOS].sum().item(), "top": tok.decode([int(lg[k].argmax())])})
prior = {r["family"]: r["scores"] for r in recs if r["cond"] == "no_image"}
for r in recs:
    cs = CANDS[r["family"]]; sc = r["scores"]; cal = [a - b for a, b in zip(sc, prior[r["family"]])]
    r["pred_raw"] = cs[max(range(len(cs)), key=sc.__getitem__)]; r["pred_cal"] = cs[max(range(len(cs)), key=cal.__getitem__)]
    r["ok_raw"] = r["pred_raw"] == r["answer"]; r["ok_cal"] = r["pred_cal"] == r["answer"]
with open(out_dir + "/records_prob.jsonl", "w") as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
fams = list(CANDS); conds = list(dict.fromkeys(c for _, c, _ in sorted(jobs, key=lambda j: 0)))
conds = ["no_image"] + [f"{n}_S{s}" for n in ("user_bare", "user_wrapped", "asst_wrapped", "asst_wrapped_plain", "reuser_bare") for s in (0, 2)]
sel = lambda c, f: [r for r in recs if r["cond"] == c and r["family"] == f]
for key, name in (("ok_raw", "accuracy raw"), ("ok_cal", "accuracy calibrated (minus no_image scores)")):
    print(f"\n[prob] {name}\n" + "cond".ljust(24) + "".join(f.rjust(9) for f in fams))
    for c in conds:
        print(c.ljust(24) + "".join(f"{sum(r[key] for r in sel(c, f)) / len(sel(c, f)):9.3f}" for f in fams))
for key, name in (("p_cand", "mean next-token prob on candidates"), ("p_vis", "mean next-token prob on visual tokens"), ("p_eos", "mean next-token prob on EOS")):
    print(f"\n[prob] {name}\n" + "cond".ljust(24) + "".join(f.rjust(9) for f in fams))
    for c in conds:
        print(c.ljust(24) + "".join(f"{sum(r[key] for r in sel(c, f)) / len(sel(c, f)):9.3f}" for f in fams))
print("\n[prob] prior (no_image) prediction per family:", {f: sel("no_image", f)[0]["pred_raw"] for f in fams})
print("[prob] raw prediction distribution / most common top-1 token")
for c in conds:
    for f in fams:
        x = sel(c, f)
        print(f"  {c:24s} {f:7s} {collections.Counter(r['pred_raw'] for r in x).most_common(3)}  top1={collections.Counter(r['top'] for r in x).most_common(2)}")
print("[prob] longest prompt tokens:", max(len(tok(p, add_special_tokens=False).input_ids) for _, _, p in jobs[-3:]))
