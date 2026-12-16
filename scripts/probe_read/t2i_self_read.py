"""General text-to-image with Tar-7B (base or + reading-SFT adapter), and whether the model reads its OWN drawing.

Per prompt and scale (S0 729 tokens, S2 81 tokens), official Tar sampling (temperature 1.0, top_p 0.95, top_k 1200):
  1. free start : the bare prompt; P(<im_start>) at the first assistant token and the greedy first token.
  2. t2i        : assistant turn forced to start with <im_start><S{k}> (as in Tar t2i_inference.py); sample N+24 tokens.
                  -> number of image tokens before <im_end>, and what the model emits after <im_end>.
  3. self-read  : the model's own N image tokens as the assistant prefix (wrapped), question in the user turn, greedy.
                  judge = the BASE model reading the same tokens in the user turn (Tar's understanding format).
  4. decode a subset to pixels (AR de-tokenizer 512px, cfg 4.0) for a contact sheet.

  CUDA_VISIBLE_DEVICES=0 python t2i_self_read.py --tag base
  CUDA_VISIBLE_DEVICES=1 python t2i_self_read.py --tag sft --adapter sft/adapter
"""
import argparse, collections, json, os, re, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--adapter", default=""); ap.add_argument("--out", default="t2i")
ap.add_argument("--tar-root", default=os.path.expanduser("~/Tar")); ap.add_argument("--model", default="csuhan/Tar-7B-v0.1")
ap.add_argument("--samples", type=int, default=2); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--no-decode", action="store_true")
a = ap.parse_args()
sys.path.insert(0, a.tar_root)
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoTokenizer, Qwen2ForCausalLM
import easydict
torch.serialization.add_safe_globals([easydict.EasyDict])
torch.set_grad_enabled(False); torch.manual_seed(0)
dev = "cuda"; SYSTEM = "You are a helpful assistant."; N = {0: 729, 2: 81}
os.makedirs(f"{a.out}/img_{a.tag}", exist_ok=True)
log = lambda *x: print(f"[t2i:{a.tag}]", *x, flush=True)

COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]; SHAPES = ["circle", "square", "triangle", "star"]
NUM = ["One", "Two", "Three", "Four", "Five", "Six"]
Q = {"color": "What colour is the shape? Answer with one word: red, blue, green, yellow, purple, orange.",
     "shape": "What shape is shown? Answer with one word: circle, square, triangle, star.",
     "letter": "Which capital letter is shown in the image? Answer with the letter only.",
     "count": "How many black circles are in the image? Answer with a single number."}
items = []
for c in COLORS:
    for s in SHAPES:
        items.append({"family": "colorshape", "prompt": f"A {c} {s} on a white background.", "truth": {"color": c, "shape": s}})
for L in "ABCDEFGH":
    items.append({"family": "letter", "prompt": f"The capital letter {L} in black on a white background.", "truth": {"letter": L}})
for i, w in enumerate(NUM):
    items.append({"family": "count", "prompt": f"{w} black circle{'s' if i else ''} on a white background.", "truth": {"count": str(i + 1)}})
for p in ["A photo of a macaw", "A red apple on a wooden table", "A snowy mountain at sunrise", "A cup of coffee next to a laptop",
          "A right triangle with the right angle marked", "A bar chart with three bars"]:
    items.append({"family": "natural", "prompt": p, "truth": {}})
jobs = [dict(it, id=f"{it['family']}_{i:02d}_s{s}_{k}", scale=s, k=k) for i, it in enumerate(items) for s in (0, 2) for k in range(a.samples)]
log(f"{len(items)} prompts x 2 scales x {a.samples} samples = {len(jobs)} generations")

tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = Qwen2ForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    log("adapter loaded:", a.adapter)
IM_START = tok.convert_tokens_to_ids("<im_start>"); IM_END = tok.convert_tokens_to_ids("<im_end>"); I0 = tok.convert_tokens_to_ids("<I0>")
EOT = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"), tok.pad_token_id}


def chat(user, prefix=""):
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True) + prefix


def gen(prompts, max_new, sample, bs=a.bs):
    out = [None] * len(prompts)
    for s in range(0, len(prompts), bs):
        enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        kw = dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=1200) if sample else dict(do_sample=False)
        g = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **kw)
        for i, row in enumerate(g[:, enc.input_ids.shape[1]:].tolist()):
            out[s + i] = row
    return out


# ---- 1. free start
t0 = time.time()
uniq = [it["prompt"] for it in items]
enc = tok([chat(p) for p in uniq], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
lg = model(**enc).logits[:, -1].float(); pr = lg.softmax(-1)
free = {p: {"p_im_start": pr[i, IM_START].item(), "top1": tok.decode([int(lg[i].argmax())])} for i, p in enumerate(uniq)}
log(f"free start: mean P(<im_start>) {sum(v['p_im_start'] for v in free.values()) / len(free):.4f}; greedy first token = <im_start> in "
    f"{sum(v['top1'] == '<im_start>' for v in free.values())}/{len(free)} prompts; top1 counts {collections.Counter(v['top1'] for v in free.values()).most_common(4)}")

# ---- 2. t2i with the official forced prefix
for s in (0, 2):
    js = [j for j in jobs if j["scale"] == s]
    rows = gen([chat(j["prompt"], f"<im_start><S{s}>") for j in js], N[s] + 24, sample=True)
    for j, row in zip(js, rows):
        n_img = 0
        while n_img < len(row) and I0 <= row[n_img] < I0 + 65536:
            n_img += 1
        j["n_img_before_stop"] = n_img
        j["closed_at_N"] = n_img == N[s] and len(row) > n_img and row[n_img] == IM_END
        tail = row[n_img + 1:] if (len(row) > n_img and row[n_img] == IM_END) else row[n_img:]
        tail = [t for t in tail if t != tok.pad_token_id]
        j["after"] = "eos" if (not tail or tail[0] in EOT) else ("image tokens" if I0 <= tail[0] < I0 + 65536 or tail[0] == IM_START else "text")
        j["after_text"] = tok.decode([t for t in tail if t not in EOT])[:120]
        codes = [t - I0 for t in row[:n_img]][:N[s]]
        j["codes"] = codes + [0] * (N[s] - len(codes)); j["free_p_im_start"] = free[j["prompt"]]["p_im_start"]
    log(f"S{s}: {len(js)} generations, {time.time() - t0:.0f}s; closed exactly at N: {sum(j['closed_at_N'] for j in js)}/{len(js)}; "
        f"after <im_end>: {dict(collections.Counter(j['after'] for j in js))}; n_img {dict(collections.Counter(j['n_img_before_stop'] for j in js).most_common(3))}")

# ---- 3. self-read
WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}
OPTS = {"color": COLORS, "shape": SHAPES}


def predict(fam, text):
    t = re.sub(r"<[^>]+>", " ", text).strip()
    if fam == "count":
        m = re.search(r"\d+|\b(one|two|three|four|five|six)\b", t.lower()); return None if not m else WORDS.get(m.group(0), m.group(0))
    if fam in OPTS:
        hits = [(t.lower().find(o), o) for o in OPTS[fam] if o in t.lower()]; return min(hits)[1] if hits else None
    m = re.findall(r"(?<![A-Za-z])[A-Za-z](?![A-Za-z])", t); return m[0].upper() if m else None   # letter, case-insensitive


wrap = lambda j: f"<im_start><S{j['scale']}>" + "".join(f"<I{c}>" for c in j["codes"]) + "<im_end>"
bare = lambda j: "".join(f"<I{c}>" for c in j["codes"])
reads = [(j, q) for j in jobs for q in j["truth"]]


def read(mode):
    ps = [chat(Q[q], wrap(j)) if mode == "asst" else chat(bare(j) + "\n" + Q[q]) for j, q in reads]
    order = sorted(range(len(ps)), key=lambda i: len(ps[i])); outs = [None] * len(ps)
    for i, row in zip(order, gen([ps[i] for i in order], 16, sample=False)):
        outs[i] = tok.decode([t for t in row if t not in EOT])
    return outs


own = read("asst")
if a.adapter:
    with model.disable_adapter():
        judge = read("user")
else:
    judge = read("user")
recs = []
for (j, q), o, g in zip(reads, own, judge):
    recs.append({"id": j["id"], "family": j["family"], "scale": j["scale"], "question": q, "truth": j["truth"][q], "self_text": o[:80], "judge_text": g[:80],
                 "self_kind": "empty" if not o.strip() else ("image tokens" if "<I" in o else "text"),
                 "self_ok": predict(q, o) == j["truth"][q], "judge_ok": predict(q, g) == j["truth"][q]})
log("self-read (own image in the assistant turn) vs judge (base model, same tokens in the user turn); accuracy against the prompt")
print("scale question   n   self   judge   self|judge_ok   self output kinds", flush=True)
summ = {"tag": a.tag, "free": free}
for s in (0, 2):
    for q in ("color", "shape", "letter", "count"):
        x = [r for r in recs if r["scale"] == s and r["question"] == q]; jo = [r for r in x if r["judge_ok"]]
        v = {"n": len(x), "self": sum(r["self_ok"] for r in x) / len(x), "judge": len(jo) / len(x),
             "self_given_judge_ok": (sum(r["self_ok"] for r in jo) / len(jo)) if jo else None, "kinds": dict(collections.Counter(r["self_kind"] for r in x))}
        summ[f"read/S{s}/{q}"] = v
        print(f"S{s}    {q:8s} {v['n']:3d}  {v['self']:.3f}  {v['judge']:.3f}   {'-' if v['self_given_judge_ok'] is None else format(v['self_given_judge_ok'], '.3f'):>8s}      {v['kinds']}", flush=True)
for s in (0, 2):
    js = [j for j in jobs if j["scale"] == s]
    summ[f"t2i/S{s}"] = {"n": len(js), "closed_at_N": sum(j["closed_at_N"] for j in js) / len(js), "after": dict(collections.Counter(j["after"] for j in js))}
with open(f"{a.out}/gens_{a.tag}.jsonl", "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
with open(f"{a.out}/reads_{a.tag}.jsonl", "w") as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump(summ, open(f"{a.out}/summary_{a.tag}.json", "w"), indent=1)
log(f"metrics saved, {time.time() - t0:.0f}s; examples after <im_end>: {[j['after_text'][:40] for j in jobs if j['after'] == 'text'][:4]}")

# ---- 4. pixels for a contact sheet (first sample of a subset)
if not a.no_decode:
    try:
        from tok.mm_autoencoder import MMAutoEncoder
        vt = MMAutoEncoder(ar_path=hf_hub_download("csuhan/TA-Tok", "ar_dtok_lp_512px.pth"), encoder_path=hf_hub_download("csuhan/TA-Tok", "ta_tok.pth"),
                           decoder_path=hf_hub_download("peizesun/llamagen_t2i", "vq_ds16_t2i.pt"), encoder_args={"input_type": "rec"}, decoder_args={}).eval().to(dtype=torch.bfloat16, device=dev)
        pick = [j for j in jobs if j["k"] == 0 and (j["family"] in ("natural", "letter", "count") or j["prompt"].split()[1] in ("red", "blue", "green"))]
        for n, j in enumerate(pick):
            vt.ar_model.cls_token_num = N[j["scale"]]; vt.encoder.pool_scale = j["scale"] + 1
            x = vt.decode_from_encoder_indices(torch.tensor(j["codes"]).unsqueeze(0).to(dev), {"cfg_scale": 4.0})
            Image.fromarray(x[0].numpy()).resize((256, 256), Image.BICUBIC).save(f"{a.out}/img_{a.tag}/{j['id']}.png")
            if n % 10 == 0:
                log(f"decoded {n + 1}/{len(pick)} {time.time() - t0:.0f}s")
    except Exception as e:
        import traceback; traceback.print_exc(); log("DECODE FAILED:", repr(e)[:200])
log("DONE")
