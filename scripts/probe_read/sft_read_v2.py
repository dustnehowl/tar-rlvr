"""Reading SFT v2 = sft_read.py + draw-only samples, so that what follows a closed image depends on the request.

  read sample (VQA, as in v1)      user: question          assistant: <image> \n answer <|im_end|>
  draw sample (Flickr8k captions)  user: caption           assistant: <image> <|im_end|>
Loss: the image-closing token <im_end> and everything after it (v2), or only what follows <im_end> (--no-imend-loss, v3).
Never on <im_start>, <S*>, or the image tokens.
Extra evaluation: t2i behaviour (free start, closing at N, what follows the image).

  CUDA_VISIBLE_DEVICES=2 python sft_read_v2.py --out sft2 --vqa-cache sft/vqa_codes.jsonl

--- v1 docstring ---
Quick feasibility test: can a short LoRA SFT make Tar-7B read an image that sits in its OWN (assistant) turn?

Training sample (general VQA, merve/vqav2-small shard 0; nothing from the probes):
  system: You are a helpful assistant.
  user:   {question}\nAnswer the question using a single word or phrase.
  assistant: <im_start><S{0|2}>{GT image tokens}<im_end>\n{answer}<|im_end|>
Loss only on the tokens after <im_end> ("\n", answer, <|im_end|>). No loss on <im_start>, <S*>, image tokens:
the decision to draw and the drawing itself are not trained.

Evaluated before (base) and after SFT, same code:
  probes (out/probes.jsonl, 200 synthetic images, 5 families): user_bare, asst_free (wrapped image as assistant prefix,
      nothing after it, no banned tokens), asst_bridge (the earlier condition C)
  held-out VQA (200): user_bare_S2, asst_free_S2, asst_free_S0, no_image
  draw propensity: 100 GSM8K test questions, plain prompt: P(<im_start>) at the first assistant token, and whether a
      greedy 48-token continuation contains <im_start>

  CUDA_VISIBLE_DEVICES=7 python sft_read.py --out sft
"""
import argparse, collections, glob, io, json, math, os, random, re, string, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="sft"); ap.add_argument("--probes", default="out/probes.jsonl")
ap.add_argument("--tar-root", default=os.path.expanduser("~/Tar")); ap.add_argument("--model", default="csuhan/Tar-7B-v0.1")
ap.add_argument("--no-imend-loss", action="store_true"); ap.add_argument("--draw-cache", default="")
ap.add_argument("--vqa-cache", default=""); ap.add_argument("--draw-frac", type=float, default=0.5)
ap.add_argument("--steps", type=int, default=320); ap.add_argument("--bs", type=int, default=4); ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--mem-frac", type=float, default=0.39); ap.add_argument("--n-val", type=int, default=200)
a = ap.parse_args()
sys.path.insert(0, a.tar_root)
import torch
torch.cuda.set_per_process_memory_fraction(a.mem_frac)
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import hf_hub_download
from torchvision.transforms.functional import to_tensor
from transformers import AutoTokenizer, Qwen2ForCausalLM
from peft import LoraConfig, get_peft_model
import easydict
torch.serialization.add_safe_globals([easydict.EasyDict])
dev = "cuda"; SYSTEM = "You are a helpful assistant."; SUF = "\nAnswer the question using a single word or phrase."
BRIDGE = "\nLooking at the image, the answer is"
log = lambda *x: print("[sft]", *x, flush=True)

# ---------------------------------------------------------------- data: VQA rows + TA-Tok codes (cached)
cache = a.vqa_cache or f"{a.out}/vqa_codes.jsonl"
if not os.path.exists(cache):
    from tok.ta_tok import TextAlignedTokenizer
    vt = TextAlignedTokenizer.from_checkpoint(hf_hub_download("csuhan/TA-Tok", "ta_tok.pth"), load_teacher=False, input_type="indices").to(dev).eval()
    rows = pq.read_table(f"{a.out}/data/data/validation-00000-of-00007.parquet").to_pylist()
    rng = random.Random(0); rng.shuffle(rows)
    yn = 0; keep = []
    for r in rows:   # VQAv2 is ~40% yes/no; cap it so "yes" is not a free answer
        if r["multiple_choice_answer"] in ("yes", "no"):
            if yn >= 0.2 * (len(keep) + 1):
                continue
            yn += 1
        keep.append(r)
    with open(cache, "w") as f, torch.no_grad():
        for i, r in enumerate(keep):
            im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").resize((384, 384), Image.BICUBIC)
            x = to_tensor(im).unsqueeze(0).to(dev)
            rec = {"id": f"vqa_{i:05d}", "question": r["question"], "answer": r["multiple_choice_answer"]}
            for s in (0, 2):
                rec[f"s{s}"] = [int(c) for c in vt.encode(x, pool_scale=s + 1)["bottleneck_rep"][0].flatten().cpu().tolist()]
            f.write(json.dumps(rec) + "\n")
    log(f"encoded {len(keep)} VQA rows ({yn} yes/no)")
    del vt; torch.cuda.empty_cache()
# draw-only data: Flickr8k test split (1000 photos, 5 captions each), tokens cached
dcache = a.draw_cache or f"{a.out}/flickr_codes.jsonl"
if not os.path.exists(dcache):
    from tok.ta_tok import TextAlignedTokenizer
    torch.set_num_threads(8)
    vt = TextAlignedTokenizer.from_checkpoint(hf_hub_download("csuhan/TA-Tok", "ta_tok.pth"), load_teacher=False, input_type="indices").to(dev).eval()
    rows = pq.read_table(glob.glob(f"{a.out}/data/data/test-*.parquet")[0]).to_pylist()
    with open(dcache, "w") as f, torch.no_grad():
        for s0 in range(0, len(rows), 16):
            ch = rows[s0:s0 + 16]
            x = torch.stack([to_tensor(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").resize((384, 384), Image.BICUBIC)) for r in ch]).to(dev)
            codes = {s: vt.encode(x, pool_scale=s + 1)["bottleneck_rep"].flatten(1).cpu().tolist() for s in (0, 2)}
            for i, r in enumerate(ch):
                f.write(json.dumps({"id": f"flickr_{s0 + i:04d}", "captions": [r[f"caption_{k}"].strip().rstrip(" .") for k in range(5)],
                                    "s0": codes[0][i], "s2": codes[2][i]}) + "\n")
    log(f"encoded {len(rows)} Flickr8k images")
    del vt; torch.cuda.empty_cache()
draw = [json.loads(l) for l in open(dcache)]
assert len(draw[0]["s0"]) == 729 and len(draw[0]["s2"]) == 81
vqa = [json.loads(l) for l in open(cache)]
val, train = vqa[:a.n_val], vqa[a.n_val:]
probes = [json.loads(l) for l in open(a.probes)]
gsm = pq.read_table(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet"))[0]).to_pylist()[:100]
log(f"train {len(train)}  val {len(val)}  probes {len(probes)}  gsm {len(gsm)}  draw images {len(draw)}")

# ---------------------------------------------------------------- model
tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = Qwen2ForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()
IM_START = tok.convert_tokens_to_ids("<im_start>"); IM_END = tok.convert_tokens_to_ids("<im_end>"); I0 = tok.convert_tokens_to_ids("<I0>")


def chat(msgs, prefix=""):
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM}] + msgs, tokenize=False, add_generation_prompt=True) + prefix


def wrap(r, s):
    return f"<im_start><S{s}>" + "".join(f"<I{c}>" for c in r[f"s{s}"]) + "<im_end>"


def bare(r, s):
    return "".join(f"<I{c}>" for c in r[f"s{s}"])


@torch.no_grad()
def generate(prompts, max_new=32, bs=16):
    tok.padding_side = "left"; out = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for i, row in zip(idx, g[:, enc.input_ids.shape[1]:]):
            out[i] = tok.decode(row, skip_special_tokens=False).replace(tok.pad_token, "").replace("<|im_end|>", "").replace("<|endoftext|>", "")
    return out


WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}
OPTS = {"color": ["red", "blue", "green", "yellow", "purple", "orange"], "shape": ["circle", "square", "triangle", "star"]}


def predict(family, text):   # same rules as run_torch2.py
    t = re.sub(r"<[^>]+>", " ", text).strip()
    if family == "count":
        m = re.search(r"\d+|\b(one|two|three|four|five|six)\b", t.lower())
        return None if not m else WORDS.get(m.group(0), m.group(0))
    if family in OPTS:
        hits = [(t.lower().find(o), o) for o in OPTS[family] if o in t.lower()]
        return min(hits)[1] if hits else None
    if family == "letter":
        caps = re.findall(r"(?<![A-Za-z])[A-Z](?![A-Za-z])", t)   # case-sensitive, as in the probe report; see sft_rescore.py
        return caps[0] if caps else None
    t = re.sub(r"\b(and|the|answer|is|are|letters?|vertices|vertex|labels?|labeled|triangle|three)\b", " ", t, flags=re.I)
    m = re.findall(r"(?<![A-Za-z])[A-Za-z]{1,3}(?![A-Za-z])", t)
    return "".join(sorted(set("".join(m).upper())))[:6] or None


def kind(t):
    return "image tokens" if "<I" in t or "<im_start>" in t else ("empty" if not t.strip() else "text")


def norm(t):
    t = re.sub(r"<[^>]+>", " ", t).lower().strip()
    t = t.translate(str.maketrans("", "", string.punctuation))
    return " ".join(w for w in t.split() if w not in ("a", "an", "the"))


def evaluate(tag):
    model.eval(); res = {"tag": tag}; recs = []
    # --- probes
    conds = {}
    for s in (0, 2):
        conds[f"user_bare_S{s}"] = lambda r, s=s: chat([{"role": "user", "content": bare(r, s) + "\n" + r["question"]}])
        conds[f"asst_free_S{s}"] = lambda r, s=s: chat([{"role": "user", "content": r["question"]}], wrap(r, s))
        conds[f"asst_bridge_S{s}"] = lambda r, s=s: chat([{"role": "user", "content": r["question"]}], wrap(r, s) + BRIDGE)
    conds["no_image"] = lambda r: chat([{"role": "user", "content": r["question"]}])
    for c, fn in conds.items():
        outs = generate([fn(r) for r in probes])
        for r, t in zip(probes, outs):
            p = predict(r["family"], t)
            recs.append({"set": "probe", "tag": tag, "cond": c, "id": r["id"], "family": r["family"], "answer": r["answer"], "pred": p, "correct": p == r["answer"], "kind": kind(t), "text": t[:200]})
    fams = ["count", "color", "shape", "letter", "labels"]
    log(f"== {tag}: probes accuracy (n=40 per cell)\n" + "cond".ljust(20) + "".join(f.rjust(8) for f in fams) + "   outputs")
    for c in conds:
        x = [r for r in recs if r["cond"] == c]
        accs = {f: sum(r["correct"] for r in x if r["family"] == f) / 40 for f in fams}
        res[f"probe/{c}"] = accs; res[f"probe_kind/{c}"] = dict(collections.Counter(r["kind"] for r in x))
        print(c.ljust(20) + "".join(f"{accs[f]:8.3f}" for f in fams) + "   " + str(res[f"probe_kind/{c}"]), flush=True)
    # --- held-out VQA
    vc = {"no_image": lambda r: chat([{"role": "user", "content": r["question"] + SUF}]),
          "user_bare_S2": lambda r: chat([{"role": "user", "content": bare(r, 2) + "\n" + r["question"] + SUF}]),
          "user_bare_S0": lambda r: chat([{"role": "user", "content": bare(r, 0) + "\n" + r["question"] + SUF}]),
          "asst_free_S2": lambda r: chat([{"role": "user", "content": r["question"] + SUF}], wrap(r, 2)),
          "asst_free_S0": lambda r: chat([{"role": "user", "content": r["question"] + SUF}], wrap(r, 0))}
    log(f"== {tag}: held-out VQA exact match (n={len(val)})")
    for c, fn in vc.items():
        outs = generate([fn(r) for r in val], max_new=16)
        ok = [norm(t) == norm(r["answer"]) for r, t in zip(val, outs)]
        for r, t, o in zip(val, outs, ok):
            recs.append({"set": "vqa", "tag": tag, "cond": c, "id": r["id"], "answer": r["answer"], "correct": o, "kind": kind(t), "text": t[:200]})
        res[f"vqa/{c}"] = sum(ok) / len(ok); res[f"vqa_kind/{c}"] = dict(collections.Counter(kind(t) for t in outs))
        print(f"{c:20s} {res[f'vqa/{c}']:.3f}   {res[f'vqa_kind/{c}']}   e.g. " + " | ".join(f"{r['answer']}->{t[:18]!r}" for r, t in list(zip(val, outs))[:4]), flush=True)
    # --- draw propensity on plain math questions
    ps = [chat([{"role": "user", "content": r["question"]}]) for r in gsm]
    tok.padding_side = "left"; p0 = []
    with torch.no_grad():
        for s in range(0, len(ps), 16):
            enc = tok(ps[s:s + 16], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            p0 += model(**enc).logits[:, -1].float().softmax(-1)[:, IM_START].tolist()
    outs = generate(ps, max_new=48)
    res["draw/p_im_start_first_token"] = sum(p0) / len(p0); res["draw/greedy48_contains_im_start"] = sum("<im_start>" in t for t in outs) / len(outs)
    log(f"== {tag}: draw propensity on 100 GSM8K questions: mean P(<im_start>) at first token {res['draw/p_im_start_first_token']:.4f}, "
        f"greedy 48 tokens containing <im_start> {res['draw/greedy48_contains_im_start']:.2f};  e.g. {outs[0][:80]!r}")
    # --- t2i behaviour: bare prompt, nothing forced, official sampling; what does the model do after the image?
    T2I = [f"A {c} {s} on a white background." for c in ("red", "blue", "green", "yellow") for s in ("circle", "square", "triangle", "star")] + \
          ["A photo of a macaw", "A red apple on a wooden table", "A snowy mountain at sunrise", "A cup of coffee next to a laptop",
           "Two dogs playing in the snow", "A man riding a bicycle on a street", "A bar chart with three bars", "The capital letter B in black on a white background."]
    tok.padding_side = "left"; torch.manual_seed(1234); kinds = collections.Counter(); nimg = collections.Counter(); started = 0; scales = collections.Counter()
    enc = tok([chat([{"role": "user", "content": p}]) for p in T2I] * 2, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=729 + 2 + 24, do_sample=True, temperature=1.0, top_p=0.95, top_k=1200, pad_token_id=tok.pad_token_id)
    EOTS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"), tok.pad_token_id}
    for p, row in zip(T2I * 2, g[:, enc.input_ids.shape[1]:].tolist()):
        st = row[0] == IM_START; started += st
        k = 2 if st else 0
        while k < len(row) and I0 <= row[k] < I0 + 65536:
            k += 1
        n = k - 2 if st else 0; nimg[n] += 1; scales[tok.decode(row[1:2]) if st else "-"] += 1
        tail = [t for t in (row[k + 1:] if (k < len(row) and row[k] == IM_END) else row[k:]) if t != tok.pad_token_id]
        kd = "no image" if not st else ("ends" if (not tail or tail[0] in EOTS) else "text after image")
        kinds[kd] += 1
        recs.append({"set": "t2i", "tag": tag, "prompt": p, "started_image": bool(st), "n_img": n, "after": kd, "text": tok.decode([t for t in tail if t not in EOTS])[:80]})
    res["t2i/started_image"] = started / len(T2I) / 2; res["t2i/after"] = dict(kinds); res["t2i/n_img"] = dict(nimg.most_common(6)); res["t2i/scale"] = dict(scales)
    res["t2i/text_after_image"] = kinds["text after image"] / len(T2I) / 2; res["t2i/well_formed"] = (nimg[729] + nimg[81]) / len(T2I) / 2
    log(f"== {tag}: t2i (48 gens): started image {res['t2i/started_image']:.2f}; scale {dict(scales)}; n_img {res['t2i/n_img']}; after image {dict(kinds)}; "
        f"e.g. {[r['text'] for r in recs if r['set'] == 't2i' and r['after'] == 'text after image'][:4]}")
    with open(f"{a.out}/records_{tag}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(res, open(f"{a.out}/summary_{tag}.json", "w"), indent=1)
    return res


t0 = time.time()
evaluate("base")
log(f"base eval {time.time() - t0:.0f}s; peak GiB {torch.cuda.max_memory_allocated() / 2**30:.1f}")

# ---------------------------------------------------------------- LoRA SFT
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
rng = random.Random(1); EOT = tok.convert_tokens_to_ids("<|im_end|>")


def batch(rs):
    seqs = []
    for r in rs:
        s = rng.choice((0, 2))
        if "captions" in r:   # draw sample: the turn ends right after the image
            p = tok(chat([{"role": "user", "content": rng.choice(r["captions"])}], wrap(r, s)), add_special_tokens=False).input_ids
            t = [EOT]
        else:                 # read sample
            p = tok(chat([{"role": "user", "content": r["question"] + SUF}], wrap(r, s)), add_special_tokens=False).input_ids
            t = tok("\n" + r["answer"], add_special_tokens=False).input_ids + [EOT]
        assert p[-1] == IM_END
        seqs.append((p, t) if a.no_imend_loss else (p[:-1], [IM_END] + t))   # default: loss also on the closing <im_end>
    L = max(len(p) + len(t) for p, t in seqs)
    ids = torch.full((len(seqs), L), tok.pad_token_id); lab = torch.full((len(seqs), L), -100); att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (p, t) in enumerate(seqs):   # right padding for training
        n = len(p) + len(t); ids[i, :n] = torch.tensor(p + t); lab[i, len(p):n] = torch.tensor(t); att[i, :n] = 1
    return ids.to(dev), att.to(dev), lab.to(dev)


model.train(); order = []; t0 = time.time(); run = []
for step in range(1, a.steps + 1):
    for g in opt.param_groups:
        g["lr"] = a.lr * min(1.0, step / 20)
    for _ in range(a.accum):
        if len(order) < a.bs:
            order = list(range(len(train))); rng.shuffle(order)
        rs = [rng.choice(draw) if rng.random() < a.draw_frac else train[order.pop()] for _ in range(a.bs)]
        ids, att, lab = batch(rs)
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        (loss / a.accum).backward(); run.append(loss.item())
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    if step % 25 == 0 or step == 1:
        log(f"step {step}/{a.steps} loss {sum(run) / len(run):.4f}  {time.time() - t0:.0f}s  peak GiB {torch.cuda.max_memory_allocated() / 2**30:.1f}"); run = []
model.save_pretrained(f"{a.out}/adapter")
log(f"training done in {time.time() - t0:.0f}s; samples seen {a.steps * a.bs * a.accum}")
t0 = time.time()
evaluate("sft")
log(f"sft eval {time.time() - t0:.0f}s; peak GiB {torch.cuda.max_memory_allocated() / 2**30:.1f}")
log("DONE")
