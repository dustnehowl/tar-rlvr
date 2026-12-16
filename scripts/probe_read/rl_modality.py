"""Mixed-task GRPO on Tar-7B (PyTorch, one GPU) with a final-modality reward.

  R = R_task + lam * R_modality          (advantage = (R - group mean) / (group std + 1e-4), group = G samples of one prompt)

  text task  (GSM8K, or --text-task geosym: geometry word problems without the diagram):
  text task            : R_task = final \\boxed{} number is right.          R_modality = ends (EOS) with text after the last image token
  image task (t2i)     : R_task = judge reads the drawn attributes right.   R_modality = ends (EOS) right after a well-formed image block
  Nothing rewards or penalises drawing in the middle of a text-task answer.
  judge = the frozen base model (adapter off) reading the image tokens in the user turn.

  CUDA_VISIBLE_DEVICES=0 python rl_modality.py --name rl-sft-lam0.2 --init sft/adapter --lam 0.2
  CUDA_VISIBLE_DEVICES=2 python rl_modality.py --name rl-base-lam0.2 --lam 0.2
"""
import argparse, collections, glob, json, os, random, re, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--init", default=""); ap.add_argument("--lam", type=float, default=0.2)
ap.add_argument("--updates", type=int, default=120); ap.add_argument("--n-text", type=int, default=4); ap.add_argument("--n-image", type=int, default=4)
ap.add_argument("--G", type=int, default=8); ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--temp", type=float, default=0.8)
ap.add_argument("--max-new", type=int, default=384); ap.add_argument("--chunk", type=int, default=8); ap.add_argument("--eval-every", type=int, default=30)
ap.add_argument("--n-eval-text", type=int, default=64); ap.add_argument("--out", default="rl"); ap.add_argument("--model", default="csuhan/Tar-7B-v0.1")
ap.add_argument("--text-task", default="gsm8k", choices=["gsm8k", "geosym"]); ap.add_argument("--geosym", default="rl/geosym_int_text.json")
ap.add_argument("--wandb", default="klue-re/TAR-RLVR"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
import torch
import pyarrow.parquet as pq
from transformers import AutoTokenizer, Qwen2ForCausalLM
from peft import LoraConfig, PeftModel, get_peft_model
torch.manual_seed(a.seed); rng = random.Random(a.seed); dev = "cuda"
OUT = f"{a.out}/{a.name}"; os.makedirs(OUT, exist_ok=True)
log = lambda *x: print(f"[rl:{a.name}]", *x, flush=True)
SYSTEM = "You are a helpful assistant."; INSTR = "Please reason step by step, and put your final answer within \\boxed{}."
N_IMG = 81

# ------------------------------------------------------------------ tasks
gold = lambda s: re.search(r"####\s*(.+?)\s*$", s, re.S).group(1).replace(",", "").strip()
gdir = os.path.expanduser("~/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/")
tr = pq.read_table(glob.glob(gdir + "train-*.parquet")[0]).to_pylist(); te = pq.read_table(glob.glob(gdir + "test-*.parquet")[0]).to_pylist()
text_train = [{"task": "text", "prompt": f"{INSTR}\n{r['question']}", "gold": gold(r["answer"])} for r in tr]
text_eval = [{"task": "text", "prompt": f"{INSTR}\n{r['question']}", "gold": gold(r["answer"])} for r in te[:a.n_eval_text]]
if a.text_task == "geosym":   # GeoSym127K entry split, integer answers, the diagram is NOT given: text-only question describing the construction
    gs = json.load(open(a.geosym))
    text_train = [{"task": "text", "prompt": f"{INSTR}\n{r['question']}", "gold": r["gold"]} for r in gs["train"]]
    text_eval = [{"task": "text", "prompt": f"{INSTR}\n{r['question']}", "gold": r["gold"]} for r in gs["eval"][:a.n_eval_text]]
COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]; SHAPES = ["circle", "square", "triangle", "star"]; NUM = ["One", "Two", "Three", "Four"]
Q = {"color": "What colour is the shape? Answer with one word: red, blue, green, yellow, purple, orange.",
     "shape": "What shape is shown? Answer with one word: circle, square, triangle, star.",
     "letter": "Which capital letter is shown in the image? Answer with the letter only.",
     "count": "How many black circles are in the image? Answer with a single number."}
TPL = ["{} on a white background.", "Draw {}.", "An image of {}."]
img_train, img_eval = [], []
for ci, c in enumerate(COLORS):
    for si, s in enumerate(SHAPES):
        held = (ci + si) % 4 == 0   # 6 colour-shape pairs never seen in training
        for t in TPL:
            (img_eval if held else img_train).append({"task": "image", "prompt": t.format(f"a {c} {s}").capitalize() if t.startswith("{}") else t.format(f"a {c} {s}"), "truth": {"color": c, "shape": s}})
for L in "ABCDEFGH":
    for t in TPL:
        (img_eval if L in "DH" else img_train).append({"task": "image", "prompt": (t.format(f"the capital letter {L} in black")), "truth": {"letter": L}})
for i, w in enumerate(NUM):
    for t in TPL:
        p = t.format(f"{w.lower()} black circle{'s' if i else ''}")
        img_train.append({"task": "image", "prompt": p[0].upper() + p[1:], "truth": {"count": str(i + 1)}})
img_eval = [x for x in img_eval]
NAN = float("nan")   # --n-image 0: no drawing prompts in training (the drawing task is then evaluation-only)
log(f"text train {len(text_train)} eval {len(text_eval)} | image train {len(img_train)} eval {len(img_eval)}")

# ------------------------------------------------------------------ model
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
base = Qwen2ForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev)
if a.init:
    model = PeftModel.from_pretrained(base, a.init, is_trainable=True)
else:
    model = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, task_type="CAUSAL_LM",
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
T = tok.convert_tokens_to_ids
IM_START, IM_END, I0, EOT = T("<im_start>"), T("<im_end>"), T("<I0>"), T("<|im_end|>")
S_IDS = [T("<S0>"), T("<S1>"), T("<S2>")]; BAN = [T("<S0>"), T("<S1>")]   # images are always S2 (81 tokens)
is_vis = lambda t: I0 <= t < I0 + 65536
chat = lambda user, prefix="": tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True) + prefix


@torch.no_grad()
def rollout(prompts, sample=True, max_new=None, bs=64):
    """-> list of (token ids without EOS/pad, ended_with_eos)"""
    model.eval(); out = []
    for s in range(0, len(prompts), bs):
        enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        kw = dict(do_sample=True, temperature=a.temp, top_k=0, top_p=1.0) if sample else dict(do_sample=False)
        g = model.generate(**enc, max_new_tokens=max_new or a.max_new, pad_token_id=tok.pad_token_id, eos_token_id=EOT, suppress_tokens=BAN, **kw)
        for row in g[:, enc.input_ids.shape[1]:].tolist():
            if EOT in row:
                out.append((row[:row.index(EOT)], True))
            else:
                out.append(([t for t in row if t != tok.pad_token_id], False))
    return out


def blocks(ids):
    """image blocks as (start, end_exclusive, n_visual, well_formed)"""
    res, i = [], 0
    while i < len(ids):
        if ids[i] == IM_START:
            j = i + 1
            if j < len(ids) and ids[j] in S_IDS:
                j += 1
            k = j
            while k < len(ids) and is_vis(ids[k]):
                k += 1
            closed = k < len(ids) and ids[k] == IM_END
            res.append((i, k + 1 if closed else k, k - j, closed and k - j == N_IMG and ids[i + 1:i + 2] == [S_IDS[2]], j))
            i = k + 1 if closed else max(k, i + 1)
        else:
            i += 1
    return res


def text_of(ids):
    return tok.decode([t for t in ids if not (is_vis(t) or t in (IM_START, IM_END) or t in S_IDS)], skip_special_tokens=True)


def show(ids):
    s = tok.decode(ids, skip_special_tokens=False)
    return re.sub(r"(?:<I\d+>)+", lambda m: f"<I×{m.group(0).count('<I')}>", s)


def boxed_last(text):
    out, i = None, 0
    for m in re.finditer(r"\\boxed\s*\{", text):
        d, j = 1, m.end()
        while j < len(text) and d:
            d += text[j] == "{"; d -= text[j] == "}"; j += 1
        if d == 0:
            out = text[m.end():j - 1]
    return out


def num(s):
    if s is None:
        return None
    s = re.sub(r"\\text\{[^}]*\}|\\%|[$,%]|\\!|\\ ", "", s)
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[-1]) if m else None


WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}


def predict(fam, t):
    t = t.strip()
    if fam == "count":
        m = re.search(r"\d+|\b(one|two|three|four|five|six)\b", t.lower()); return None if not m else WORDS.get(m.group(0), m.group(0))
    if fam in ("color", "shape"):
        opts = COLORS if fam == "color" else SHAPES
        hits = [(t.lower().find(o), o) for o in opts if o in t.lower()]; return min(hits)[1] if hits else None
    m = re.findall(r"(?<![A-Za-z])[A-Za-z](?![A-Za-z])", t); return m[0].upper() if m else None


@torch.no_grad()
def judge(reqs):
    """reqs: list of (codes, family) -> predicted attribute, read by the frozen base model in the user turn"""
    if not reqs:
        return []
    ps = [chat("".join(f"<I{c}>" for c in codes) + "\n" + Q[f]) for codes, f in reqs]
    with model.disable_adapter():
        outs = rollout(ps, sample=False, max_new=8)
    return [predict(f, tok.decode(ids, skip_special_tokens=True)) for (ids, _), (_, f) in zip(outs, reqs)]


def score(items, comps):
    """-> list of dicts with r_task, r_mod and diagnostics"""
    res, reqs, where = [], [], []
    for it, (ids, ended) in zip(items, comps):
        bl = blocks(ids); last_img_tok = max([i for i, t in enumerate(ids) if is_vis(t) or t in (IM_START, IM_END) or t in S_IDS], default=-1)
        tail = tok.decode(ids[last_img_tok + 1:], skip_special_tokens=True).strip()
        d = {"task": it["task"], "ended": ended, "n_tokens": len(ids), "n_blocks": len(bl), "drew": len(bl) > 0, "malformed": any(not b[3] for b in bl),
             "text_after_image": bool(bl) and bool(tail), "r_task": 0.0}
        if it["task"] == "text":
            d["r_mod"] = float(ended and bool(tail))
            v = num(boxed_last(text_of(ids)))
            d["r_task"] = float(ended and v is not None and abs(v - float(it["gold"])) < 1e-6)
        else:
            d["r_mod"] = float(ended and bool(bl) and bl[-1][3] and bl[-1][1] == len(ids))
            good = [b for b in bl if b[3]]
            if good and ended:
                codes = [t - I0 for t in ids[good[-1][4]:good[-1][4] + N_IMG]]
                for f in it["truth"]:
                    reqs.append((codes, f)); where.append((len(res), f))
        res.append(d)
    preds = judge(reqs); hit = collections.defaultdict(list)
    for (i, f), p in zip(where, preds):
        hit[i].append(p == items[i]["truth"][f])
    for i, h in hit.items():
        res[i]["r_task"] = sum(h) / len(h)
    return res


def agg(sc, prefix):
    o = {}
    for task in ("text", "image"):
        x = [s for s in sc if s["task"] == task]
        if not x:
            continue
        for k in ("r_task", "r_mod", "ended", "drew", "malformed", "text_after_image", "n_tokens"):
            o[f"{prefix}/{task}/{k}"] = sum(float(s[k]) for s in x) / len(x)
    return o


def evaluate(step):
    t0 = time.time()
    c1 = rollout([chat(it["prompt"]) for it in text_eval], sample=False); s1 = score(text_eval, c1)
    torch.manual_seed(1234); c2 = rollout([chat(it["prompt"]) for it in img_eval], sample=True, max_new=160); s2 = score(img_eval, c2)
    torch.manual_seed(a.seed + 7919 * (step + 1))
    o = agg(s1 + s2, "eval"); o["eval/seconds"] = time.time() - t0
    with open(f"{OUT}/eval_samples.jsonl", "a") as f:
        for it, (ids, e), s in list(zip(text_eval, c1, s1))[:8] + list(zip(img_eval, c2, s2))[:12]:
            f.write(json.dumps({"step": step, "prompt": it["prompt"][-120:], "completion": show(ids)[-600:], **s}, ensure_ascii=False) + "\n")
    log(f"eval@{step}: " + "  ".join(f"{k.split('/', 1)[1]}={v:.3f}" for k, v in o.items() if k.endswith(("r_task", "r_mod", "drew", "text_after_image", "malformed"))))
    return o


import wandb
run = wandb.init(entity=a.wandb.split("/")[0], project=a.wandb.split("/")[1], name=a.name, config=vars(a), tags=["rl-modality"]) if a.wandb else None
logw = lambda d, step: (run.log({"update": step, **d}) if run else None)
if run:
    wandb.define_metric("update"); wandb.define_metric("*", step_metric="update")
hist = open(f"{OUT}/history.jsonl", "a")
ev = evaluate(0); logw(ev, 0); hist.write(json.dumps({"update": 0, **ev}) + "\n"); hist.flush()

# ------------------------------------------------------------------ GRPO
t_start = time.time()
for u in range(1, a.updates + 1):
    t0 = time.time()
    items = rng.sample(text_train, a.n_text) + rng.sample(img_train, a.n_image)
    flat = [it for it in items for _ in range(a.G)]
    prompts = [chat(it["prompt"]) for it in flat]
    comps = rollout(prompts); t_roll = time.time() - t0
    sc = score(flat, comps); R = torch.tensor([s["r_task"] + a.lam * s["r_mod"] for s in sc]).view(len(items), a.G)
    adv = ((R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-4)).view(-1)
    adv[(R.std(1, keepdim=True) < 1e-8).expand_as(R).reshape(-1)] = 0.0
    # --- policy gradient (on-policy, one step per batch: the PPO ratio is 1, so no clipping term)
    model.train(); opt.zero_grad(set_to_none=True)
    seqs = []
    for p, (ids, ended), A in zip(prompts, comps, adv.tolist()):
        if A != 0.0 and ids:
            seqs.append((tok(p, add_special_tokens=False).input_ids, ids + ([EOT] if ended else []), A))
    n_tok = sum(len(c) for _, c, _ in seqs); loss_val = 0.0
    seqs.sort(key=lambda x: len(x[0]) + len(x[1]))
    for s in range(0, len(seqs), a.chunk):
        ch = seqs[s:s + a.chunk]; L = max(len(p) + len(c) for p, c, _ in ch)
        ids_t = torch.full((len(ch), L), tok.pad_token_id); att = torch.zeros((len(ch), L), dtype=torch.long); tgt = torch.full((len(ch), L), -100); w = torch.zeros(len(ch))
        for i, (p, c, A) in enumerate(ch):
            n = len(p) + len(c); ids_t[i, :n] = torch.tensor(p + c); att[i, :n] = 1; tgt[i, len(p):n] = torch.tensor(c); w[i] = A
        lg = model(input_ids=ids_t.to(dev), attention_mask=att.to(dev)).logits[:, :-1].float()
        lg[..., BAN] = float("-inf")
        lp = torch.log_softmax(lg, -1); t = tgt[:, 1:].to(dev); m = t != -100
        tok_lp = lp.gather(-1, t.clamp(min=0).unsqueeze(-1)).squeeze(-1) * m
        loss = -(tok_lp.sum(1) * w.to(dev)).sum() / max(n_tok, 1)
        loss.backward(); loss_val += loss.item(); del lg, lp, loss
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item() if seqs else 0.0
    opt.step()
    d = agg(sc, "train"); d.update({"train/reward": R.mean().item(), "train/loss": loss_val, "train/grad_norm": gn, "train/seqs_with_signal": len(seqs),
                                    "time/rollout_s": t_roll, "time/update_s": time.time() - t0})
    if u % 5 == 0 or u == 1:
        log(f"u{u} {time.time() - t_start:.0f}s R={d['train/reward']:.3f} text[task {d['train/text/r_task']:.2f} mod {d['train/text/r_mod']:.2f} drew {d['train/text/drew']:.2f} text_after_img {d.get('train/text/text_after_image', NAN):.2f}] "
            f"image[task {d.get('train/image/r_task', NAN):.2f} mod {d.get('train/image/r_mod', NAN):.2f} text_after {d.get('train/image/text_after_image', NAN):.2f} malformed {d.get('train/image/malformed', NAN):.2f}] "
            f"upd {d['time/update_s']:.0f}s peakGiB {torch.cuda.max_memory_allocated() / 2**30:.0f}")
    if u % 10 == 0 or u == 1:
        with open(f"{OUT}/train_samples.jsonl", "a") as f:
            for g in range(len(items)):
                i = g * a.G
                f.write(json.dumps({"update": u, "prompt": flat[i]["prompt"][-120:], "completion": show(comps[i][0])[-600:], **sc[i]}, ensure_ascii=False) + "\n")
    if u % a.eval_every == 0 or u == a.updates:
        d.update(evaluate(u))
    logw(d, u); hist.write(json.dumps({"update": u, **d}) + "\n"); hist.flush()
model.save_pretrained(f"{OUT}/adapter")
if run:
    run.finish()
log("DONE")
