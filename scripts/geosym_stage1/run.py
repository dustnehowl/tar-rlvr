"""GeoSym Stage 1 — step 2: base Tar-7B (no LoRA, no training), six conditions on the same problems.

All conditions use the same user text:  NEUTRAL instruction + "\n" + question   (the "<image>\n" prefix of GeoSym removed).
  text_only      assistant turn starts empty.
  oracle_S2/S0   assistant turn starts with <im_start><S2|S0> + the problem's own rendered diagram tokens + <im_end> + BRIDGE.
  corrupt        same as oracle_S0 but another problem's diagram (S0).      corrupt_S2: same with S2.
  input_image    user turn = diagram tokens (bare <I..>, S0) + "\n" + user text  (Tar's understanding format); assistant starts empty.
  input_corrupt  same with another problem's diagram.
<im_start> is banned during generation in every condition (the base model otherwise opens an image and stops).
BRIDGE is the Stage 1 bridge. Budget = 768 new tokens after the prefix. greedy = pass@1, sampled = 8 samples at T 0.8 (top-p 1).

  CUDA_VISIBLE_DEVICES=1 python run.py --run ~/geosym_stage1/run --conds text_only,oracle_S2 --kinds greedy,sampled
"""
import argparse, json, os, time
import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

NEUTRAL = "Please reason step by step, and put your final answer within \\boxed{}."
BRIDGE = "\nNow, reasoning step by step with the help of the sketch:\n\nStep 1:"
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--conds", required=True); ap.add_argument("--kinds", default="greedy,sampled")
ap.add_argument("--G", type=int, default=8); ap.add_argument("--temperature", type=float, default=0.8); ap.add_argument("--max-new", type=int, default=768)
ap.add_argument("--bs", type=int, default=64); ap.add_argument("--bs-s0", type=int, default=32); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--model", default="csuhan/Tar-7B-v0.1")
a = ap.parse_args()
a.run = os.path.expanduser(a.run)
rows = [json.loads(l) for l in open(f"{a.run}/problems.jsonl")]
by = {r["pid"]: r for r in rows}
if a.limit:
    rows = rows[:a.limit]
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
model = Qwen2ForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
I0 = tok.convert_tokens_to_ids("<I0>"); IM_START = tok.convert_tokens_to_ids("<im_start>"); EOT = tok.convert_tokens_to_ids("<|im_end|>")
assert tok.convert_ids_to_tokens(I0 + 65535) == "<I65535>"


def itoks(codes):
    return "".join(f"<I{c}>" for c in codes)


def prompt(r, cond):
    text = f"{NEUTRAL}\n{r['question']}"
    o = by[r["corrupt_pid"]]
    user, pre = text, ""
    if cond == "oracle_S2":
        pre = f"<im_start><S2>{itoks(r['s2'])}<im_end>{BRIDGE}"
    elif cond == "oracle_S0":
        pre = f"<im_start><S0>{itoks(r['s0'])}<im_end>{BRIDGE}"
    elif cond == "corrupt":
        pre = f"<im_start><S0>{itoks(o['s0'])}<im_end>{BRIDGE}"
    elif cond == "corrupt_S2":
        pre = f"<im_start><S2>{itoks(o['s2'])}<im_end>{BRIDGE}"
    elif cond == "text_bridge":
        pre = BRIDGE
    elif cond == "input_image":
        user = f"{itoks(r['s0'])}\n{text}"
    elif cond == "input_corrupt":
        user = f"{itoks(o['s0'])}\n{text}"
    else:
        assert cond == "text_only", cond
    return tok.apply_chat_template([{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True) + pre


for cond in a.conds.split(","):
    for kind in a.kinds.split(","):
        out = f"{a.run}/gen_{cond}_{kind}.jsonl"
        done = {(j["pid"], j["sample"]) for j in map(json.loads, open(out))} if os.path.exists(out) else set()
        G = 1 if kind == "greedy" else a.G
        items = [(r, g) for r in rows for g in range(G) if (r["pid"], g) not in done]
        bs = a.bs_s0 if ("S0" in cond or cond in ("corrupt", "input_image", "input_corrupt")) else a.bs
        t0 = time.time()
        torch.manual_seed(1234 + sum(map(ord, cond)))
        with open(out, "a") as f:
            for s in range(0, len(items), bs):
                ch = items[s:s + bs]
                enc = tok([prompt(r, cond) for r, _ in ch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                kw = dict(do_sample=False) if kind == "greedy" else dict(do_sample=True, temperature=a.temperature, top_p=1.0, top_k=0)
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=a.max_new, eos_token_id=EOT, pad_token_id=tok.pad_token_id, suppress_tokens=[IM_START], **kw)
                for (r, gi), row in zip(ch, g[:, enc.input_ids.shape[1]:].tolist()):
                    ended = EOT in row
                    row = row[:row.index(EOT)] if ended else [t for t in row if t != tok.pad_token_id]
                    f.write(json.dumps({"pid": r["pid"], "cond": cond, "kind": kind, "sample": gi, "n_tokens": len(row), "ended": ended,
                                        "n_image_tokens": sum(I0 <= t < I0 + 65536 for t in row), "text": tok.decode(row)}) + "\n")
                f.flush()
                print(f"[{cond}/{kind}] {min(s + bs, len(items))}/{len(items)}  {time.time() - t0:.0f}s  peakGiB {torch.cuda.max_memory_allocated() / 2**30:.0f}", flush=True)
print("ALLDONE", flush=True)
