"""GeoSym Stage 1 — step 4b (Qwen3-VL-8B-Instruct, run in an environment whose transformers knows qwen3_vl).
  solve  : text-only solving of the 300 problems (same NEUTRAL instruction, greedy, --max-new tokens; 1024 cut off most answers, the reported run uses 4096 with --suffix _4k) -> gen_qwen3vl_text_greedy.jsonl
           and the original GeoSym setting (diagram + text)                                        -> gen_qwen3vl_image_greedy.jsonl
  labels : read point labels from the round-trip image variants -> roundtrip/labels.jsonl

  CUDA_VISIBLE_DEVICES=2 ~/unified_qwen_gen/.venv/bin/python vlm.py --run ~/geosym_stage1/run --do solve,labels
"""
import argparse, json, os, re
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

NEUTRAL = "Please reason step by step, and put your final answer within \\boxed{}."
LABELQ = "List every point label written in this geometry diagram (letters such as A, B, O1, M2). Answer with a comma-separated list only."
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--do", default="solve,labels"); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--max-new", type=int, default=1024); ap.add_argument("--suffix", default=""); ap.add_argument("--only", default="text,image"); ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=0)
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
a = ap.parse_args(); a.run = os.path.expanduser(a.run)
rows = [json.loads(l) for l in open(f"{a.run}/problems.jsonl")]
part = f".part{a.start}" if a.end else ""   # --start/--end: one shard, written to its own file (concatenate afterwards)
all_rows = rows
if a.end:
    rows = rows[a.start:a.end]
proc = AutoProcessor.from_pretrained(a.model); proc.tokenizer.padding_side = "left"
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()


def gen(msgs, max_new):
    enc = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
    g = g[:, enc["input_ids"].shape[1]:]
    eos = {proc.tokenizer.eos_token_id, proc.tokenizer.pad_token_id, proc.tokenizer.convert_tokens_to_ids("<|im_end|>")}
    outs = []
    for row in g.tolist():
        cut = next((i for i, t in enumerate(row) if t in eos), len(row))
        outs.append((proc.tokenizer.decode(row[:cut], skip_special_tokens=True), cut, cut < len(row)))
    return outs


if "solve" in a.do:
    for base in ("qwen3vl_text", "qwen3vl_image"):
        cond = base + a.suffix
        if base.split("_")[1] not in a.only.split(","):
            continue
        out = f"{a.run}/gen_{cond}_greedy.jsonl{part}"
        if os.path.exists(out) and sum(1 for _ in open(out)) == len(rows):
            continue
        bs = a.bs if base == "qwen3vl_text" else max(4, a.bs // 2)
        with open(out, "w") as f:
            for s in range(0, len(rows), bs):
                ch = rows[s:s + bs]
                msgs = [[{"role": "user", "content": ([{"type": "image", "image": Image.open(f"{a.run}/images/{r['pid']}.png").convert("RGB")}] if base == "qwen3vl_image" else [])
                          + [{"type": "text", "text": f"{NEUTRAL}\n{r['question']}"}]}] for r in ch]
                for r, (t, n, e) in zip(ch, gen(msgs, a.max_new)):
                    f.write(json.dumps({"pid": r["pid"], "cond": cond, "kind": "greedy", "sample": 0, "n_tokens": n, "ended": e, "n_image_tokens": 0, "text": t}) + "\n")
                f.flush(); print(cond, min(s + bs, len(rows)), flush=True)

if "labels" in a.do:
    rt = f"{a.run}/roundtrip"; pids = json.load(open(f"{rt}/pids.json")); by = {r["pid"]: r for r in rows}
    LAB = re.compile(r"(?<![A-Za-z0-9])((?:[A-Z]\d*)+)(?![A-Za-z0-9])")

    def labels(s):
        return sorted({m for w in LAB.findall(s) for m in re.findall(r"[A-Z]\d*", w)})

    with open(f"{rt}/labels.jsonl", "w") as f:
        for v in ("orig", "w800", "w512", "w384", "w256", "w192", "w128", "sq384", "rtS0", "rtS2"):
            for s in range(0, len(pids), 6):
                ch = pids[s:s + 6]
                msgs = [[{"role": "user", "content": [{"type": "image", "image": Image.open(f"{rt}/{p}_{v}.png").convert("RGB")}, {"type": "text", "text": LABELQ}]}] for p in ch]
                for p, (t, n, e) in zip(ch, gen(msgs, 96)):
                    gold = labels(by[p]["question"]); got = labels(t)
                    f.write(json.dumps({"pid": p, "variant": v, "gold": gold, "read": got, "raw": t[:200], "recall": len(set(gold) & set(got)) / max(len(gold), 1),
                                        "precision": len(set(gold) & set(got)) / max(len(got), 1)}) + "\n")
            f.flush(); print("labels", v, flush=True)
print("ALLDONE", flush=True)
