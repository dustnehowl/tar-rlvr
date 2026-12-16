"""Upload a finished sft_read.py run to W&B from its log and summaries.
  python sft_wandb_upload.py sft --entity dustnehowl --project tar-rlvr-sft --name read-sft-vqa-r32-250
Train loss is the 25-step mean printed in run.log. Evaluations are logged at step 0 (base) and at the last step (sft).
"""
import argparse, json, re
import wandb
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--entity", default="dustnehowl")
ap.add_argument("--project", default="tar-rlvr-sft"); ap.add_argument("--name", default="read-sft")
a = ap.parse_args()
log = open(f"{a.out}/run.log").read()
steps = [(int(s), float(l), float(t)) for s, l, t in re.findall(r"step (\d+)/\d+ loss ([\d.]+)\s+(\d+)s", log)]
last = steps[-1][0]
cfg = dict(model="csuhan/Tar-7B-v0.1", data="merve/vqav2-small validation-00000-of-00007 (yes/no capped at 20%)", n_train=2144, n_val=200,
           lora_rank=32, lora_alpha=64, lora_targets="q,k,v,o,gate,up,down", lr=1e-4, warmup_steps=20, batch=4, grad_accum=2, steps=last,
           loss_on="tokens after <im_end> only", image_scales="S0/S2 50:50", script="scripts/probe_read/sft_read.py")
run = wandb.init(entity=a.entity, project=a.project, name=a.name, config=cfg, tags=["read-sft", "probe"])
wandb.define_metric("train_step"); wandb.define_metric("*", step_metric="train_step")


def flat(tag):
    s = json.load(open(f"{a.out}/summary_{tag}.json")); o = {}
    for k, v in s.items():
        if k == "tag":
            continue
        if isinstance(v, dict):
            for kk, vv in v.items():
                o[f"{k}/{kk}"] = vv
            if k.startswith("probe/"):
                o[f"{k}/mean4"] = sum(v[f] for f in ("count", "color", "shape", "letter_ci")) / 4   # letter scored ignoring case (sft_rescore.py)
        else:
            o[k] = v
    return o


base, sft = flat("base"), flat("sft")
wandb.log({"train_step": 0, **base})
for s, l, t in steps:
    wandb.log({"train_step": s, "train/loss_25step_mean": l, "train/seconds": t})
wandb.log({"train_step": last, **sft})
keys = [k for k in sft if isinstance(sft[k], (int, float)) and not k.startswith(("probe_kind", "vqa_kind"))]
wandb.log({"train_step": last, "before_after": wandb.Table(columns=["metric", "base", "sft"], data=[[k, base.get(k), sft[k]] for k in sorted(keys)])})
for k in keys:
    run.summary[f"final/{k}"] = sft[k]; run.summary[f"base/{k}"] = base.get(k)
print("url:", run.url)
run.finish()
