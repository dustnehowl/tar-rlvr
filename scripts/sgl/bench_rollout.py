"""Rollout-only benchmark: Tunix vanilla sampler vs sglang-jax engine, same prompts, same model.

  python bench_rollout.py --engine vanilla --config configs/tpu_v6e_7b_r08_gsm8k.yaml --micro 4
  python bench_rollout.py --engine sglang  --config configs/tpu_v6e_7b_r08_gsm8k.yaml

One "update" = 8 prompts x G=16 = 128 completions, as in r08. Reports wall time per update
(after one warm-up update that pays compilation), generated tokens, and peak HBM.
LoRA is freshly initialised (B = 0), so both engines sample from the base model.
"""
import argparse, json, sys, time

import numpy as np
import yaml

p = argparse.ArgumentParser()
p.add_argument("--engine", choices=["vanilla", "sglang"], required=True)
p.add_argument("--config", required=True)
p.add_argument("--micro", type=int, default=4, help="prompts per sampler call (vanilla only)")
p.add_argument("--updates", type=int, default=3, help="timed updates after the warm-up one")
p.add_argument("--mem-fraction", type=float, default=0.5)
p.add_argument("--sgl-model-path", default=None)
p.add_argument("--out", default=None)
a = p.parse_args()

import jax
from tunix.utils import compat
from tunix.rl.rollout import base_rollout
from tar_rlvr.train import grpo as G

cfg = yaml.safe_load(open(a.config))
g = cfg["grpo"]
mesh = G.build_mesh(cfg["mesh"])
res = {"engine": a.engine, "micro": a.micro, "updates": []}

with compat.set_mesh(mesh):
    t0 = time.time()
    policy, tok = G.build_model_and_tokenizer(cfg, mesh)
    res["load_s"] = round(time.time() - t0, 1)
    cfg.pop("eval", None)
    batches = G.build_dataset(cfg, g["batch_size"], tok, max_steps=a.updates + 1)
    eos = tok.eos_token_id
    forbid = [tok.convert_tokens_to_ids(n) for n in g.get("forbid_tokens", [])]

    rc = dict(max_tokens_to_generate=g["max_completion_length"], max_prompt_length=g["max_prompt_length"],
              temperature=g.get("temperature", 1.0))
    if a.engine == "vanilla":
        from tunix.rl.rollout import vanilla_rollout
        kv = G._pow2(g["max_prompt_length"] + g["max_completion_length"])
        ro = vanilla_rollout.VanillaRollout(policy, tok, base_rollout.CacheConfig(
            cache_size=kv, num_layers=policy.config.num_layers,
            num_kv_heads=policy.config.num_kv_heads, head_dim=policy.config.head_dim))
        rconf = base_rollout.RolloutConfig(kv_cache_size=kv, **rc)
        step = a.micro * g["num_generations"]
        extra = {}
    else:
        from tunix.rl.rollout import sglang_jax_rollout
        lo = cfg["model"]["lora"]
        rconf = base_rollout.RolloutConfig(
            rollout_sglang_jax_model_version=a.sgl_model_path or cfg["model"]["local_path"],
            rollout_sglang_jax_context_length=g["max_prompt_length"] + g["max_completion_length"],
            rollout_sglang_jax_mem_fraction_static=a.mem_fraction,
            rollout_sglang_jax_init_with_random_weights=True,
            rollout_sglang_jax_enable_static_lora=True,
            rollout_sglang_jax_lora_target_modules=["all"],
            rollout_sglang_jax_max_lora_rank=lo["rank"],
            rollout_sglang_jax_lora_scaling=lo["alpha"] / lo["rank"],
            rollout_sglang_jax_log_level="warning",
            **rc)
        # sglang-jax shards embed/lm_head over the vocab axis; Tar's vocab (217207) is not divisible by 4.
        # The engine-side config pads the vocab; pad the weights on transfer and ban the padded ids.
        import jax.numpy as jnp
        import tunix.generate.sglang_jax_sampler as sjs
        V = int(policy.config.vocab_size); tp = int(np.prod(list(mesh.shape.values()))); VP = -(-V // tp) * tp
        if VP != V:
            _orig = sjs.utils.transfer_state_with_mappings
            def _pad(val):
                ax = [i for i, d in enumerate(val.shape) if d == V]
                if not ax:
                    return val
                pw = [(0, 0)] * val.ndim; pw[ax[0]] = (0, VP - V)
                return jnp.pad(val, pw)
            class _Hooks(dict):
                def __contains__(self, k): return True
                def __getitem__(self, k): return _pad
                def __bool__(self): return True
            def _patched(*args, **kw):
                kw.setdefault("key_mapping_hook_fns", _Hooks())
                return _orig(*args, **kw)
            sjs.utils.transfer_state_with_mappings = _patched
            forbid_extra = list(range(V, VP))
            print(f"[bench] vocab padded {V} -> {VP} for tp={tp}", flush=True)
        else:
            forbid_extra = []
        t0 = time.time()
        ro = sglang_jax_rollout.SglangJaxRollout(policy, tok, mesh=mesh, rollout_config=rconf)
        res["engine_init_s"] = round(time.time() - t0, 1)
        step = 10 ** 9   # one call for the whole update; the engine batches internally
        extra = {"logit_bias": {str(i): -1e9 for i in forbid + forbid_extra}}

    for u, b in enumerate(batches):
        prompts = [str(x) for x in np.repeat(b["prompts"], g["num_generations"])]
        t0 = time.time()
        toks, texts = [], []
        for s in range(0, len(prompts), step):
            out = ro.generate(prompts[s:s + step], rconf, **extra)
            toks += [np.asarray(t) for t in out.tokens]
            texts += list(out.text)
        wall = time.time() - t0
        lens = [int(len(t)) for t in toks]
        bad = sum(any(int(x) in forbid for x in t) for t in toks)
        rec = {"update": u, "warmup": u == 0, "wall_s": round(wall, 1), "n": len(toks), "tokens": int(sum(lens)),
               "tok_median": float(np.median(lens)), "tok_max": int(max(lens)),
               "truncated": int(sum(l >= g["max_completion_length"] for l in lens)),
               "forbidden_completions": int(bad), "tok_per_s": round(sum(lens) / wall, 1)}
        res["updates"].append(rec)
        print("[bench]", json.dumps(rec), flush=True)
        if u == 0:
            print("[bench] sample completion tail:", repr(texts[0][-160:]), flush=True)

timed = [r for r in res["updates"] if not r["warmup"]]
res["mean_wall_s"] = round(float(np.mean([r["wall_s"] for r in timed])), 1) if timed else None
res["mean_tok_per_s"] = round(float(np.mean([r["tok_per_s"] for r in timed])), 1) if timed else None
res["peak_hbm_gib"] = [round((d.memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30, 2) for d in jax.local_devices()]
print("[bench] RESULT", json.dumps(res), flush=True)
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
sys.stdout.flush()
import os
os._exit(0)   # the sglang engine keeps daemon threads alive
