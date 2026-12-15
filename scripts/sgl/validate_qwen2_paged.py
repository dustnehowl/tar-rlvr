"""Check the Qwen2 paged-attention port: greedy decoding through the dense path (tunix `vanilla` sampler)
and through `vanilla_v2` (paged path) must produce the same tokens for the same prompts.
bf16 arithmetic differs between the two kernels, so late divergence on near-ties is possible; the
report gives the length of the common prefix per prompt."""
import argparse, contextlib, json, os, sys, time
import numpy as np, yaml
p = argparse.ArgumentParser(); p.add_argument("--config", required=True)
p.add_argument("--n", type=int, default=16); p.add_argument("--max-new", type=int, default=128)
a = p.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen2_paged; qwen2_paged.install()
import jax
from flax import nnx
from tunix.utils import compat, reshard
from tunix.rl.rollout import base_rollout, vanilla_rollout
from tunix.experimental.rollout import vanilla_rollout as vr2
from tar_rlvr.train import grpo as G

cfg = yaml.safe_load(open(a.config)); g = cfg["grpo"]
mesh = G.build_mesh(cfg["mesh"])
st = contextlib.ExitStack(); st.enter_context(compat.set_mesh(mesh))
policy, tok = G.build_model_and_tokenizer(cfg, mesh)
cfg.pop("eval", None)
prompts = []
for b in G.build_dataset(cfg, g["batch_size"], tok, max_steps=-(-a.n // g["batch_size"])):
    prompts += [str(x) for x in b["prompts"]]
prompts = prompts[:a.n]
rc = dict(max_tokens_to_generate=a.max_new, max_prompt_length=g["max_prompt_length"], temperature=0.0, top_p=None)

kv = G._pow2(g["max_prompt_length"] + a.max_new)
ro = vanilla_rollout.VanillaRollout(policy, tok, base_rollout.CacheConfig(
    cache_size=kv, num_layers=policy.config.num_layers, num_kv_heads=policy.config.num_kv_heads, head_dim=policy.config.head_dim))
t0 = time.time()
dense = [np.asarray(t) for t in ro.generate(prompts, base_rollout.RolloutConfig(kv_cache_size=kv, **rc)).tokens]
print(f"[val] dense greedy done in {time.time()-t0:.1f}s", flush=True)
del ro
st.close()

rmesh = jax.sharding.Mesh(np.asarray(mesh.devices).reshape(4, 1), ("dp", "tp"))
graph, state = nnx.split(policy)
new_state = jax.device_put(state, reshard.get_shardings_on_mesh(state, rmesh, jax.devices()[0].default_memory().kind))
jax.block_until_ready(new_state); reshard.delete_unaliased(state, new_state)
policy = nnx.merge(graph, new_state)
rconf = base_rollout.RolloutConfig(tensor_parallel_size=1, data_parallel_size=4, seed=0,
    rollout_vanilla_v2_hbm_utilization=0.8, rollout_vanilla_v2_max_num_seqs=max(1, a.n // 4), **rc)
ro2 = vr2.VanillaRollout(policy, tok, rollout_config=rconf, mesh=rmesh, max_model_len=g["max_prompt_length"] + a.max_new)
t0 = time.time()
paged = [np.asarray(t) for t in ro2.generate(prompts, rconf).tokens]
print(f"[val] paged greedy done in {time.time()-t0:.1f}s", flush=True)

eos = tok.eos_token_id
def trim(t):
    t = [int(x) for x in t]
    return t[:t.index(eos) + 1] if eos in t else t
rows = []
for i, (d, q) in enumerate(zip(dense, paged)):
    d, q = trim(d), trim(q)
    k = next((j for j, (x, y) in enumerate(zip(d, q)) if x != y), min(len(d), len(q)))
    rows.append({"i": i, "len_dense": len(d), "len_paged": len(q), "common_prefix": k, "identical": d == q})
    print("[val]", json.dumps(rows[-1]), flush=True)
print("[val] RESULT", json.dumps({"n": len(rows), "identical": sum(r["identical"] for r in rows),
      "min_common_prefix": min(r["common_prefix"] for r in rows),
      "median_common_prefix": float(np.median([r["common_prefix"] for r in rows]))}), flush=True)
i = min(range(len(rows)), key=lambda j: rows[j]["common_prefix"])
print("[val] worst dense:", repr(tok.decode(trim(dense[i]))[:300]), flush=True)
print("[val] worst paged:", repr(tok.decode(trim(paged[i]))[:300]), flush=True)
os._exit(0)
