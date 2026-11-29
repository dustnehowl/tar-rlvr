import os
os.environ["JAX_PLATFORMS"]="cpu"
os.environ["XLA_FLAGS"]="--xla_force_host_platform_device_count=4"
import jax, jax.numpy as jnp, threading
from flax import nnx
from tunix.utils import compat
from tunix.models.qwen2 import model as q
from tunix.generate import sampler as S
mesh = jax.make_mesh((4,1),("fsdp","tp"),axis_types=(jax.sharding.AxisType.Auto,)*2)
class Tok:
    def encode(self,s): return [min(ord(c),250)+3 for c in s]
    def decode(self,ids): return "".join(chr(max(i-3,32)) for i in ids)
    def pad_id(self): return 0
    def eos_id(self): return 1
    def bos_id(self): return None
with compat.set_mesh(mesh):
    cfg = q.ModelConfig(num_layers=2, vocab_size=256, embed_dim=64, hidden_dim=128, num_heads=2, head_dim=32, num_kv_heads=1, rope_theta=10000, norm_eps=1e-6, param_dtype=jnp.bfloat16)
    m = q.Qwen2(cfg, rngs=nnx.Rngs(0))
    smp = S.Sampler(m, Tok(), S.CacheConfig(cache_size=64,num_layers=2,num_kv_heads=1,head_dim=32))
    smp.eos_ids = jnp.array([1])
    def work():
        with mesh:   # what rl_cluster.generate does
            st = smp.init_sample_state(jnp.ones((8,16),jnp.int32), total_sampling_steps=48, include_logits=False, forbidden_token_ids=(5,6), temperature=0.8, top_p=1.0, top_k=None, seed=jax.random.PRNGKey(0), beam_size=None)
            k = st.cache["layer_0"]["k"]
            print("thread+with mesh: cache", k.sharding, "committed", k.committed)
            st2 = smp._compiled_prefill_fn(smp._flattened_transformer_state, st, None, echo=False)
            print("  after prefill:", st2.cache["layer_0"]["k"].sharding, "src deleted?", k.is_deleted())
            st3 = smp._compiled_decode_fn(smp._flattened_transformer_state, st2)
            print("  after decode:", st3.cache["layer_0"]["k"].sharding, "steps", int(st3.decoding_step))
            out = smp(["hello world", "abc"], max_generation_steps=8, max_prompt_length=16, temperature=0.8, top_p=1.0)
            print("  full call ok", [len(t) for t in out.tokens])
    th = threading.Thread(target=work); th.start(); th.join()
    print("cache sizes jitted:", smp._compiled_prefill_fn._cache_size(), smp._compiled_decode_fn._cache_size())
