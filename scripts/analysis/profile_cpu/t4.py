import os
os.environ["JAX_PLATFORMS"]="cpu"
os.environ["XLA_FLAGS"]="--xla_force_host_platform_device_count=4"
import jax, jax.numpy as jnp, qwix
from flax import nnx
from tunix.utils import compat
from tunix.models.qwen2 import model as q
from tunix.rl import utils as U
from tunix.rl.rollout import vanilla_rollout, base_rollout
mesh = jax.make_mesh((4,1),("fsdp","tp"),axis_types=(jax.sharding.AxisType.Auto,)*2)
class Tok:
    def encode(self,s): return [1]
    def decode(self,ids): return ""
    def pad_id(self): return 0
    def eos_id(self): return 1
    def bos_id(self): return None
with compat.set_mesh(mesh):
    cfg = q.ModelConfig(num_layers=2, vocab_size=256, embed_dim=64, hidden_dim=128, num_heads=2, head_dim=32, num_kv_heads=1, rope_theta=10000, norm_eps=1e-6, param_dtype=jnp.bfloat16)
    m = q.Qwen2(cfg, rngs=nnx.Rngs(0))
    prov = qwix.LoraProvider(module_path=".*q_proj|.*k_proj|.*v_proj|.*o_proj|.*gate_proj|.*down_proj|.*up_proj", rank=4, alpha=8)
    lm = qwix.apply_lora_to_model(m, prov, **m.get_model_input(), rngs=nnx.Rngs(0))
    type(lm)._pytree__is_pytree = False
    with mesh:
        st = nnx.state(lm, nnx.LoRAParam)
        nnx.update(lm, jax.lax.with_sharding_constraint(st, nnx.get_partition_spec(st)))
    r = vanilla_rollout.VanillaRollout(lm, Tok(), base_rollout.CacheConfig(cache_size=64, num_layers=2, num_kv_heads=1, head_dim=32))
    print("is_sharing_weights(actor, rollout.model()):", U.is_sharing_weights(lm, r.model()))
    print("is_sharing_backbone:", U.is_sharing_backbone(lm, r.model()))
