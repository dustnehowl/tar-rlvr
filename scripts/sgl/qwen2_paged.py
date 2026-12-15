"""Paged-attention path for Tunix's Qwen2 model, so it can run on the `vanilla_v2` rollout engine.

Tunix main implements this path (`cache_geometries`, `paged_block`, `metadata=` in `__call__`) only for
Qwen3 and Gemma4. This ports the Qwen3 version to Qwen2: same structure, but Qwen2 has q/k/v biases and
no q/k RMSNorm. `install()` patches the classes in `tunix.models.qwen2.model` in place.
"""
import jax
import jax.numpy as jnp
from jax.interpreters import pxla
from jax import sharding as shd


FORBIDDEN_IDS: tuple[int, ...] = ()   # token ids the paged path never samples (set before the engine compiles)


def install(forbidden_ids=()):
    global FORBIDDEN_IDS
    FORBIDDEN_IDS = tuple(int(i) for i in forbidden_ids)
    from tunix.common import datatypes
    from tunix.models import paged_attention
    from tunix.models.qwen2 import model as m

    if getattr(m.Qwen2, "_paged_installed", False):
        return

    def shard(x, s):
        # Qwen2's `shard` names 'fsdp'; the rollout mesh is ('dp', 'tp'). Replicate axes the mesh lacks.
        mesh = pxla.thread_resources.env.physical_mesh
        if mesh.empty or jax.devices()[0].platform == "cpu":
            return x
        s = tuple(a if a in mesh.axis_names else None for a in s)
        return jax.lax.with_sharding_constraint(x, shd.NamedSharding(mesh, shd.PartitionSpec(*s)))

    m.shard = shard

    def attn_paged_block(self, x, sin, cos, kv_cache, metadata, *, cache_name, mesh):
        cfg = self.config
        g, t, _ = x.shape
        n = g * t
        nh, nk, hd = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        dt = cfg.dtype
        q = (self.q_proj(x).reshape(g, t, nh * hd) + self.q_bias.astype(dt)).reshape(g, t, nh, hd)
        k = (self.k_proj(x).reshape(g, t, nk * hd) + self.k_bias.astype(dt)).reshape(g, t, nk, hd)
        v = (self.v_proj(x).reshape(g, t, nk * hd) + self.v_bias.astype(dt)).reshape(g, t, nk, hd)
        q = m.apply_rotary_embedding(q, sin, cos).reshape(n, nh, hd)
        k = m.apply_rotary_embedding(k, sin, cos).reshape(n, nk, hd)
        v = v.reshape(n, nk, hd)
        out, kv_cache = paged_attention.paged_attention(
            q, k, v, kv_cache, metadata, cache_name=cache_name, mesh=mesh, sm_scale=self.scale)
        return kv_cache, self.o_proj(out.reshape(g, t, nh, hd))

    def layer_paged_block(self, x, sin, cos, kv_cache, metadata, *, cache_name, mesh):
        kv_cache, attn = self.attn.paged_block(
            self.input_layernorm(x), sin, cos, kv_cache, metadata, cache_name=cache_name, mesh=mesh)
        h = attn + x
        return kv_cache, h + self.mlp(self.post_attention_layernorm(h))

    dense_call = m.Qwen2.__call__

    def call(self, input_tokens, positions, cache=None, attention_mask=None, output_hidden_states=False,
             segment_ids=None, skip_lm_head=False, *, metadata=None, mesh=None, logits_idxs=None):
        if metadata is None:
            return dense_call(self, input_tokens, positions, cache, attention_mask, output_hidden_states,
                              segment_ids, skip_lm_head)
        x = self.embedder.encode(input_tokens)
        sin, cos = m._generate_pos_embeddings(positions, self.config.head_dim, self.config.rope_theta)
        sin, cos = sin.astype(x.dtype), cos.astype(x.dtype)
        new_cache = dict(cache)
        for i, layer in enumerate(self.layers):
            name = f"layer_{i}"
            new_cache[name], x = layer.paged_block(x, sin, cos, new_cache[name], metadata, cache_name=name, mesh=mesh)
        if logits_idxs is not None:
            x = jnp.take_along_axis(x, logits_idxs[..., None], axis=1)
        logits = self.compute_final_logits(self.final_norm(x))
        logits = logits.reshape(-1, logits.shape[-1])
        if FORBIDDEN_IDS:
            # vanilla_v2 has no forbidden_tokens option (the old sampler does), so mask here: every step, greedy included
            logits = logits.at[:, jnp.asarray(FORBIDDEN_IDS)].set(-jnp.inf)
        return logits, new_cache

    def cache_geometries(self):
        geo = datatypes.CacheGeometry(num_kv_heads=self.config.num_kv_heads, head_dim=self.config.head_dim)
        return {f"layer_{i}": geo for i in range(self.config.num_layers)}

    m.Attention.paged_block = attn_paged_block
    m.DecoderLayer.paged_block = layer_paged_block
    m.Qwen2.__call__ = call
    m.Qwen2.cache_geometries = cache_geometries
    m.Qwen2.num_embed = property(lambda self: self.config.vocab_size)
    m.Qwen2._paged_installed = True
