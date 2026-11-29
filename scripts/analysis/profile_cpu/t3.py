import os, sys, functools, time
os.environ["JAX_PLATFORMS"]="cpu"
os.environ["XLA_FLAGS"]="--xla_force_host_platform_device_count=4"
import jax, jax.numpy as jnp, dataclasses
from flax import nnx
from jax.sharding import NamedSharding, PartitionSpec as P
from tunix.utils import compat
from tunix.models.qwen2 import model as q
from tunix.generate import sampler as S
mesh = jax.make_mesh((4,1),("fsdp","tp"),axis_types=(jax.sharding.AxisType.Auto,)*2)
class Tok:
    def encode(self,s): return [1]
    def decode(self,ids): return ""
    def pad_id(self): return 0
    def eos_id(self): return 1
    def bos_id(self): return None
B = int(sys.argv[1]); P_LEN=int(sys.argv[2]) if len(sys.argv)>2 else 384; DT = sys.argv[3] if len(sys.argv)>3 else "f32"
GEN=768; CACHE=2048
with compat.set_mesh(mesh):
    cfg = dataclasses.replace(q.ModelConfig.qwen2p5_7b(), vocab_size=217207, param_dtype=jnp.bfloat16,
                              dtype=(jnp.float32 if DT=="f32" else jnp.bfloat16))
    m = nnx.eval_shape(lambda: q.Qwen2(cfg, rngs=nnx.Rngs(0)))
    gd, st = nnx.split(m)
    shard = nnx.get_named_sharding(st, mesh)
    st = jax.tree.map(lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s), st, shard)
    m = nnx.merge(gd, st)
    smp = S.Sampler(m, Tok(), S.CacheConfig(cache_size=CACHE,num_layers=28,num_kv_heads=4,head_dim=128))
    smp.eos_ids = jnp.array([1])
    init = functools.partial(smp.init_sample_state, total_sampling_steps=P_LEN+GEN, include_logits=False,
        forbidden_token_ids=(151666,151668,151669,151670), temperature=0.8, top_p=1.0, top_k=None, beam_size=None)
    abs_state = jax.eval_shape(lambda ids, seed: init(ids, seed=seed), jax.ShapeDtypeStruct((B,P_LEN),jnp.int32), jax.ShapeDtypeStruct((2,),jnp.uint32))
    abs_state = dataclasses.replace(abs_state, num_input_tokens=jnp.array(P_LEN, dtype=jnp.int32))
    rep = NamedSharding(mesh, P())
    abs_state = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=rep), abs_state)
    params = smp._flattened_transformer_state
    t=time.time()
    with mesh:
        c = smp._compiled_prefill_fn.lower(params, abs_state, None, echo=False).compile()
        ma = c.memory_analysis()
        print(f"B={B} P={P_LEN} act={DT} PREFILL per-device: args {ma.argument_size_in_bytes/2**30:.2f} GiB, out {ma.output_size_in_bytes/2**30:.2f}, alias {ma.alias_size_in_bytes/2**30:.2f}, temp {ma.temp_size_in_bytes/2**30:.2f} GiB  ({time.time()-t:.0f}s)", flush=True)
        kv = jax.tree.leaves(abs_state.cache)
        print(f"   KV cache total {sum(x.size*x.dtype.itemsize for x in kv)/2**30:.2f} GiB dtype {kv[0].dtype}; out cache sharding {c.output_shardings.cache['layer_0']['k']}", flush=True)
        if "decode" in sys.argv:
            out_abs = jax.tree.map(lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s), jax.eval_shape(lambda p, s: smp._prefill_fn(p, s, None, False), params, abs_state), c.output_shardings)
            d = smp._compiled_decode_fn.lower(params, out_abs).compile()
            md = d.memory_analysis()
            print(f"   DECODE per-device: args {md.argument_size_in_bytes/2**30:.2f}, temp {md.temp_size_in_bytes/2**30:.2f} GiB", flush=True)
        if "hlo" in sys.argv:
            import re, collections
            txt = d.as_text()
            open(f"decode_B{B}_{DT}.hlo.txt","w").write(txt)
            ags = re.findall(r"= (\S+) all-gather\(", txt)
            ars = re.findall(r"= (\S+) all-reduce\(", txt)
            rss = re.findall(r"= (\S+) reduce-scatter\(", txt)
            a2a = re.findall(r"= (\S+) all-to-all\(", txt)
            cps = re.findall(r"= (\S+) collective-permute\(", txt)
            def sz(s):
                m = re.match(r"(\w+)\[([\d,]*)\]", s)
                if not m: return 0
                bpe = {"f32":4,"bf16":2,"s32":4,"pred":1,"u32":4}.get(m.group(1),4)
                n=1
                for x in m.group(2).split(","):
                    if x: n*=int(x)
                return n*bpe
            for name, L in (("all-gather",ags),("all-reduce",ars),("reduce-scatter",rss),("all-to-all",a2a),("collective-permute",cps)):
                c = collections.Counter(L)
                print(f"   {name}: {len(L)} ops, total out bytes {sum(sz(s) for s in L)/2**20:.1f} MiB; top: {c.most_common(4)}")
