# r08 GRPO pipeline profile (2026-11-29)

Scope: Tar-7B (Qwen2.5-7B LM, vocab 217,207), LoRA r32, mesh `[[4,1],[fsdp,tp]]`, v6e-4, config
`configs/tpu_v6e_7b_r08_gsm8k.yaml`, Tunix 0.1.7 (`T=/mnt/work/venv311/lib/python3.11/site-packages/tunix`).
How the claims were checked:
- **[src]**: read in the source, with file:line.
- **[cpu]**: reproduced with the same JAX 0.10.2 / Tunix / qwix on a 4-device *CPU* mesh (`JAX_PLATFORMS=cpu`,
  `--xla_force_host_platform_device_count=4`). This includes AOT-compiling the real 7B shapes with abstract
  params. Scripts are in `scripts/analysis/profile_cpu/t2.py`, `t3.py` and `t4.py` (CPU only).
- **[est]**: back-of-envelope estimate.
- **[measure]**: needs a TPU measurement.

---

## Measured time breakdown (r08 `time/*` timers, updates 0–11)

Source: `logs/runs/r08-gsm8k-textonly-g16/metrics.jsonl` (`time/*`) and `[timing]` lines in `logs/r08-gsm8k-textonly-g16.log`.
Steady state = updates 1–11. Update 0 includes compilation.

**Per training update (excl. eval)**

| phase | calls/update | s/update (mean, range) | % of update wall |
|---|---|---|---|
| rollout (sampler, 16 seqs/call) | 8 | **186.8** (152.9–225.9) | **96.0%** |
| ↳ per micro-batch (1 prompt × 16) | — | 23.4 (19.1–28.2) | — |
| old-logps | 0 (num_iterations=1 → skipped) | 0.0 | 0% |
| reward (verifier) | 8 | 0.1 | 0.1% |
| update_actor (16 × 8-row micro-steps + optimizer) | 8 | **7.5** (7.05–9.64; ≈0.44 s per 8-row micro-step) | 3.9% |
| other (advantages, host glue) | — | ≈0.1 | <0.1% |
| **update wall** | | **194.5** (160.1–235.6) | 100% |

Update 0: wall 314 s, rollout 245 s, update_actor 68.8 s (≈62 s of which is train-step compilation).

- Rollout time per update tracks the longest completion in the batch:
  - correlation with `length/max_length` is 0.74 over updates 1–11;
  - correlation with `length/mean_length` is only 0.49.
  - Updates where some row hit 768 tokens took 196–226 s. The update whose longest row was 365 tokens took 153 s.
  - This is the per-call tail effect described in C.2.

**Eval (step 0, batch 32)**

| set | calls | seconds | s/call |
|---|---|---|---|
| GSM8K-500: greedy 500 + 16 × 500 sampled | 16 + 250 | 9,136 | 34.3 |
| CoVA-48: greedy 48 + 16 × 48 sampled | 2 + 24 | 1,348 | 51.8 (6% truncation → more calls run to 768) |
| **total per eval** | 292 | **10,484 (2.9 h)** | |

**Whole run (300 updates, 7 evals) — measured rates extrapolated**

| phase | total | per update (amortised) | % of run |
|---|---|---|---|
| rollout | 300 × 186.8 s = 15.6 h | 186.8 s | 42.5% |
| train step (update_actor) | 300 × 7.5 s = 0.6 h | 7.5 s | 1.7% |
| old-logps / reward / other | ≈0.02 h | 0.2 s | <0.1% |
| **eval** | 7 × 10,484 s = **20.4 h** | 244.6 s | **55.7%** |
| **total** | **≈36.6 h** | 439 s | 100% |

**What the numbers say**
- Generation is ~98% of all time: training rollout plus eval, which is also generation. The train step is under 2%.
  - So the train-side ideas (#7 length bucketing, #12 remat) are worth at most a few percent. They are demoted below.
- The B=32 sampled eval calls are a direct proxy for `rollout_micro_batch_size: 2`. They use the same sampler, temperature 0.8, and similar GSM8K lengths.
  - 34.3 s per 32 sequences vs 23.4 s per 16 sequences means **1.47× the time for 2× the sequences**.
  - Training rollout would take ≈ 4 × 34.3 = 137 s instead of 187 s (−27%).
  - Eval batch 32 already ran in the same process before and after training steps (dry run 2), so it fits in memory.
  - Note: eval calls include the greedy calls, which are slightly shorter, so this is a slight overestimate of the gain.
- ms per decode step: the per-call max length is not logged, so this is bounded, not measured.
  - If the typical longest row per 16-row call is 430–600 tokens, decode costs ≈ **39–54 ms/step at B=16**. Prefill is negligible.
  - That is ~8–10× the ≈5 ms HBM roofline in A.5, which still makes "Needs measurement" #1 the key open question.

---

## A. Rollout batch headroom

### A.1 What the vanilla sampler allocates (verified)
- **KV cache dtype is float32, not bf16.** `load_tar7b` replaces only `vocab_size` and `remat_config`
  (`tar_rlvr/model/tar.py:59-64`). `ModelConfig.dtype` therefore keeps its default `jnp.float32`
  (`T/models/qwen2/model.py:108-110`). The `dtype=bf16` argument applies only to param storage. The sampler
  takes the cache dtype from `transformer.config.dtype` (`T/generate/sampler.py:360-366`, used at 412-419).
  All activations also run in f32: `Einsum` casts both x and w to `config.dtype` (`model.py:273-276`).
  [src + cpu: `sampler dtype float32`]
- **Cache is created eagerly, outside jit.** Qwen2 has no `init_cache`, so the deprecated
  `_init_cache` → `jnp.zeros` path runs (`sampler.py:402-419`, `170-201`). The shape is
  `[B, cache_size=2048, 4, 128]` × 28 layers × {k,v}. [src + cpu: `has init_cache False`]
- **Prefill materialises full-vocab f32 logits for every prompt position.** `_supports_decode_only_last_token`
  is False because the Qwen2 `__call__` has no such kwarg (`sampler.py:251-254`, `604-616`;
  `model.py:889-943`, which ends in `astype(logits, f32)`). So prefill computes a `[B, 384, 217207]` f32
  tensor, and only `logits[:, -1]` is used (`sampler.py:489`). [src + cpu: HLO contains the full
  `BxTxV f32` tensor]
- The prefill attention mask and attention also cover the full `cache_size=2048` (`sampler.py:587-600`).
  So do the decode steps (`sampler.py:709-720`, `utils.compute_attention_masks`).
- `logits_buffer` is not allocated, because vanilla rollout never sets `return_logits`
  (`vanilla_rollout.py:54-66`, `sampler.py:421-427`). `logprobs_buffer` is not allocated either.

### A.2 Why TPU_0 ≠ TPU_1..3 (mechanism verified on the CPU mesh; TPU layout still to confirm)
- The rollout runs in a **worker thread**: `RLLearner.executor = ThreadPoolExecutor(1)`, and
  `_prepare_data` → `_generate_and_compute_advantage` → `generate` is submitted to it (`T/rl/rl_learner.py:131`,
  `701-710`). Our eval also runs there, because `_maybe_eval` is called from the wrapped
  `_generate_and_compute_advantage` (`telemetry.py:325-339`, line numbers as of the timer edit; eval chunking `_generate` :504, `run_eval` :520).
- The `compat.set_mesh(mesh)` context set in `grpo.train` (`grpo.py:172`) is thread-local. In the worker
  thread only the legacy `with mesh:` from `rl_cluster._get_mesh_and_logical_axis_rules_cm`
  (`rl_cluster.py:1206-1225`) is active.
- [cpu, t2.py] In that thread, `init_sample_state` produces the full-batch KV cache, `token_buffer` and
  `positions` as **`SingleDeviceSharding(device 0)`, uncommitted**. jit then copies them to the mesh. In the
  CPU compile the result is fully **replicated** (`P()`) on all devices, both after prefill and after decode.
  In the main thread under `set_mesh` they come out replicated directly.
- Consequence: device 0 alone first holds a full unsharded f32 KV cache for the whole batch, then the jitted
  copy. The table in A.3 gives the sizes.
- The TPU numbers (TPU_1..3 peak 10.4 GiB) do *not* fit "fully replicated KV on every chip" for B=64. They
  fit "device-0 staging copy + sharded copy" better. So TPU's partitioner may pick a different input layout
  than the CPU compile did [measure: print `state.cache['layer_0']['k'].sharding` after prefill once].
- Smaller device-0-only allocations from the same thread: `jnp.array(prompt_ids/completion_ids)` in
  `grpo_learner.py:252-260`, and `jax.device_put(advantages)` in `grpo_learner.py:370`. The train step
  itself *is* batch-sharded, because `update_actor` enters `with mesh:` and `shard_input` uses the legacy
  thread mesh (`rl_cluster.py:851-856`, `T/sft/sharding_utils.py:25-70`).
- One-time host cost, not HBM: `rl_cluster.py:587-589` copies the **whole** actor state (≈15 GB) to
  `pinned_host` as `_anchor_policy_state`, which only the agentic learner uses. This matches the ≈27 GB host
  RSS. With the vanilla engine nothing repeats it per update: `is_sharing_weights` is True [cpu, t4.py], so
  `sync_weights` is skipped (`rl_learner.py:114-120`, `591-613`). **It would run every update with vLLM**
  (see B).

### A.3 HBM per device vs concurrent sequences

Sizes per sequence:
- KV per sequence = 28 layers × 2 × 2048 × 4 × 128 × 4 B = 235 MB (f32), or 117 MB (bf16).
- Prefill logits per sequence = 384 × 217,207 × 4 B = 334 MB (f32).

| seqs/call (prompts) | KV f32, full copy (GiB) [cpu `args`] | device-0 staging (=same) | prefill logits total (GiB) | KV if bf16 + cache 1024 + batch-sharded (GiB/dev) |
|---|---|---|---|---|
| 16 (1)  | 3.5  | +3.5  | 5.0  | 0.22 |
| 32 (2)  | 7.0  | +7.0  | 10.0 | 0.44 |
| 64 (4)  | 14.0 | +14.0 | 19.9 | 0.88 |
| 128 (8) | 28.0 | +28.0 | 39.8 | 1.75 |

Baseline weights: 3.76 GiB/device (bf16, fsdp-sharded) [cpu `args` − KV].

- The CPU compile reports prefill temp ≈ 0.62 GiB × B per device (10.9 / 19.9 / 39.9 / 79.8 GiB at
  16/32/64/128). The CPU partitioner did not batch-shard prefill. Treat that as an upper bound.
- The TPU's 13.52 GiB reservation at B=64 is ≈ 0.21 GiB/seq. That points to partial batch sharding on TPU
  [est].
- At B=64 on TPU_0: 3.8 (weights) + 14 (KV) + ~4 other (≈22 GiB used, matching "9.15G free") + 13.5 temp
  > 31.25 → OOM, consistent with the log [est].

### A.4 Will `rollout_micro_batch_size: 2` (32 seqs/call) fit?
- **Probably yes, with config only.** It has the same shapes and memory as eval batch 32. Shapes:
  `[32,1152]` buffers, `[32,2048,4,128]` cache. Temperature differs, but that does not change memory. If the
  running r08g-dryrun2 completes its batch-32 evals, 2 prompts/call fits.
  - Tunix multiplies by G itself (`grpo_learner.py:235-241`, `rl_cluster.py:907,936-942`).
  - The forbidden-token class swap passes any batch through (`grpo.py:305-323`).
  - Continuation and forced-image are off in r08, so there are no `max_prompt_length+256` shapes.
- **4 prompts (64 seqs) will not fit** until several changes land. Ordered by memory freed at B=64:
  - **(a) Create the cache sharded/committed.** Wrap `Sampler.init_sample_state` with the same class-swap
    trick used for forbidden tokens. `jax.device_put` the cache, `token_buffer` and `positions` onto
    `NamedSharding(mesh, P('fsdp'))`, or build them inside a jit with `out_shardings`. This removes the
    device-0 staging copy (−14 GiB on TPU_0) and up to ×4 KV replication.
  - **(b)** `max_prompt_length: 256` (see C.2). This makes `kv_cache_size = pow2(1024) = 1024`, halving KV.
  - **(c) Last-token-only prefill logits.** Subclass/wrap Qwen2 `__call__` to accept
    `decode_only_last_token` and slice `x[:, -1:]` before `lm_head`. It must exist before
    `VanillaRollout`/`Sampler` is built (`sampler.py:251`). Removes ≈5–20 GiB of prefill temp.
  - **(d)** `ModelConfig.dtype = bf16` in `tar.py`. Halves KV and activation memory, but changes training
    numerics as well, because the model is shared.

### A.5 Rough decode-step roofline [est]
- CPU-compiled decode HLO for B=16 [cpu, t3.py]:
  - **No weight all-gather.** Weights stay fsdp-sharded on the D axis.
  - 114 all-reduces per step of partial activations, ≈ 2.7 MB/layer, plus a 13.9 MB f32 logits all-reduce.
  - Activations and attention are then replicated. Every device reads the full KV for all B every step.
- Per-device HBM traffic per step at B=16 ≈ 3.8 GB weight shard (more if the bf16→f32 casts materialise)
  plus 3.8 GB KV (f32, 2048 positions). That is ≈ 5 ms at about 1.6 TB/s.
- **If TPU instead all-gathers the fsdp-sharded weights every step**, each chip receives ~11 GB per step over
  ICI, i.e. tens of ms. That would explain the ~50–70 ms/step implied by the dry-run eval [measure].
  - In that case a TP-sharded rollout would help: mesh `[[1,4],[fsdp,tp]]`, or a separate rollout model built
    with `ShardingConfig.get_default_sharding(is_sampling=True)` (`model.py:70-91`).
  - Caveat: vocab 217,207 is not divisible by 4 for the `'tp'`-sharded embedding.

---

## B. vLLM / sglang-jax rollout in Tunix 0.1.7
- **Supported in code** [src]:
  - `ClusterConfig.rollout_engine ∈ {"vanilla","vllm","sglang_jax"}` or a `BaseRollout` subclass
    (`rl_cluster.py:155-176, 366-486`).
  - Code paths: `T/rl/rollout/vllm_rollout.py` → `T/generate/vllm_sampler.py`, which needs `from vllm import
    LLM` at import time (`:35-40`). `T/rl/rollout/sglang_jax_rollout.py` → `T/generate/sglang_jax_sampler.py`
    (`sgl_jax`, `:28-29`).
  - Config keys live in `RolloutConfig` (`base_rollout.py:122-240`): `rollout_vllm_model_version`
    (required), `_hf_config_path`, `_lora_config`, `_hbm_utilization` (default 0.2), `_tpu_backend_type`,
    `_sampling_kwargs`, `_max_num_seqs`, … and the sglang equivalents.
  - Weight mappings exist for Qwen2: `T/models/qwen2/mapping_vllm_jax.py` (incl. `LORA_TO_HF_MAPPINGS`
    at `:80`) and `mapping_sglang_jax.py`.
- **Not installed:** `pip list` has no vllm, tpu-inference or sglang-jax. Installed stack: jax/jaxlib
  0.10.2, libtpu 0.0.42.1, torch 2.14 CPU. vLLM-TPU (tpu-inference) pins its own jax/libtpu, so a version
  conflict with this venv is likely. It would need a separate venv, or a careful pin match [measure/check].
- **Model mapping for Tar:**
  - The HF config has `architectures: ['LlavaQwenForCausalLM']`, `model_type: qwen2`, vocab 217,207,
    untied (`/mnt/work/tar7b_lm/config.json`). vLLM needs `rollout_vllm_hf_config_path` pointing at a
    `Qwen2ForCausalLM` config.
  - The `llm_only` safetensors can serve as the model path, or random init + sync
    (`init_with_random_weights`, `vllm_sampler.py:276-277`).
  - vLLM pads the vocabulary for TP. The Tunix transfer has head/FFN padding logic (`generate/utils.py:561-
    753`), but vocab padding of embed/lm_head for 217,207 is untested here [measure].
- **Weight sync:**
  - Non-vanilla engines use `rollout_actor = train_actor` (`rl_cluster.py:228-230`). Weights are not
    shared, so `sync_weights` runs every update (`rl_learner.py:591-609`).
  - With LoRA only `LoRAParam` is transferred (`rl_cluster.py:1153-1157`), which needs
    `rollout_vllm_lora_config` and qwix→HF LoRA key names to match `LORA_TO_HF_MAPPINGS`.
  - **But** `sync_weights` also copies the *full* actor state to `pinned_host` every update
    (`rl_cluster.py:1158-1163`). That is ≈15 GB D2H per update, unused by GRPO. It would need patching.
- **HBM:**
  - Colocated vLLM keeps a second copy of the backbone (≈3.8 GiB/chip at TP=4) plus a KV pool
    (`hbm_utilization`).
  - TPU_0 already peaks at 31.2 GiB, so A.4(a) is a prerequisite.
- **Our patches:**
  - Forbidden tokens: the class swap targets the vanilla `Sampler.__call__`. With vLLM it would have to go
    through `rollout_vllm_sampling_kwargs`, which are set as attributes on `SamplingParams`
    (`vllm_sampler.py:492-510`), e.g. `logit_bias` [check].
  - Continuation: `tar_rlvr/train/continuation.py` drives the vanilla sampler and would need a rewrite.
    It is disabled in r08.
- **Assessment:**
  - Effort: 2–4 days (env, config mapping, LoRA sync, the anchor-copy patch, memory co-tenancy,
    forbidden tokens, numeric parity check of logprobs).
  - Risk: high (environment pins, extended vocab, colocated memory).
  - Payoff: potentially the largest, from continuous batching that removes the 768-tail and from paged bf16
    KV, likely 3–10× on rollout [est].
  - Do it only after the cheap fixes in D, and after confirming that rollout dominates.

---

## C. Waste

### C.1 Recompilation [src]
- **Sampler jit keys.**
  - `_compiled_prefill_fn = jax.jit(..., donate_argnums=(1,), static_argnames=('echo',))` and
    `_compiled_decode_fn = jax.jit(..., donate_argnums=(1,))` (`sampler.py:245-250`). The cache key is the
    pytree structure plus the shapes of `_SamplingState`.
  - Static (`pytree_node=False`) fields: `sampling_mode`, `num_input_tokens`, `temperature`,
    `sampling_parameters{top_p,top_k}` (`sampler.py:79-93`).
  - Traced: `total_sampling_steps`, `decoding_step`, `forbidden_token_ids` (pytree leaves, no recompile).
  - Shape-determining values: B, `max_prompt_length` (prompts are left-padded to 384, `sampler.py:814-826`),
    and `max_prompt_length + max_generation_steps` (= `token_buffer` width).
- **Distinct programs in r08.** Each pair is compiled once and then cached:
  - train: B=16, T=0.8, top_k=None
  - eval greedy: B=32, T=1.0, top_k=1
  - eval greedy tails: B=20 (500 mod 32) and B=16 (CoVA 48 = 32+16), both T=1.0
  - eval sampled: B=32, T=0.8
  - In total ≈5 prefill+decode pairs. Rollout B=32 would reuse the eval-sampled pair.
  - Fix for the tail shapes: pad eval chunks to the batch size, or pick a batch that divides 500 and 48.
- **Recompile hazards:**
  - A prompt longer than `max_prompt_length` is not truncated. The pad length jumps to
    `next_power_of_2(len)` (`sampler.py:815-816`). That gives a new sampler shape *and* a new train-step
    shape (`prompt_ids` width), and if `pad + 768 > kv_cache_size` a `ValueError` (`sampler.py:828-833`).
    Not triggered in r08: max prompt is 247 tokens for GSM8K train, 192 for test-500, and 162 for CoVA-48
    (tokenised with the chat template here).
  - LoRA updates do not recompile: same Variables, shared weights.
- **Train step:** `nnx.jit(train_step)` (`T/sft/peft_trainer.py:421-422`) sees fixed `[8,384]+[8,768]`.
  There is no per-step recompile.

### C.2 Padding [src]
- **Decode early exit exists:** `while_loop` with `cond = step < total & any(~done)`
  (`sampler.py:689-694`). It is per call, so every call runs to its *longest* row, and finished rows keep
  computing.
  - r08 truncation rate is 0.8–1.6% per row. So P(a 16-row call hits 768) ≈ 15–25%, and ≈27–45% for 32
    rows [est].
  - For CoVA eval (6.25% truncation), 64% of 16-row calls run the full 768 steps.
  - Useful work fraction ≈ mean length / E[max length per call] ≈ 158 / ~430 ≈ 35% at B=16 [est].
- **Train step always pads to 384 + 768 = 1152 tokens:**
  - Completions are padded to `max_tokens_to_generate` (`grpo_learner.py:243-250`). Prompts arrive
    left-padded to 384 from the sampler (`sampler.py:818-826`, `grpo_learner.py:252`).
  - Real lengths: prompt median 91, completion mean 158. So ≈78% of train-step token positions (and the
    `[rows,768,217207]` f32 logits) are padding [est].
- **Prompt budget oversized:** 384 vs a max of 247. `max_prompt_length: 256` is config-only and safe for all
  three sets (C.1). Effects:
  - kv_cache 2048 → 1024: KV memory and per-step attention reads halve.
  - Prefill drops by 33%.
  - Train seq 1152 → 1024 (−11%).

### C.3 Eval [src + est]
- **Volume per eval:**
  - gsm8k: 500 greedy + 500×16 sampled = 16 + 250 calls at B=32.
  - cova: 48 + 768 = 2 + 24 calls.
  - Total ≈ 292 calls of B=32, against 8 calls of B=16 per training update.
- **Cost:** ≈ 40–65 updates' worth of rollout per eval [est]. With 7 evals (0, 50, …, 300, plus the final
  one in `grpo.py:286`), that is **~300–450 update-equivalents of rollout over a 300-update run**. Eval may
  cost as much as, or more than, all training rollouts [measure with `eval/*/seconds`].
- **Cacheable:**
  - Step-0 eval of the base model is deterministic for greedy decoding, and identical across runs that share
    model, prompts, forbid list and lengths. Sampled decoding is reproducible too: seed=None →
    `PRNGKey(0)` (`sampler.py:835-836`). Cache it on disk keyed by config hash.
  - Prompt tokenisation is CPU-only and negligible.
- **Prefill-once-for-G is not worth it.** 16 copies of a ≤247-token prompt cost one ~6k-token prefill per
  call (≲0.1 s [est]), against hundreds of decode steps. Same for eval.
- Side note (not speed): every sampler call uses the same `PRNGKey(0)` stream (`sampler.py:835-838`).
  Rows are independent within a call, but row *i* sees the same noise in every call.

---

## D. Ranked candidates (re-ranked with the measured breakdown)

Baseline: 36.6 h per 300-update run with 7 evals (eval 55.7%, rollout 42.5%, train 1.7%).
Speedups are given against the whole run unless stated otherwise.

| # | Change | Where | Expected effect | Effort | Risk |
|---|---|---|---|---|---|
| 1 | **Shrink eval.** pass@16 on a 100-prompt GSM8K subset (`eval.k_prompts: 100`; 250 → 50 sampled calls), greedy still on all 500 | config | eval 10,484 → ≈3,600 s; run 36.6 → ≈23 h (**−37%**) | 0.1 h | low (pass@16 CI wider) |
| 2 | **Fewer evals**: `eval.every: 100` (0, 100, 200, 300) and cache the step-0 eval for reuse across runs with identical model/prompts/settings | config + ~1 h cache in telemetry | with #1: 4 evals (3 if step 0 is cached) → run ≈ 19 h (**−48%**) | 0.1–1 h | low (coarser curve) |
| 3 | **`rollout_micro_batch_size: 2`** (32 seqs/call) | config | rollout −27% (measured proxy: 1.47× time for 2× seqs) → run −11% now, −20% after #1/#2 | 0.1 h + 2-update dry run | low (eval@32 already fits alongside training) |
| 4 | `max_prompt_length: 256` (kv_cache 2048 → 1024) | config | rollout −10…25% [est] (KV reads halved; attention over 1024 not 2048) | 0.1 h (+ assert prompt ≤ 256 at load) | low; prompt lengths verified |
| 5 | Profile one decode step on TPU (XLA dump of the decode while-body) | measurement, between runs | decides whether #8/#9/#10 are worth doing: 39–54 ms/step vs ≈5 ms roofline | 1 h | none |
| 6 | Log max completion length per sampler call (`time/rollout_max_len`) | telemetry, timing-only | gives measured ms per decode step | 0.3 h | none |
| 7 | Sharded, committed KV/token buffers (class-swap `init_sample_state`) | `grpo.py` patch | −3.5…14 GiB on TPU_0; prerequisite for 64–128 seqs/call | 2–4 h | med |
| 8 | Last-token-only prefill logits | `tar.py`/`grpo.py` | frees 5–40 GiB of prefill temp; little time saved by itself | 1–2 h | low–med |
| 9 | With 7+8: 4–8 prompts per call (64–128 seqs) | config | rollout further −30…60% [est], if the sublinear scaling from 16→32 continues | after 7/8 | med |
| 10 | `ModelConfig.dtype=bf16` | `tar.py` | KV/activations ÷2; faster decode if f32 converts materialise (#5 tells) | 0.5 h + parity check | med (numerics change vs r06/r07) |
| 11 | TP mesh for rollout (only if #5 shows per-step weight all-gather) | config / rollout model | possibly the largest rollout win | 2–6 h | med–high (vocab 217,207 not divisible by 4) |
| 12 | vLLM / sglang-jax backend | env + config + patches | rollout 3–10× (continuous batching removes the 768 tail) | 2–4 days | high (not installed; jax/libtpu pins) |
| 13 | Train-step length bucketing | `grpo.py` | train −40…60%, but train is 1.7% of the run → **<1% of the run** | 3–5 h | med — **demoted** |
| 14 | Remat for a bigger train micro-batch | blocked | <1% of the run | high | high — **skip** |
| — | `max_completion_length: 512` | config | rollout −15…25% (tail) | 0.1 h | changes the experiment (truncation ↑) |

**Suggested for the next run, config only:** #1 + #2 + #3 + #4.
- Estimated ≈ 36.6 h → **≈ 14–16 h**: training ≈ 300 × (137 × ~0.85 + 7.5) s ≈ 10.3 h, plus 3–4 evals × ~1.0 h.
- One 2-update dry run checks memory for #3 + #4 together.
- Next: #5 + #6, both cheap measurements. Then #7/#8 → #9 if the decode step turns out bandwidth-bound, and #11/#12 only if generation still dominates after that.

---

## Needs measurement
1. **ms per decode step** at B=16 and B=32 (from the r08 timers and per-call max lengths), and a one-off XLA
   dump / profile of `jit__decode_fn` on TPU. Look for **all-gather of weights inside the while body**, for
   materialised bf16→f32 weight converts, and for KV replication. This decides between #10 and #5/#8.
2. Actual sharding of `sampling_state.cache[...]['k']` after prefill on TPU (replicated `P()` on the CPU
   compile, but TPU memory numbers suggest otherwise). Also live-buffer bytes on TPU_0 vs TPU_1 right after a
   rollout call, using `jax.live_arrays()` grouped by device.
3. ~~Eval seconds per set at batch 32~~ **answered**: GSM8K 9,136 s, CoVA 1,348 s; greedy and sampled are not timed separately.
4. ~~Train-step time~~ **answered**: ≈0.44 s per 8-row micro-step, 7.5 s per update (3.9%).
5. ~~Eval batch 32 OOM?~~ **answered**: it fits, both before and after training (dry run 2 and the r08 step-0 eval).
6. Host overhead per sampler call. `Sampler.transformer` re-runs `nnx.merge` on every access
   (`sampler.py:260-264`), 2–3 times per call. Also `device_get` and decode of outputs.
7. TPU f32 matmul precision in use (it sets the f32-vs-bf16 speed gap for #8).
8. For vLLM: whether a vllm-tpu/tpu-inference build exists that matches jax 0.10.2 / libtpu 0.0.42.1, and
   whether the 217,207-row embed/lm_head transfers with vocab padding.
