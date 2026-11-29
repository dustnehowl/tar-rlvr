# Status log (newest first)

## 2026-11-29 06:40 UTC — r08-gsm8k-textonly-g16 launched (dry runs done)

**Run**: `r08-gsm8k-textonly-g16`, config `configs/tpu_v6e_7b_r08_gsm8k.yaml`, commit `e2135a1`, started 06:33 UTC via `run_queue.sh`, tags gsm8k / text-only / g16.
W&B: https://forge.coreweave.com/wandb/dustnehowl/tar-rlvr/runs/r08-gsm8k-textonly-g16 — sidecar authenticated (`.env` key) and created the run;
first upload happens after the step-0 eval (~3.4 h, estimate below). Step-0 upload **not yet confirmed**.

**Setup**: GSM8K train 7,473 → 300 updates × 8 prompts × G16 = 128 samples/update (2,400 prompts, 0.32 epoch, each prompt seen at most once).
Neutral prompt, `<im_start>`/`<S0-2>` banned by sampler logits mask, token-mean, lr 1e-5, beta 0, LoRA r32/α64, 768-token budget.
Eval every 50 updates (0…300, incl. a final eval after update 300): GSM8K test-500 + CoVA free-form 48, greedy + 16 samples, eval batch 32.

**Dry run 1 — CoVA text-only (r08 original plan, superseded)**: 198 train / 48 validation after MC exclusion (not ~240).
Update 0 rollout: 8 × 16 = 128 completions, **0 with forbidden tokens** (step-0 assert passed); eval img_frac 0.
**Train step OOM** with 16 rows/micro-batch (HLO temporaries 49.3 G > 31.25 G). No s/update.

**Fix**: `grpo.train_rows_per_step: 8` — each 16-row group is trained as 2 × 8 rows, actor grad accumulation 8 → 16, still 8 prompts × 16 per optimizer update.
Side effect: token-mean denominator is per 8-row half, not per group.

**Dry run 2–3 — GSM8K** (2–3 updates, small eval sets):

| | |
|---|---|
| train step (8 rows) | fits; LoRA update L2 0.10 / 0.13 (non-zero) |
| peak HBM | TPU_0 20.45 GiB, TPU_1–3 10.43 GiB (of 31.25) |
| s/update (excl. eval) | 312.6 (update 0, incl. compile), **217.0** (update 1) |
| samples/update | 128 |
| forbidden-token completions | 0 every update; img_frac 0 (train + eval) |
| eval batch 64 | prefill OOM (13.5 G > 9.15 G free) → **batch 32**, works before and after training |
| reward_mean / learnable_frac, update 0–1 | 0.648 / 0.625, 0.555 / 1.0 |
| step-0 eval (small subsets) | GSM8K greedy 0.469 (32 prompts), CoVA-48 greedy 0.312 |

**Projected cost** (from dry-run per-call times, rough): training 300 × ~217 s ≈ 18 h; one full eval ≈ 3.4 h
(GSM8K 500 × 17 gens ≈ 266 sampler calls × ~40 s + CoVA ≈ 26 × ~55 s) × 7 evals ≈ 24 h. **Total ≈ 42 h — eval is more than half.**

**Caveats**
- The "October reasoning test" GSM8K-500 is not on this machine (repo history starts 11-03; home was wiped). Reconstructed as
  `openai/gsm8k` test `.shuffle(seed=0).select(range(500))` — may not be the same 500.
- `math_match` with `numeric: true` (GSM8K only) strips thousands separators ("1,000" was scored wrong before).
- Pushing from this session fails (no git credentials here); `e2135a1` and this status commit are local until pushed from your terminal.
- Profiling side task: code analysis done (draft in scratchpad); the measured breakdown comes from r08's `time/*` metrics → `reports/analysis/pipeline_profile.md`.
