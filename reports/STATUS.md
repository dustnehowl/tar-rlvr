# Status log (newest first)

## 2026-12-15 01:10 UTC — r08 shutdown (11-29) and resume attempt: blocked, VM is now v6e-1

**Shutdown, 2026-11-29 17:08 UTC**:
- r08 received SIGTERM from PID 1 (VM shutdown, not a training error).
- Last logged update: 78 (189 s/update).
- Checkpoints `/mnt/work/ckpt/r08-gsm8k-textonly-g16/actor/{71,76}`, both committed; metadata `global_step: 76`.
- W&B reached about update 75. Step-50 eval is unchanged from the 11-29 report (GSM8K pass@1 0.5859).

**Resume prep (committed, not yet run)**:
- Config `configs/tpu_v6e_7b_r08_gsm8k.yaml`:
  - `max_steps` 300 → 150 (no LR schedule, so the first 150 updates see the same data in the same order);
  - `eval.k_prompts: 100`: sampled GSM8K eval on the first 100 of test-500; greedy stays on all 500; CoVA-48 is unchanged (48 < 100);
  - `rollout_micro_batch_size` 1 → 2;
  - `max_prompt_length` 384 → 256.
- **Resume data-skip bug fixed** (`grpo.py`):
  - Tunix fast-forwards the data iterator by `train_steps × actor grad-acc`.
  - `train_rows_per_step` doubles actor grad-acc to 16, so a resume at 76 would have skipped 1,216 prompts instead of 608.
  - With `max_steps: 150` (1,200 prompts) that would have run 0 updates.
  - Now set to `train_steps × (batch_size / train_micro_batch_size)`.

**Resume attempt, 00:57 UTC: failed at mesh build**.
- `jax.devices()` returns 1 TPU. Instance metadata: `accelerator-type v6e-1`, `ct6e-standard-1t`.
- r08 was configured and memory-checked on v6e-4: mesh `[[4,1]]`, TPU_0 peak 20.45 GiB with fsdp over 4.
- Nothing was trained. No checkpoint or metrics changed.
- Side note: `run_queue.sh` printed "exit 0" for the crash because `$(date)` resets `$?` before it is echoed.

**Blocked on**: a v6e-4 VM, or a decision to run on 1 chip. 7B in f32 compute on one 31 GiB chip is unlikely to fit, and would change the mesh/numerics.


## 2026-11-29 15:30 UTC — r08 update-50 report

**Training, updates 0–49** (window means, first 20 vs last 20):

| metric | updates 0–19 | updates 30–49 |
|---|---|---|
| reward_mean | 0.632 | 0.668 |
| learnable_frac | 0.881 | 0.831 |
| all_zero_frac | 0.037 | 0.025 |
| tokens_median | 159.2 | 193.7 |
| forbidden-token completions | 0 | 0 |

- Training reward is all free-form; MC is not in the training set, so there is no MC split.
- s/update, excluding eval: 210.6 (mean over updates 1–49).

**Eval (step 0 → step 50)**

| set | greedy | pass@1 | pass@16 | greedy tokens med | greedy trunc |
|---|---|---|---|---|---|
| GSM8K test-500 | 0.586 → **0.682** | 0.478 → **0.586** | 0.914 → 0.928 | 180 → 218 | 0.010 → 0.000 |
| CoVA free-form 48 | 0.312 → 0.292 | 0.224 → 0.268 | 0.708 → 0.812 | 245.5 → 343.5 | 0.062 → 0.083 |

Eval took 9,189 s for GSM8K and 1,358 s for CoVA.

**Prompts seen**: 400 distinct — every prompt seen once, none twice or three times. This holds by construction: one shuffled epoch of 7,473 unique questions, and 50 updates × 8 prompts = 400.

**W&B**: training metrics up to update 48 are uploaded. The step-50 eval uploads once update 52 is logged, because the sidecar holds each step back by 2 updates.

## 2026-11-29 10:50 UTC — pipeline profile written (`reports/analysis/pipeline_profile.md`)

r08 timers, updates 1–11: **194.5 s/update**. Breakdown:
- rollout 186.8 s (96%; 8 calls × 23.4 s, 16 seqs each);
- update_actor 7.5 s (3.9%);
- old-logps 0 (skipped at num_iterations=1);
- reward 0.1 s.

Eval: 10,484 s per eval (GSM8K 9,136 / CoVA 1,348). Projected over the whole run (300 updates, 7 evals, ≈36.6 h):
- **eval 56%**;
- rollout 42%;
- train step 2%.

Batch-32 eval calls take 34.3 s per 32 sequences vs 23.4 s per 16, so `rollout_micro_batch_size: 2` should give about −27% rollout time.

Top config-only changes for the next run:
- pass@16 on 100 GSM8K prompts;
- eval every 100;
- 2 prompts per rollout call;
- `max_prompt_length` 256.

Together these come to ≈14–16 h instead of 36.6 h (estimate). r08 itself is unchanged.

## 2026-11-29 09:55 UTC — r08 step-0 eval done; W&B step 0 uploaded (after a sidecar fix)

**Step-0 eval** (base model, text-only, neutral prompt; 0 forbidden tokens, img_frac 0):

| set | greedy | pass@1 | pass@16 | greedy tokens med | trunc | eval time |
|---|---|---|---|---|---|---|
| GSM8K test-500 | 0.586 | 0.478 | 0.914 | 180 | 0.010 | 9,136 s (2.5 h) |
| CoVA free-form 48 | 0.312 | 0.224 | 0.708 | 245.5 | 0.062 | 1,348 s (0.4 h) |

Total eval at step 0: 10,484 s (2.9 h). Updates 0–2: 314 / 217 / 163 s (excl. eval). Update 0 reward_mean 0.648.

**W&B**: the first check found only `eval/gsm8k` at step 0. The CoVA eval and all step-0 training metrics were missing.
Cause: during a multi-hour eval, `metrics.jsonl` sat idle for more than 10 min, so the sidecar treated it as end-of-run and finalized step 0 early.
Keys that arrived later for that step were then dropped. This would have recurred at every eval.
Fix (`scripts/wandb_sync.py`, sidecar only, no training change):
- no idle-finalize when `--until-pid` is set;
- late keys for an already-uploaded step are uploaded at that same `train_step` instead of being dropped;
- new `--backfill-from`.
Sidecar restarted with `--backfill-from 0`. W&B now has step 0 complete: GSM8K 0.586, CoVA 0.3125, reward_mean 0.648, `time/update_wall_s` 314.
The GSM8K step-0 point appears twice, both with the same value.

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
