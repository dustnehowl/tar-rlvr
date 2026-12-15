# r08 GSM8K text-only GRPO — update 150 report

**Run**: r08-gsm8k-textonly-g16, Qwen-2.5-7B + LoRA r32/a64, lr 1e-5, beta 0, G=16  
**Data**: GSM8K train 7,473 (text-only, neutral prompt), 8 prompts/update  
**Hardware**: v6e-4 (4 TPU chips), ct6e-standard-4t  
**Timeline**: updates 0–76 on 2026-11-29, resume 77–149 on 2026-12-15 (from checkpoint 76)  
**W&B**: step 0–150 synced

## Eval results (greedy on GSM8K test-500, CoVA free-form 48)

| step | GSM8K greedy | GSM8K pass@1 | GSM8K pass@16 | CoVA greedy | CoVA pass@1 | CoVA pass@16 |
|------|-------------|-------------|--------------|-------------|-------------|-------------|
| 0    | 0.586       | 0.478       | 0.914        | 0.312       | 0.224       | 0.708       |
| 50   | 0.682       | 0.586       | 0.928        | 0.292       | 0.268       | 0.812       |
| 100  | 0.680       | 0.616       | 0.920        | 0.354       | 0.266       | 0.833       |
| 150  | **0.714**   | **0.651**   | 0.920        | **0.375**   | 0.284       | 0.792       |

- GSM8K greedy: +12.8pp (0.586 → 0.714). Steady improvement; slight plateau at step 100 then continued gain.
- CoVA greedy: +6.3pp (0.312 → 0.375). Transfer to out-of-distribution math, with a dip at step 50 then recovery.
- GSM8K pass@16 saturated near 0.92 throughout — ceiling on these problems with current model capacity.
- GSM8K tokens_median grew from 180 → 277 (longer reasoning chains). Truncation stayed ≤1%.

## Training reward (window means)

| window   | reward_mean | learnable_frac | wall s/update |
|----------|-------------|----------------|---------------|
| 0–19     | 0.632       | 0.881          | 211           |
| 20–49    | 0.681       | 0.829          | 214           |
| 50–76    | 0.707       | 0.782          | 216           |
| 77–99    | 0.721       | 0.777          | 143           |
| 100–124  | 0.743       | 0.745          | 145           |
| 125–149  | 0.772       | 0.635          | 148           |

- Training reward rose from 0.63 to 0.77. No collapse, no NaN.
- learnable_frac declining (0.88 → 0.64): model is solving more problems perfectly (all 16 correct → advantage 0 → nothing to learn). Expected with GRPO on GSM8K.
- all_zero_frac stayed near 0 (no batches where all 16 samples are identical).
- Wall time dropped from ~215s to ~145s after resume due to `rollout_micro_batch_size` 1→2.

## Pipeline issues found and fixed

1. **run_queue.sh exit-code bug**: `$(date)` in the echo line was resetting `$?` before it was saved, so crashes reported exit 0. Fixed: save `$?` immediately after `wait $pid`.
2. **No TPU device guard**: added startup check — aborts if `jax.device_count() < 4`.
3. **wandb sidecar died mid-run**: sync process stopped at step 76. The sidecar likely exited when the first VM was terminated (11-29 shutdown) and was not restarted by the resume. Had to manually run `wandb_sync.py` after training finished. **Recommendation**: add sidecar health check in `run_queue.sh` (restart if PID is dead but training is still running).
4. **12-15 00:57 failed resume**: VM was allocated as v6e-1 instead of v6e-4 (flex-start gave a smaller instance). Mesh build failed but exit-code bug masked it as exit 0. Now guarded by the device count check.

## Checkpoints

- `/mnt/work/ckpt/r08-gsm8k-textonly-g16/actor/148` and `/150` on disk.
- Old checkpoints (71, 76) were overwritten by the resume run.

## No issues found

- No NaN, Inf, or OOM during training.
- LoRA update L2 = 0.5625 at final step (gradients flowing).
- No forbidden-token completions (img_frac = 0 throughout).
- Data skip on resume appears correct (batch rewards at step 77 do not duplicate earlier patterns).
- Reward granularity changed from 1/16 to 1/32 after resume — expected from `rollout_micro_batch_size` 1→2 (averaging 2 prompts per rollout batch).

## Summary

Training is healthy. GSM8K accuracy improved steadily (+12.8pp greedy), with positive transfer to CoVA (+6.3pp). The main operational issue was the wandb sidecar dying silently — recommend adding a health-check loop. The exit-code bug and device guard are now fixed and pushed.
