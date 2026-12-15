# r08 RL 파이프라인 최적화 (2026-12-15)

## 병목 분석

r08 학습 파이프라인의 wall time 분석 (update 1–149 평균):

| 단계 | 비중 | 시간 |
|------|------|------|
| rollout (샘플 생성) | **96%** | ~134s |
| actor update (학습) | ~4% | ~6s |
| reward 계산 | <0.1% | ~0.1s |

rollout은 vanilla JAX autoregressive generation으로, 최적화된 inference 엔진 (vLLM, SGLang 등)을 사용하지 않는 상태.

## 적용한 최적화

### 1. `rollout_micro_batch_size` 2 → 4

rollout 호출 1회당 처리하는 프롬프트 수를 2에서 4로 증가. 8개 프롬프트/update 기준 rollout 호출 횟수가 4회 → 2회로 절반.

- 학습 수식에 영향 없음: 같은 프롬프트, 같은 temperature, 같은 generation → 동일한 reward/gradient
- KV cache 크기 동일: `pow2(256+768) = 1024` (변경 전후 같음)

**메모리 사용**:

| | TPU_0 peak | TPU_1-3 peak | 한도 |
|---|---|---|---|
| micro=2 (이전) | ~20.45 GiB | ~12.43 GiB | 31.25 GiB |
| micro=4 (적용) | 17.97 GiB | 12.43 GiB | 31.25 GiB |
| micro=8 (시도) | OOM (17.63 GiB 필요, 9.15 GiB 여유) | - | - |

micro=8은 prefill 단계에서 OOM. micro=4가 최적점.

### 2. `wandb_sync.py`에 `--step-offset` 추가

체크포인트 resume 시 Tunix가 step을 0부터 다시 세는 문제 해결. wandb에 이미 step 0–150이 올라가 있으면 새 데이터(step 0, 1, 2...)가 "이미 업로드됨"으로 무시됨.

`--step-offset N`을 지정하면 metrics.jsonl의 step에 N을 더해서 업로드. 예: checkpoint 150 resume 시 `--step-offset 151`.

## 속도 비교

| 설정 | wall s/update | rollout 호출 | 개선율 |
|------|-------------|-------------|--------|
| micro=1 (원본, 11-29) | ~215s | 8회/update | 기준 |
| micro=2 (12-15 1차 resume) | ~145s | 4회/update | 33% ↓ |
| **micro=4 (최적화 후)** | **~80s** | **2회/update** | **63% ↓** |

## 시도했으나 불가한 것

### SGLang JAX rollout engine

Tunix 0.1.7에 `sglang_jax` rollout engine이 내장되어 있고 LoRA도 지원하지만, `sglang-jax` 패키지가 `jax~=0.6.2`, `flax~=0.10.7`을 요구. 현재 환경 (`jax==0.10.2`, `flax==0.12.8`)과 호환 불가.

continuous batching, paged KV cache 등 inference 최적화가 적용되면 rollout 시간을 추가로 50%+ 줄일 수 있을 것으로 예상되나, jax/flax 버전 호환 문제로 현재는 적용 불가.

### `rollout_micro_batch_size=8`

모든 프롬프트를 1회 호출로 처리하려 했으나 prefill OOM (128 시퀀스 × 1024 KV cache).

## 남은 최적화 여지

- **eval 비용 절감**: 현재 eval이 전체 run time의 ~30% 차지. `eval_every` 증가, `k_prompts` 축소로 줄일 수 있음 (학습 자체가 아닌 측정 비용)
- **SGLang JAX**: jax 0.10 호환 버전이 나오면 적용 가능. rollout 시간 50%+ 추가 절감 예상
- **vLLM rollout**: Tunix에 vLLM engine도 있으나 GPU 중심이라 TPU에서는 미확인
- **async rollout-train overlap**: rollout과 actor update를 파이프라인으로 겹치면 ~6s/update 추가 절감 가능 (Tunix 수준 변경 필요)
