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
| 11-29 dry run (micro=1, kv_cache 2048) | 20.45 GiB | 10.43 GiB | 31.25 GiB |
| micro=4 (적용) | 17.97 GiB | 12.43 GiB | 31.25 GiB |
| micro=8 (시도) | OOM (17.63 GiB 필요, 9.15 GiB 여유) | - | - |

micro=8은 prefill 단계에서 OOM. micro=4가 최적점.

### 2. `wandb_sync.py`에 `--step-offset` 추가

체크포인트 resume 시 Tunix가 step을 0부터 다시 세는 문제 해결. wandb에 이미 step 0–150이 올라가 있으면 새 데이터(step 0, 1, 2...)가 "이미 업로드됨"으로 무시됨.

`--step-offset N`을 지정하면 metrics.jsonl의 step에 N을 더해서 업로드. 예: checkpoint 150 resume 시 `--step-offset 151`.

## 속도 비교

| 설정 | wall s/update | rollout 호출 | 개선율 |
|------|-------------|-------------|--------|
| micro=1 (11-29, update 1–78) | 212.1s | 8회/update | 기준 |
| micro=2 (12-15 1차 resume, update 77–149) | 145.6s | 4회/update | 31% ↓ |
| **micro=4 (update 151–199)** | **88.3s** | **2회/update** | **58% ↓** |

평균은 `time/update_wall_s` 실측값 (각 구간 첫 update 제외). 구간마다 completion 길이가 달라 순수한 A/B 비교는 아님. micro=2 의 peak HBM 은 측정하지 않았음 (위 메모리 표의 첫 행은 11-29 dry run 수치).

## 시도했으나 불가한 것

### SGLang JAX rollout engine (2026-12-15 정정)

처음에 "jax/flax 버전 호환 불가"라고 적었으나 틀린 결론이었음. 확인된 사실:

- PyPI 의 `sglang-jax` 0.0.1.post1 은 오래된 릴리스 (jax~=0.6.2, LoRA 없음). 이걸 학습 venv 에 설치했다가 jax/flax/transformers/datasets/huggingface_hub 가 바뀌어 되돌림. **되돌린 뒤 venv 는 원래와 같지 않음**: datasets 5.1.0 → 4.0.0, transformers → 4.49.0, huggingface_hub → 0.34.6 (원래 버전 기록 없음).
- upstream `sgl-project/sglang-jax` 태그 `v0.1.0rc0` (2026-08-29) 은 `jax[tpu]==0.10.2` 고정 (현재 환경과 동일), static LoRA 포함, Tunix 0.1.7 의 `SglangJaxSampler` 가 쓰는 `ServerArgs` 인자 22 개와 `model_runner.model_state_leaves` / `model_config.get_total_num_kv_heads()` 가 모두 존재 (소스 대조만 함, 실행은 안 함).
- 남은 걸림돌: `requires-python >=3.12` (학습 venv 는 3.11), `flax==0.12.4` / `transformers~=4.57.1` 고정, Tar-7B (vocab 확장 Qwen2.5) 가 sglang-jax 의 qwen2 모델로 로드되는지, rollout 엔진이 가중치를 따로 한 벌 더 들고 있어 HBM 이 맞는지, `forbid_tokens` 를 `logit_bias` 로 옮기는 것.

속도 향상 폭은 측정한 적 없음.

### `rollout_micro_batch_size=8`

모든 프롬프트를 1회 호출로 처리하려 했으나 prefill OOM (128 시퀀스 × 1024 KV cache).

## 남은 최적화 여지

- **eval 비용 절감**: 현재 eval이 전체 run time의 ~30% 차지. `eval_every` 증가, `k_prompts` 축소로 줄일 수 있음 (학습 자체가 아닌 측정 비용)
- **SGLang JAX**: 별도 Python 3.12 venv 에 upstream v0.1.0rc0 을 설치해 Tunix 내장 `rollout_engine="sglang_jax"` 를 시험 (위 정정 참고). 효과는 미측정
- **vLLM rollout**: Tunix에 vLLM engine도 있으나 GPU 중심이라 TPU에서는 미확인
- **async rollout-train overlap**: rollout과 actor update를 파이프라인으로 겹치면 ~6s/update 추가 절감 가능 (Tunix 수준 변경 필요)

## 정정: `--step-offset 151` 은 잘못된 처방이었음 (2026-12-15 12:30 UTC)

150 → 300 재개 run 의 `metrics.jsonl` 은 step 번호가 두 체계로 섞여 있음:

- 텔레메트리 지표 (reward, length, time, eval 등): 0 부터 다시 셈 (`cluster.global_steps` 가 0 에서 시작). 실제 update = 값 + 150.
- actor 지표 (`learning_signal/loss`, `grad_norm`, `clip_frac`, `kl_ref`): 150 부터 이어서 셈 (정상).

76 → 150 재개 때는 둘 다 76 부터 이어졌음. 이번에만 `global_steps` 가 0 으로 돌아간 원인은 확인하지 못함.

`--step-offset 151` 사이드카 (12:10–12:27 UTC 실행, 이후 중지) 가 W&B 에 남긴 것:

- actor 지표가 train_step 301 이후에 잘못 찍힘 (실제 150–198).
- 텔레메트리 지표는 실제 150–186 구간이 올라가지 않았고, 187 이후는 한 칸 밀려 (+1) 올라감.
- 재개 직후 eval (실제 step 150 재측정) 은 올라가지 않음.

W&B history 는 지울 수 없으므로, 학습이 끝난 뒤 `metrics.jsonl` 을 올바른 번호로 정규화해 새 run 으로 다시 올리는 것이 깨끗함. 현재 사이드카는 꺼져 있어 12:27 UTC 이후 지표는 W&B 에 없음 (로컬 `metrics.jsonl` 에는 전부 있음).
