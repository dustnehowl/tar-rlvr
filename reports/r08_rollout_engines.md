# r08 rollout 엔진 벤치마크: vanilla_v2 (2026-12-15)

r08 의 update 한 번은 88.3 s 이고 그중 rollout 이 약 82 s 다. rollout 엔진만 바꿔서 줄일 수 있는지 쟀다.
학습 하이퍼파라미터는 건드리지 않았다 (8 프롬프트 × G16 = 128 생성, temperature 0.8, 최대 768 토큰, 금지 토큰 4 개).

## 결론

- Tunix main 의 `vanilla_v2` (continuous batching + paged KV cache) 로 **rollout 이 update 당 약 82 s → 약 10 s** 가 된다 (컴파일이 끝난 뒤).
- 그대로는 못 쓴다. Tunix 는 이 엔진을 Qwen3·Gemma4 에만 구현해 두었고, Tar-7B 는 Qwen2 구조다. Qwen3 구현을 Qwen2 로 옮긴 어댑터 (`scripts/sgl/qwen2_paged.py`) 를 작성해 돌렸다.
- 실제 학습 루프에서는 update 한 번이 **88.3 s → 약 21 s** (아래 "학습 루프 측정"). 칩마다 가중치 한 벌을 두는 구성은 학습과 같이 못 올라가서 tp=4 로 돌린다.
- sglang-jax 는 다섯 번 시도했으나 측정값을 얻지 못했고, Tunix main 에서 지원이 삭제되어 중단했다.

## 측정

`scripts/sgl/bench_rollout.py --engine v2 --dp 4 --tp 1 --updates 10`. GSM8K train 프롬프트를 r08 설정 그대로 사용. LoRA 는 초기 상태 (B=0). TPU v6e × 4, 칩마다 가중치 한 벌 (data parallel 4).

| update | 마스크 없음 | 마스크 있음 |
|---|---|---|
| 0 (최초 컴파일) | 267.9 s | 300.1 s |
| 1 | 67.7 | 32.9 |
| 2 | 10.9 | 9.8 |
| 3 | 67.7 | 36.9 |
| 4 | 11.0 | 37.1 |
| 5 | 11.1 | 6.8 |
| 6 | 14.9 | 11.5 |
| 7 | 11.1 | 11.4 |
| 8 | 11.6 | 6.7 |
| 9 | 11.0 | 6.6 |
| 10 | 11.0 | 14.4 |

- 뒤쪽 6 회 (update 5–10) 평균: 마스크 없음 11.8 s, **마스크 있음 9.6 s**. 초당 1,600–3,100 토큰.
- 초반의 33–68 s 는 뒤에서 재발하지 않았다. 새 배치 모양의 추가 컴파일로 보이나 컴파일 로그로 확인한 것은 아니다. 최초 컴파일을 합쳐 시작 비용이 약 400 s 든다.
- 한 update 의 시간은 가장 긴 생성의 길이에 거의 비례한다 (768 토큰까지 가면 약 11 s, 450 토큰이면 약 6.7 s → 스텝당 약 14 ms).
- peak HBM: 칩당 25.15 GiB (가중치 15.2 GiB 포함), 한도 32 GiB.
- 기준값 82 s 는 jax 0.10.2 환경의 학습 중 측정이고, 위 값은 jax 0.11.2 환경의 생성 전용 측정이다. 같은 스크립트로 기존 `vanilla` 를 다시 재지는 않았다.

W&B (그룹 `rollout-bench`): run `bench-v2-dp4-nomask`, `bench-v2-dp4-mask`. 원본 결과는 `reports/bench/*.json`.

## 금지 토큰

`vanilla_v2` 에는 기존 샘플러의 `forbidden_tokens` 에 해당하는 기능이 없다. 마스크 없이 돌리면 128 개 중 8–35 개 생성에 금지 토큰 (`<im_start>`, `<S0>`–`<S2>`) 이 나왔다.
어댑터가 logits 를 돌려주기 직전에 해당 id 를 -inf 로 만들게 했고, 그 뒤 11 회 모두 0 개였다. 한도 (768) 까지 가는 생성도 줄었다 (update 당 1–14 개 → 0–2 개).

## 어댑터 검증

`scripts/sgl/validate_qwen2_paged.py`: 같은 프롬프트 16 개를 greedy 로 기존 dense 경로 (`vanilla`) 와 paged 경로 (`vanilla_v2`) 에서 최대 128 토큰 생성해 비교.

- 9 개: 토큰이 완전히 같음.
- 6 개: dense 출력 전체가 일치하고 paged 쪽 끝에 토큰 하나가 더 있음. 종료 토큰 포함 여부의 차이로 보이나 그 토큰을 직접 확인하지는 않았다.
- 1 개: 27 번째 토큰에서 갈라짐. 양쪽 다 정상적인 풀이. 두 커널의 bf16 연산 차이로 추정하나 logits 를 직접 비교하지는 않았다.

마스크를 넣기 전의 어댑터로 한 검증이다.

## 환경

`/mnt/work/venv312-v2` (`scripts/sgl/setup_v2.sh`): Python 3.12, Tunix main `b73daf8` (0.1.9), jax 0.11.2, flax 0.12.12, tokamax 0.0.17, transformers 4.57.6. 학습 venv (`venv311`) 는 건드리지 않았다.

- `vanilla_v2` 의 TPU 커널 (`tokamax.ops.ragged_paged_attention`) 은 tokamax 0.0.17 부터 있고, 0.0.17 은 jax ≥ 0.11.1 을 요구한다. r08 학습 환경은 jax 0.10.2 다.
- Tunix main 은 C++ 확장을 빌드하므로 g++ 가 필요하다 (VM 에 설치함).

## 남은 것 (생성 전용 벤치마크 시점의 목록 — 1·2 는 아래 "학습 루프 측정" 에서 확인됨)

1. **가중치 이동 비용**: 학습용 배치 (fsdp) 와 rollout 용 배치 (dp) 사이를 옮기는 데 한 번에 11.8 s 걸렸다. 매 update 왕복하면 이득이 크게 줄어든다. Tunix `RLCluster` 의 실제 경로 (맞바꾸기) 로 재야 한다.
2. **메모리 공존**: 칩마다 가중치 한 벌을 두는 구성이 학습 step 과 함께 들어가는지 미확인. tp=4 구성은 돌려보지 않았다.
3. **환경 이전**: 학습 전체를 jax 0.11.2 + Tunix main 으로 옮겨야 한다. `tar_rlvr.train.grpo` 는 import 까지만 확인했고, 체크포인트 194 를 새 환경에서 이어받는지는 미확인.
4. **금지 토큰 마스크의 위치**: 지금은 어댑터 안의 전역 값이다. 학습 코드에 넣을 때는 `install_forbidden_tokens` 가 이 경로를 쓰도록 바꿔야 한다.
5. 어댑터 검증에서 갈라진 1 건의 logits 비교.

## 학습 루프 측정 (RLCluster, 2026-12-15 추가)

위 벤치마크는 생성 전용이었다. 같은 날 실제 학습 루프 (`scripts/train.py`, Tunix main 의 `RLCluster`, `rollout_engine: vanilla_v2`) 로 8 update 를 돌렸다. eval·체크포인트는 끔.

LoRA 를 쓰면 Tunix 는 가중치를 맞바꾸지 않는다 (`WeightPlacement.SEPARATE`): rollout 엔진이 base 가중치를 따로 한 벌 계속 들고 있고 update 마다 LoRA 파라미터만 넘긴다. 그래서 문제는 동기화 시간이 아니라 메모리였다.

| 구성 | 결과 |
|---|---|
| dp=4, tp=1 (칩마다 한 벌), 학습 8 행/step | rollout 통과, 학습 step OOM: 18.90 GiB 필요, 7.71 GiB 여유 |
| dp=1, tp=4 (4 칩에 분산), 학습 8 행/step | rollout 통과, 학습 step OOM: 18.90 GiB 필요, 16.82 GiB 여유 |
| dp=1, tp=4, 학습 4 행/step | **통과** |

통과한 구성의 update 별 시간 (run `v2-test-3`):

| update | 전체 | rollout | 학습 | 나머지 |
|---|---|---|---|---|
| 0 (컴파일) | 408.2 s | 321.7 | 78.5 | 8.0 |
| 1 | 19.6 | 4.1 | 8.4 | 7.1 |
| 2 | 20.8 | 5.3 | 8.4 | 7.1 |
| 3 | 20.5 | 4.8 | 8.4 | 7.3 |
| 4 | 19.7 | 4.2 | 8.4 | 7.1 |
| 5 | 22.5 | 7.1 | 8.4 | 7.0 |
| 6 | 20.6 | 5.2 | 8.4 | 7.0 |
| 7 | 24.3 | 5.4 | 8.4 | 10.5 |

- update 1–7 평균 **21.1 s** (r08 은 88.3 s). peak HBM 칩당 25.47 GiB / 31.24 GiB.
- 이 8 update 에는 768 토큰 한도까지 간 생성이 거의 없었다 (truncation 은 update 5 에서만 1.6%). 긴 생성이 섞이면 rollout 이 더 걸린다.
- 학습 8.4 s 는 기존 약 6 s 의 1.4 배. 4 행 분할과 jax 0.11.2 의 영향이 섞여 있고 가르지 않았다.
- "나머지" 약 7 s 의 내역 (LoRA 동기화, 엔진 해제·복구 등) 은 재지 않았다.
- LoRA L2 변화량 0.229, 보상 평균 0.48–0.65, step 0 금지 토큰 검사 통과. 학습 품질 (곡선) 은 8 update 로는 판단할 수 없다.

이를 위해 바꾼 것:

- `tar_rlvr/train/grpo.py`: `grpo.rollout_engine` (기본 `vanilla`), `grpo.rollout_v2: {dp, tp, hbm_utilization}`. vanilla_v2 면 모델 생성 전에 `tar_rlvr/model/qwen2_paged.py` 를 설치하고 금지 토큰은 그 어댑터에 건다.
- `tar_rlvr/model/tar.py`: vanilla_v2 일 때 embedding 을 vocab 축으로 나누지 않는다 (Tunix 기본값은 `tp` 로 나누는데 217,207 은 4 로 나누어떨어지지 않아 `IndivisibleError`). 학습 mesh 는 tp=1 이라 학습 쪽 배치는 같다.
- `tar_rlvr/train/telemetry.py`: eval 생성이 rollout 역할의 실제 mesh (`cluster.r2m`) 를 쓰게 함.
- `scripts/run_queue.sh`: `VENV=/mnt/work/venv312-v2` 로 환경 선택.
- `train_rows_per_step` 8 → 4 (메모리). update 한 번의 gradient 는 수식상 같고 grad accumulation 만 늘어난다.

### 종료 토큰 (2026-12-15 추가, 위 8 update 테스트 이후에 발견)

`vanilla_v2` 는 completion 의 토큰과 텍스트 끝에 EOS (`<|im_end|>`) 를 남긴다. 기존 `vanilla` 샘플러는 첫 EOS 앞에서 자른다 (r08 의 eval 기록 12,232 개 중 `<|im_end|>` 포함 0 개). 그대로 두면 텍스트 끝에서 답을 뽑는 채점이 일부 정답을 오답으로 처리하고, 학습 토큰에도 EOS 가 하나 더 붙는다.

r09 를 처음 띄웠을 때 step 0 eval 에서 드러났다 (같은 base 모델, 같은 eval 세트):

| step 0 | r08 (vanilla) | r09 첫 시도 (EOS 남음) | r09 v2b (EOS 제거) |
|---|---|---|---|
| GSM8K greedy | 0.586 | 0.508 | 0.582 |
| GSM8K pass@1 | 0.478 | 0.406 | 0.473 |
| GSM8K pass@16 | – | 0.910 | 0.910 |
| CoVA greedy | 0.312 | – | 0.312 |

- 조치: `grpo.py` 의 `install_strip_eos` 가 vanilla_v2 의 생성 결과에서 끝의 EOS 하나를 토큰·텍스트 모두에서 떼어낸다 (학습·eval). 수정 후 eval 기록 2,916 개 중 `<|im_end|>` 포함 0 개.
- **위 8 update 테스트 (`v2-test-3`) 의 보상 평균 0.48–0.65 는 이 문제의 영향을 받은 값이다.** 시간 측정에는 영향이 없다.
- 첫 시도 run `r09-gsm8k-textonly-g16-v2` 는 step 0 eval 만 하고 멈췄다. 그 숫자는 쓰지 않는다. 실제 run 은 `r09-gsm8k-textonly-g16-v2b` (15:56 UTC 시작).
- step 0 eval 소요: GSM8K 959 s + CoVA 180 s = 약 19 분 (r08 은 약 66 분).
- 어댑터 검증에서 "6 개는 paged 쪽 끝에 토큰 하나가 더 있음" 이라고 적은 것이 이 EOS 다.

### r09

`configs/tpu_v6e_7b_r09_gsm8k_v2.yaml`, run `r09-gsm8k-textonly-g16-v2b`: r08 과 같은 학습 설정을 위 구성으로 0 step 부터 300 update. 2026-12-15 15:56 UTC 시작 (15:36 의 첫 시도는 위 EOS 문제로 중단). r08 의 체크포인트는 이어받지 않는다. step 0 eval 은 r08 과 맞는다 (위 표). 그 뒤 결과는 이 문서에 없다.

결과: `reports/r09_gsm8k_v2.md` (300 update 완료, 2026-12-15 19:18 UTC).

## sglang-jax 시도 기록

Tunix 0.1.7 의 `rollout_engine="sglang_jax"` + sglang-jax `v0.1.0rc0` (`/mnt/work/venv312-sgl`). 차례로 막힌 곳:

1. PyPI 의 `sglang-jax` 0.0.1.post1 은 LoRA 가 없고 jax~=0.6.2 → git 태그에서 설치.
2. `architectures: LlavaQwenForCausalLM` 을 모름 → config 만 바꾼 사본 디렉토리.
3. vocab 217,207 이 tp=4 로 나누어떨어지지 않아 `Embed` 생성 실패 → vocab 을 217,208 로 패딩.
4. Tunix 가 `init_with_random_weights` 로 정한 `load_format="dummy"` 를 기본값으로 덮어써 디스크에서 로드 시도 → 직접 지정.
5. Tunix mesh 컨텍스트가 엔진 스레드에 보여 추적 실패 → 컨텍스트 밖에서 엔진 시작.
6. 기본 동시 요청 수 (4096) 로 샘플러를 사전 컴파일하다 OOM → 128 로 제한.
7. 가중치 전달 중 `axis 2 is out of bounds for array of dimension 2` (`_apply_transpose`) → 여기서 중단.

upstream 상태 (2026-12-15 확인, 소스만 읽음):

- Tunix: `6a0cd7ac` (2026-11-06) 에서 sglang-jax 지원 전체 삭제. 4 번과 "변환 hook 미전달" 은 고칠 코드가 없어졌다.
- sglang-jax main: LM head 는 vocab 패딩이 들어갔으나 입력 embedding (`Embed`) 은 그대로다. 3 번은 main 에서도 날 것으로 보인다 (실행 확인 안 함).

## Tunix 기여 후보

- `vanilla_v2` 에 Qwen2 지원 (paged attention 경로) 추가.
- `vanilla_v2` 에 `forbidden_tokens` 추가 (기존 `vanilla` 샘플러에는 있음).
