# sglang-jax rollout 엔진 시험 (2026-12-15, 진행 중)

r08 update 시간의 약 93% (88 s 중 82 s) 가 rollout 이라, Tunix 내장 `rollout_engine="sglang_jax"` 를 시험하는 중. **아직 측정값 없음.**

## 상태

- r08 학습은 12:34 UTC 에 중지. 마지막 체크포인트 194 (update 195–199 와 step-200 eval 은 버려짐).
- 별도 환경 `/mnt/work/venv312-sgl` (Python 3.12): upstream `sgl-project/sglang-jax` 태그 `v0.1.0rc0`, `google-tunix==0.1.7`, `jax==0.10.2`, `flax==0.12.4`, `transformers==4.57.6`, `datasets==4.0.0`. 학습 venv (`venv311`) 는 건드리지 않음. 설치 스크립트: `scripts/sgl/setup.sh`.
- rollout 전용 벤치마크 `scripts/sgl/bench_rollout.py`: r08 설정 (8 프롬프트 × G16, temperature 0.8, 최대 768 토큰, 금지 토큰) 으로 update 4 회분을 생성만 하고 시간 / 토큰 수 / peak HBM 을 잰다. 첫 회는 컴파일 포함이라 제외. LoRA 는 초기 상태 (B=0). 채점·gradient·가중치 갱신은 하지 않음.

## 지금까지 막힌 곳

1. **PyPI 의 `sglang-jax` 0.0.1.post1 은 쓸 수 없음**: LoRA API 없음, jax~=0.6.2. upstream 태그를 git 에서 설치해야 함 (Python >= 3.12 필요).
2. **`architectures: LlavaQwenForCausalLM`** 을 sglang-jax 가 모름. config 만 `Qwen2ForCausalLM` 으로 바꾼 사본 디렉토리 `/mnt/work/tar7b_lm_sgl` (가중치는 심볼릭 링크) 로 우회. 엔진은 `load_format=dummy` 로 뜨고 가중치는 Tunix 가 메모리에서 넘긴다.
3. **vocab 217,207 이 tp=4 로 안 나뉨**: sglang-jax 는 `embed_tokens` / `lm_head` 를 vocab 축으로 `tensor` 축에 나누는데 (`kernel_axes=("tensor", None)`), 나누어떨어지지 않는 경우를 처리하지 않아 모델 생성에서 `ValueError`. 우회: 엔진 쪽 config 의 vocab 을 217,208 로 올리고, 가중치 전달 때 0 행 하나를 덧붙이고, 덧붙인 id 는 `logit_bias` 로 막음.
4. **Tunix `SglangJaxSampler.update_params` 가 `to_hf_hook_fns` 를 전달하지 않음**: 저장만 하고 `transfer_state_with_mappings(key_mapping_hook_fns=...)` 로 넘기지 않는다. 그래서 3 의 패딩을 설정으로 넣을 수 없어, 벤치마크 스크립트 안에서 그 함수를 감싸 넣었다.

3 과 4 는 upstream 에 보고하거나 고칠 만한 후보. 우회는 벤치마크 스크립트 안에만 있고 설치된 패키지는 수정하지 않았다.

## 아직 모르는 것

- 우회한 상태로 엔진이 실제로 뜨고 생성하는지 (실행 중).
- vanilla 대비 속도. 같은 프롬프트로 vanilla 도 돌려 비교할 예정.
- 엔진이 가중치를 한 벌 더 들고 있을 때 학습 step 과 함께 HBM 에 들어가는지.
- 매 update 의 가중치 동기화 시간 (Tunix 는 LoRA 만이 아니라 전체 state 를 다시 넘긴다).
- 체크포인트를 넣었을 때 두 엔진의 샘플 분포가 같은지.
