# r09: GSM8K text-only GRPO, vanilla_v2 rollout — 300 update 결과 (2026-12-15)

r08 과 같은 학습 설정을 rollout 엔진만 `vanilla_v2` 로 바꿔 step 0 부터 300 update 돌린 결과.
엔진 벤치마크와 어댑터 설명은 `reports/r08_rollout_engines.md`.

- run: `r09-gsm8k-textonly-g16-v2b`, config `configs/tpu_v6e_7b_r09_gsm8k_v2.yaml`, 코드 `b8709a8`
- W&B: https://forge.coreweave.com/wandb/dustnehowl/tar-rlvr/runs/r09-gsm8k-textonly-g16-v2b
- 2026-12-15 15:56 → 19:18 UTC (3 h 22 m), exit 0, 300 update, 평가 7 회, OOM/Traceback 0 건
- 체크포인트: `/mnt/work/ckpt/r09-gsm8k-textonly-g16-v2b/actor/{261,300}`

## 결론

- 300 update + 평가 7 회가 3 h 22 m 에 끝났다. r08 은 update 하나가 평균 159 s 였고 r09 는 23.4 s (6.8 배).
- step 0–150 의 평가 정확도는 r08 과 같은 범위다 (아래 표). 엔진 교체로 학습 결과가 달라졌다는 신호는 없다. 단 run 하나씩의 비교다.
- GSM8K greedy 는 0.582 → 0.718 (step 150) 까지 오른 뒤 0.69–0.72 에서 멈췄다. pass@1 은 0.473 → 0.686 으로 끝까지 조금씩 올랐다.
- CoVA (48 문항) 는 0.29–0.375 사이를 오갔고 오르는 추세가 없다.

## 평가

GSM8K test 500 문항 (greedy), 그중 100 문항 × 16 샘플 (pass@k). CoVA 48 문항.

| step | GSM8K greedy r08 | r09 | GSM8K pass@1 r08 | r09 | r09 pass@16 | CoVA greedy r08 | r09 | r09 CoVA pass@1 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.586 | 0.582 | 0.478 | 0.473 | 0.91 | 0.312 | 0.312 | 0.234 |
| 50 | 0.682 | 0.680 | 0.586 | 0.594 | 0.91 | 0.292 | 0.375 | 0.260 |
| 100 | 0.680 | 0.702 | 0.616 | 0.646 | 0.94 | 0.354 | 0.375 | 0.292 |
| 150 | 0.714 | 0.718 | 0.651 | 0.675 | 0.94 | 0.375 | 0.354 | 0.285 |
| 200 | – | 0.716 | – | 0.664 | 0.94 | – | 0.312 | 0.311 |
| 250 | – | 0.716 | – | 0.671 | 0.93 | – | 0.292 | 0.301 |
| 300 | – | 0.694 | – | 0.686 | 0.94 | – | 0.312 | 0.288 |

읽을 때 주의:

- GSM8K greedy 는 500 문항이라 표준오차가 약 0.02 다. step 300 의 0.694 와 step 150–250 의 0.716–0.718 차이는 그 안이다.
- CoVA 는 한 문항이 0.021 이다. 0.292 ↔ 0.375 는 4 문항 차이.
- r08 은 150 이후 평가 기록이 없어 200 이후는 비교할 수 없다.
- 답 길이가 학습 중 늘었다: GSM8K greedy 토큰 중앙값 177 → 275, CoVA 277 → 402. CoVA greedy 는 8–15 % 가 768 토큰에서 잘렸다 (GSM8K 는 1.0–1.6 %).

## 학습 지표 (50 update 구간 평균)

| 구간 | reward | loss | grad norm | 토큰 중앙값 |
|---|---|---|---|---|
| 0–49 | 0.677 | −0.028 | 0.0049 | 173 |
| 50–99 | 0.733 | −0.010 | 0.0039 | 225 |
| 100–149 | 0.768 | 0.009 | 0.0034 | 252 |
| 150–199 | 0.778 | 0.013 | 0.0033 | 273 |
| 200–249 | 0.799 | 0.018 | 0.0034 | 258 |
| 250–299 | 0.789 | 0.022 | 0.0034 | 273 |

- 금지 토큰이 들어간 completion: 300 update 전부 0 개 (update 당 128 completion).
- 잘림 비율 평균 0.5 %, clip 0, LoRA 변화량 L2 1.254.
- GRPO loss 는 update 마다 advantage 를 다시 중심화해서 내려가야 하는 값이 아니다. 신호는 reward 와 평가 정확도다.

## 시간

| | r08 (vanilla) | r09 (vanilla_v2) |
|---|---|---|
| update 평균 | 158.9 s (203 update) | 23.4 s (300 update), 첫 update 제외 23.0 s |
| rollout | 151.0 s | 7.0 s |
| actor step | 7.7 s (중앙값 6.3 s) | 8.7 s (첫 update 제외 8.4 s) |
| GSM8K 평가 | 2,567–2,611 s (step 100 이후; step 0·50 은 9,100 s 대) | 354–387 s (step 0 은 959 s, step 300 은 885 s) |
| CoVA 평가 | 1,348–1,405 s | 179–199 s |

- 전체 3 h 22 m = update 1 h 57 m + 평가 1 h 23 m + 모델 로딩 등 약 2 분.
- update 23 s 중 rollout 7 s 와 actor 8.4 s 를 뺀 약 7 s 가 어디서 쓰이는지는 아직 재지 않았다.
- step 300 의 GSM8K 평가가 다른 step 의 두 배 넘게 걸린 이유는 확인하지 않았다.
- actor step 이 r08 보다 느린 것은 `train_rows_per_step` 8 → 4 (메모리 때문) 와 jax 0.10.2 → 0.11.2 가 같이 바뀌어 원인을 나눠 보지 않았다.

## r08 과 다른 점

학습 하이퍼파라미터는 그대로다. 달라진 것은:

- rollout 엔진 `vanilla` → `vanilla_v2` (rollout mesh dp=1, tp=4, HBM 0.8), `rollout_micro_batch_size` 8
- `train_rows_per_step` 8 → 4 (8 행은 OOM). 학습 step 하나에 넣는 completion 행 수만 줄이고 gradient 누적을 16 → 32 로 늘려, optimizer update 하나는 그대로 128 completion 에 대한 것이다.
- venv `venv312-v2` (Python 3.12, tunix main `b73daf8`, jax 0.11.2). r08 은 `venv311` (jax 0.10.2).
- 금지 토큰 마스크를 sampler 교체가 아니라 logits 에 직접 적용, 종료 토큰 `<|im_end|>` 는 rollout 출력에서 떼어낸다.

## 쓰지 말아야 할 run

`r09-gsm8k-textonly-g16-v2` (끝에 `b` 없는 것) 는 종료 토큰이 붙은 채 채점되던 첫 시도다 (step 0 GSM8K greedy 0.508). 바로 중단했고 W&B 에 run 이 남아 있다. 비교에 쓰면 안 된다.

## 인스턴스 재생성 후 다시 돌리려면

부트 디스크는 인스턴스와 함께 사라진다. 작업 디스크 (`tar-work`, `/mnt/work`) 의 venv·코드·체크포인트는 남지만 `venv312-v2` 는 부트 디스크의 python3.12 에 의존한다.

```bash
sudo apt-get install -y python3.12 python3.12-venv python3.12-dev g++   # scripts/sgl/setup.sh, setup_v2.sh 참고
cd /mnt/work/tar-rlvr
VENV=/mnt/work/venv312-v2 WANDB_TAGS=r09,vanilla_v2 bash scripts/run_queue.sh configs/tpu_v6e_7b_r09_gsm8k_v2.yaml:<run 이름>
```

테스트·벤치마크 로그는 `/mnt/work/sgl-setup/` 에 있다.
