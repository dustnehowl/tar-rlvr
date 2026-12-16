# 읽기 SFT 설계: assistant 턴의 그림을 읽고 이어 쓰게 하기 (2026-12-16)

상태: **첫 실행 완료.** 이 문서는 설계만 적는다. 결과는 [읽기 SFT 결과](sft_read_results.md) 에 있다.

## 요약

- **문제**: base Tar-7B 는 자기 턴 (assistant) 에 있는 그림 뒤에 글을 쓰지 않고, 쓰게 해도 그림 내용을 거의 반영하지 못한다 ([그림 읽기 probe](tar_image_reading_probe.md)).
- **하려는 것**: 짧은 LoRA SFT 로 "자기 턴의 그림을 읽고 이어 쓰기" 만 가르친다.
- **하지 않는 것**: "언제 그릴지" 와 "무엇을 그릴지" 는 가르치지 않는다. 이것이 RL 에서 스스로 나오는지가 연구 질문이기 때문이다.
- **방법**: 일반 사진 질의응답 데이터에서 정답 그림 토큰을 assistant 턴에 넣어 주고, **그림이 끝난 뒤의 글에만 loss** 를 건다.
- **확인**: SFT 전후로 같은 probe 를 돌려 (1) assistant 턴 읽기가 생겼는지, (2) user 턴 읽기가 유지되는지, (3) 그리는 성향이 변했는지를 본다.

![SFT 학습 샘플과 loss 를 거는 위치](sft_read/sample_format.svg)

## 왜 이렇게 하는가

연구 질문은 "모델이 그림이 필요할 때 스스로 그리는가" 다. 여기에 걸림돌이 둘 있다.

| 걸림돌 | 근거 (probe) | 이 SFT 로 다루는가 |
|---|---|---|
| 그림 뒤에 글을 안 쓴다 | assistant 턴 조건 400 개 중 338 개가 빈 출력 | 다룬다 |
| 자기 턴의 그림을 못 읽는다 | 후보 확률 채점으로도 0.13–0.63 (user 턴은 0.48–1.00) | 다룬다 |
| 필요할 때 그림을 그리지 않는다 | (이번 probe 에서 재지 않음) | **다루지 않는다. RL 에서 볼 것** |

파이프라인이 모델의 그림을 user 턴으로 옮겨 다시 넣어 주는 우회는 쓰지 않기로 했다. 모델 출력을 입력 형태로 바꿔 끼워 맞추는 것이고, 한 턴 안에서 그리고 읽는 자연스러운 형태가 아니기 때문이다.

SFT 를 쓰면 "SFT 가 그리는 행동을 넣은 것 아니냐" 는 반론이 생긴다. 그래서 개입을 세 가지로 좁혔다.

1. **loss 는 `<im_end>` 뒤에만.** `<im_start>`, `<S0|S2>`, 그림 토큰에는 loss 가 없다. 그릴지 말지와 그림 내용은 직접 학습되지 않는다.
2. **데이터는 수학·추론과 무관하다.** 일반 사진에 대한 짧은 질의응답이다. "그림을 풀이에 쓰는 법" 은 들어 있지 않다.
3. **그리는 성향을 SFT 전후로 잰다.** loss 를 막아도 LoRA 가 간접적으로 바꿀 수 있으므로, 변했는지를 직접 확인한다.

## 데이터

| 항목 | 값 |
|---|---|
| 출처 | Hugging Face `merve/vqav2-small`, 파일 `data/validation-00000-of-00007.parquet` 하나 (3,063 행) |
| 내용 | 사진 + 질문 + 짧은 답 (`multiple_choice_answer`, 평균 1.1 단어) |
| 순서 | `random.Random(0)` 으로 섞음 |
| yes/no 줄이기 | 원본은 yes/no 가 1,188 행 (39 %). 섞은 순서대로 보면서 yes/no 가 지금까지 고른 것의 20 % 를 넘으면 건너뜀 |
| 남은 것 | 2,344 행 (yes/no 469) |
| 나누기 | 앞 200 행 = 평가용 (held-out), 나머지 2,144 행 = 학습용 |
| 그림 전처리 | RGB 변환 → 384×384 로 bicubic 리사이즈 (가로세로 비율 무시) → `to_tensor` |
| 토큰화 | TA-Tok (`csuhan/TA-Tok` 의 `ta_tok.pth`), `encode(x, pool_scale=k)["bottleneck_rep"]`. S0 (729 토큰) 와 S2 (81 토큰) 둘 다 저장 |

학습용 답의 분포 (많은 순): `no` 218, `yes` 211, `1` 81, `2` 76, `white` 54, `0` 43, `3` 33, `blue` 31.

**주의할 점**

- probe 그림 (합성 도형 200 장) 은 학습에 넣지 않았다. 하지만 VQA 에는 "몇 개인가", "무슨 색인가" 질문이 많아서 **과제 종류는 probe 의 원 개수·색과 겹친다.** 그림 종류 (사진 vs 합성 도형) 만 다르다.
- VQAv2 는 한 사진에 질문이 여러 개다. 평가용 200 행과 학습용이 **같은 사진을 공유할 수 있다** (확인하지 않음). 그래서 held-out VQA 수치는 참고용이고, 판정은 probe 로 한다.

## 학습 샘플 형식

토크나이저의 chat template 으로 만든다 (`add_generation_prompt=True`).

```
system:    You are a helpful assistant.
user:      {질문}\nAnswer the question using a single word or phrase.
assistant: <im_start><S{k}>{그림 토큰 <I…>}<im_end>\n{답}<|im_end|>
```

- `k` 는 샘플마다 0 또는 2 를 반반 확률로 고른다 (`random.Random(1)`).
- loss 가 걸리는 토큰: `<im_end>` 바로 뒤의 `\n`, 답, 턴 종료 토큰 `<|im_end|>`. 나머지는 label −100.
- `<im_end>` (Tar 의 그림 닫기 토큰) 와 `<|im_end|>` (Qwen 의 턴 종료 토큰) 는 서로 다른 토큰이다.
- 그림 뒤 구분자는 줄바꿈 하나로 정했다. 임의의 선택이다.

## 학습 설정

| 항목 | 값 |
|---|---|
| 모델 | `csuhan/Tar-7B-v0.1`, `Qwen2ForCausalLM`, bfloat16. 원래 가중치는 고정 |
| LoRA | rank 32, alpha 64, dropout 0 (`peft` 0.21.0) |
| LoRA 를 붙이는 곳 | 모든 층의 `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`. 임베딩과 출력층은 학습하지 않음 |
| optimizer | AdamW, lr 1e-4, weight decay 0 |
| lr 스케줄 | 처음 20 step 선형 warmup, 이후 고정 |
| 배치 | 4 건 × gradient accumulation 2 = step 당 8 건 |
| step | 250 (총 2,000 건, 학습용 2,144 건의 1 epoch 미만) |
| gradient clipping | norm 1.0 |
| 패딩 | 학습은 오른쪽, 평가 (생성) 는 왼쪽 |
| 시드 | 데이터 섞기 0, 샘플 순서·크기 선택 1. torch 시드는 고정하지 않음 |
| 하드웨어 | RTX PRO 6000 Blackwell 1 장 (연구실 서버) |

rank 와 alpha 는 RL 파이프라인의 LoRA (r32, α64) 와 같게 했다. 나머지 (lr, step 수, 붙이는 곳) 는 "빨리 가부를 본다" 는 목적으로 임의로 고른 값이고 튜닝하지 않았다.
RL 파이프라인의 LoRA 가 어느 층에 붙는지와 같은지는 확인하지 않았다.

## 평가: SFT 전후로 같은 코드

LoRA 를 붙이기 전 (base) 에 한 번, 학습 뒤에 한 번 돌린다. 전부 greedy 이고 금지 토큰은 없다.

### 1. probe 200 장 (판정용)

[probe 리포트](tar_image_reading_probe.md) 의 그림·질문·채점 규칙을 그대로 쓴다. 최대 32 토큰.

| 조건 | 프롬프트 | 보려는 것 |
|---|---|---|
| `asst_free_S0`, `asst_free_S2` | user: 질문 / assistant 턴을 `<im_start><Sk>…<im_end>` 로 시작시키고 **그 뒤는 비워 둠** | **핵심.** 그림 뒤에 스스로 답을 쓰는가 |
| `asst_bridge_S0`, `asst_bridge_S2` | 위 + `\nLooking at the image, the answer is` | probe 리포트의 조건 C 와 같은 것. 비교용 |
| `user_bare_S0`, `user_bare_S2` | user: 그림 토큰 + `\n` + 질문 | user 턴 읽기가 망가지지 않았는가 |
| `no_image` | user: 질문 | 찍기 기준선 |

정답률과 함께 출력 종류 (빈 출력 / 그림 토큰 / 글) 의 개수를 센다.
probe 질문에는 학습 때 붙인 `Answer the question using a single word or phrase.` 가 없다. 학습과 다른 문장에서도 되는지를 같이 보게 된다.

### 2. held-out VQA 200 건 (참고용)

질문 뒤에 학습 때와 같은 문장을 붙인다. 최대 16 토큰. 소문자화, 문장부호·관사 제거 후 정답과 완전히 같으면 정답.

조건: `no_image`, `user_bare_S2`, `user_bare_S0`, `asst_free_S2`, `asst_free_S0`.

### 3. 그리는 성향 (대조용)

GSM8K test 앞 100 문제를 지시문 없이 그대로 묻는다 (system 턴만 있음).

| 측정 | 뜻 |
|---|---|
| 첫 토큰의 P(`<im_start>`) 평균 | 답을 그림으로 시작하려는 정도 |
| greedy 48 토큰 안에 `<im_start>` 가 나온 비율 | 실제로 그리기 시작한 비율 |

48 토큰은 짧아서 풀이 중간에 그리는 경우는 못 잡는다. 변화가 있는지만 보는 거친 지표다.

## 판정 기준

실험 전에 정해 둔 것이다. 수치 기준은 대략 잡은 값이다.

| 질문 | 통과로 볼 기준 |
|---|---|
| assistant 턴 읽기가 생겼는가 | `asst_free` 의 도형·큰 글자·색 정답률이 user 턴 수준 (0.8 이상) 에 가깝고, 빈 출력이 거의 없다 |
| user 턴 읽기가 유지되는가 | `user_bare` 정답률이 base 대비 0.1 넘게 떨어지지 않는다 |
| 그리는 성향을 건드리지 않았는가 | GSM8K 두 지표가 base 와 비슷하다 |

셋 다 통과하면 "읽기 형식만 여는 SFT" 가 가능하다고 본다. 첫째만 통과하고 셋째가 크게 변하면, RL 결과를 해석할 때 SFT 의 영향을 따로 떼어 내야 한다.

## 이 설계로 알 수 없는 것

- **모델이 직접 그린 그림을 읽는가.** 학습과 평가 모두 정답 그림을 넣어 준다. 모델이 그린 그림은 품질이 다를 수 있다.
- **긴 풀이 안에서 그림을 쓰는가.** 학습 데이터의 답은 한두 단어다. 그림 뒤에 긴 추론을 이어 가는 것은 가르치지 않는다. 오히려 답이 짧아지는 쪽으로 말투가 바뀔 수 있다 (GSM8K 출력 예시로 확인할 것).
- **작은 글자.** S2 (81 토큰) 에는 작은 라벨이 남지 않는다. SFT 와 무관한 한계다.
- **RL 파이프라인과의 호환.** 이 SFT 는 PyTorch + peft 로 한다. TPU/JAX 파이프라인 (qwix LoRA) 에 이 어댑터를 올리는 방법은 아직 정하지 않았다.
- 실행 1 회, 시드 고정 불완전, 하이퍼파라미터 미튜닝.

## 통과하면 이어서 볼 것

- loss 를 막지 않은 대조군 (그림 토큰에도 loss): 그리는 성향이 얼마나 달라지는지.
- S0 만 / S2 만 학습.
- 학습량 (step 수) 에 따른 변화.
- 모델이 직접 그린 그림으로 같은 probe.

## 재현

```bash
cd scripts/probe_read
python run_torch.py --out out --n 40          # probe 그림과 토큰 (out/probes.jsonl) 이 없으면 먼저
mkdir -p sft/data
python -c "from huggingface_hub import hf_hub_download as d; d('merve/vqav2-small','data/validation-00000-of-00007.parquet',repo_type='dataset',local_dir='sft/data')"
CUDA_VISIBLE_DEVICES=0 python sft_read.py --out sft --mem-frac 0.95
```

| 파일 | 내용 |
|---|---|
| `scripts/probe_read/sft_read.py` | 토큰화, base 평가, LoRA SFT, SFT 후 평가를 한 번에 |
| `scripts/probe_read/make_sft_figure.py` | 이 문서의 그림 |

출력: `sft/run.log`, `sft/summary_{base,sft}.json`, `sft/records_{base,sft}.jsonl` (모델 출력 원문), `sft/adapter/` (LoRA 가중치).
