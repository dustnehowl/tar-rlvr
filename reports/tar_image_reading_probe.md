# Tar-7B 는 주어진 그림을 읽는가: 넣는 위치별 확인 (2026-12-16)

학습 없이 base Tar-7B 에 "답이 그림에만 있는" 단순한 그림을 주고, 그림을 프롬프트의 어디에 넣느냐만 바꿔 정답률을 쟀다.

## 결론

- **user 턴에 넣은 그림은 읽는다.** Tar 공식 이해 형식 (729 토큰) 에서 도형·큰 글자 1.00, 색 0.95, 원 개수 0.80.
- **assistant 턴에 넣은 그림 뒤에는 글을 쓰지 않는다.** 400 개 중 338 개가 빈 출력, 39 개는 그림 토큰을 계속 냈다. 정답률은 0 이다.
- **assistant 턴에서 글을 쓰도록 강제해도 잘 못 읽는다.** 정답률 0.00–0.55 이고, 예측이 몇 개 답에 몰린다.
- **작은 라벨은 81 토큰 (S2) 에 남지 않는다.** 꼭짓점 글자 3 개는 729 토큰에서만 읽혔다 (0.63–0.68). 81 토큰에서는 전부 0.
- 2026-11-26 의 "정답 그림을 넣어 줘도 내용을 쓰지 못한다" 는 그림을 assistant 턴에 넣고 잰 결과다. 이번 결과에 따르면 그것은 읽기 능력이 없어서가 아니라 **넣은 위치** 때문일 수 있다. 단, 그때의 그림 (CoVA 수학 도해) 으로 user 턴에서 다시 재지는 않았다.

![그림 넣는 방식별 정답률](probe_read/accuracy_heatmap.svg)

## 왜 했나

Tar 공식 코드에서 이미지 이해와 이미지 생성은 그림을 넣는 형식이 다르다.

| | 이해 (`i2t_inference.py`) | 생성 (`t2i_inference.py`) |
|---|---|---|
| 그림 위치 | user 턴 | assistant 턴 |
| 앞뒤 토큰 | 없음. `<I…>` 토큰만 나열 | `<im_start><S0\|S1\|S2>` … `<im_end>` |
| 토큰 수 | 729 (기본 `pool_scale=1`) | S0 729 / S1 169 / S2 81 |

Tar 학습 코드 (`llava/data/dataset.py`) 의 주석도 `<im_start>`/`<im_end>` 는 "image generation" 일 때만 붙인다고 적는다.
우리가 보려는 것은 모델이 **추론 중에 스스로 그린 그림을 이어서 읽는 것**인데, 그 그림은 assistant 턴에 생성 형식으로 놓인다.
이 형식에서도 읽는지를 먼저 확인해야 했다.

## 설정

### 모델과 환경

| 항목 | 값 |
|---|---|
| 모델 | `csuhan/Tar-7B-v0.1` (HF snapshot `d7bb5097`), LoRA 없음, 학습 없음 |
| 로드 | `transformers.Qwen2ForCausalLM.from_pretrained(..., torch_dtype=bfloat16)`. vision tower 가중치는 쓰지 않는다 (공식 `i2t_inference.py` 와 같은 방식) |
| 그림 토크나이저 | `csuhan/TA-Tok` 의 `ta_tok.pth` (snapshot `9a538b78`), `TextAlignedTokenizer.from_checkpoint(load_teacher=False, input_type="indices")` |
| Tar 코드 | `csuhan/Tar` 커밋 `b77eea6` |
| 라이브러리 | Python 3.12.13, torch 2.7.1+cu128, transformers 4.51.3, torchvision 0.22.1, Pillow 12.3.0 |
| 하드웨어 | NVIDIA RTX PRO 6000 Blackwell 1 장, 최대 GPU 메모리 17.5 GiB |

TPU/JAX 학습 파이프라인이 아니라 PyTorch 로 돌렸다. Tar 공식 추론 코드와 같은 경로다.

### 그림

384×384 흰 배경에 PIL 로 그린다 (`scripts/probe_read/prep.py`, 난수 시드 0). 종류마다 40 장, 총 200 장. 답은 그림에만 있고 질문 글에는 없다.

| 종류 | 그림 | 질문 (그대로) | 답 후보 |
|---|---|---|---|
| `count` 원 개수 | 반지름 32 px 검은 원 1–6 개, 겹치지 않게 무작위 배치 | `How many black circles are in the image? Answer with a single number.` | 1–6 |
| `color` 사각형 색 | 한 변 120–200 px 사각형 하나 | `What colour is the square? Answer with one word: red, blue, green, yellow, purple, orange.` | 6 색 |
| `shape` 도형 종류 | 검은 도형 하나 (반지름 90–120 px) | `What shape is shown? Answer with one word: circle, square, triangle, star.` | 4 종 |
| `letter` 큰 글자 | 240 px 대문자 하나 | `Which capital letter is shown in the image? Answer with the letter only.` | A–H |
| `labels` 작은 라벨 | 선으로 그린 삼각형, 꼭짓점마다 30 px 대문자 | `A triangle is drawn with a letter at each vertex. Which three letters label the vertices? Answer with the three letters.` | 17 글자 중 3 개 |

| count (답 4) | color (답 green) | shape (답 triangle) | letter (답 B) | labels (답 D, E, G) |
|---|---|---|---|---|
| <img src="probe_read/examples/count_000.png" width="140"> | <img src="probe_read/examples/color_000.png" width="140"> | <img src="probe_read/examples/shape_000.png" width="140"> | <img src="probe_read/examples/letter_000.png" width="140"> | <img src="probe_read/examples/labels_000.png" width="140"> |

- 글꼴은 Pillow 내장 기본 글꼴 (Aileron Regular) 이다. 컨테이너에 시스템 글꼴이 없었다.
- 답은 무작위로 뽑아서 종류 안에서 고르지 않다. 가장 많은 답의 비율: count 9/40, color 12/40, shape 14/40, letter 8/40. 한 답만 찍어도 이만큼은 맞는다.
- `letter` 에서 C 는 한 번도 뽑히지 않았다 (7 종).

### 그림을 토큰으로

`to_tensor(image)` (0–1 범위, 리사이즈·정규화는 TA-Tok 안에서) → `encode(x, pool_scale=k)["bottleneck_rep"]`.

| 이름 | `pool_scale` | 토큰 수 |
|---|---|---|
| S0 | 1 | 729 (27×27) |
| S2 | 3 | 81 (9×9) |

공식 호출 `visual_tokenizer(image)["encoded"]` 의 길이가 729 임을 확인했다. 토큰을 다시 그림으로 되돌려 보는 확인 (round-trip) 은 하지 않았다.

### 그림을 넣는 방식

![그림을 넣는 네 가지 방식](probe_read/prompt_layouts.svg)

프롬프트는 전부 토크나이저의 `apply_chat_template(..., add_generation_prompt=True)` 로 만든다. system 턴은 공식 코드와 같은 `You are a helpful assistant.` 이다.
아래에서 `IMG` 는 `<I123><I45>…` 형태의 그림 토큰 문자열, `Sx` 는 S0 또는 S2, `Q` 는 질문이다.

| 이름 (기록의 `cond`) | user 턴 내용 | assistant 턴 앞부분 |
|---|---|---|
| `no_image` | `Q` | (없음) |
| A. `user_bare_Sx` | `IMG` + `"\n"` + `Q` | (없음) |
| B. `user_wrapped_Sx` | `<im_start><Sx>` + `IMG` + `<im_end>` + `"\n"` + `Q` | (없음) |
| C. `asst_wrapped_Sx` | `Q` | `<im_start><Sx>` + `IMG` + `<im_end>` + `"\nLooking at the image, the answer is"` |
| C′. `asst_forced_Sx` | C 와 같음 | C 와 같음 (생성 설정만 다름, 아래) |
| D. `reuser_bare_Sx` | 1 번째 user: `Q` → assistant: `<im_start><Sx>` + `IMG` + `<im_end>` → 2 번째 user: `IMG` + `"\nThis is the image. Now answer the question."` | (없음) |

- A 의 S0 가 Tar 공식 이해 형식 그대로다.
- C 는 2026-11-26 실험이 정답 그림을 넣은 위치다. 이어쓰기 문장은 이번에 새로 정한 것이고 그때의 문장과 다르다.
- D 는 "모델이 그린 그림을 파이프라인이 user 턴에 다시 넣어 주면 읽는가" 를 보려는 것이다. 여기서는 모델이 그린 그림이 아니라 같은 정답 그림을 두 번 넣었다.

### 생성

| 항목 | A, B, C, `no_image` (1 차 실행) | C′, D (2 차 실행) |
|---|---|---|
| 방식 | greedy (`do_sample=False`) | 같음 |
| 최대 새 토큰 | 32 | 32 |
| 최소 새 토큰 | 없음 | 2 (처음 두 토큰에서 EOS 금지) |
| 금지 토큰 | `<im_start>`, `<S0>`, `<S1>`, `<S2>` | 왼쪽 4 개 + `<im_end>` + 그림 토큰 `<I0>`–`<I65535>` 전부 |
| 배치 | 16, 왼쪽 패딩, 길이순 정렬 | 같음 |

- 1 차 실행은 그림 토큰 자체는 막지 않았다. 그래서 C 에서 모델이 그림 토큰을 계속 내는 것이 보인다.
- C′ 는 "글을 안 쓰는 것" 과 "읽지 못하는 것" 을 가르려고 그림 토큰과 초반 EOS 를 막은 것이다.
- 가장 긴 프롬프트: 1 차 784 토큰, 2 차 (D 의 S0) 1,525 토큰. Tar 토크나이저 설정의 `model_max_length` 는 1,280 이다. **D 의 S0 는 이 값을 넘는다.**

### 채점

출력 글에서 답을 뽑아 정답과 비교한다 (`run_torch2.py` 의 `predict`).

| 종류 | 규칙 |
|---|---|
| count | 처음 나오는 숫자 (또는 one–six) 가 정답과 같으면 정답 |
| color, shape | 답 후보 단어 중 글에서 가장 먼저 나오는 것이 정답과 같으면 정답 |
| letter | 앞뒤가 글자가 아닌 첫 대문자 한 글자가 정답과 같으면 정답 |
| labels | 대소문자 무시. `and`, `the`, `answer` 같은 단어를 뺀 뒤 1–3 글자 묶음을 모아, 그 글자 집합이 정답 3 글자와 정확히 같으면 정답 |

- labels 는 1 차 실행 때 대문자만 인정해 `Bef` 같은 답을 놓쳤다. 위 규칙으로 전 조건을 다시 채점했고, 아래 수치는 다시 채점한 값이다.
- 칸마다 40 장이라 표준오차가 최대 약 0.08 이다. 0.1 이내의 차이는 구분되지 않는다.

## 결과

| 방식 | 원 개수 | 색 | 도형 | 큰 글자 | 작은 라벨 |
|---|---|---|---|---|---|
| 찍기 확률 | 0.167 | 0.167 | 0.250 | 0.125 | ≈ 0 |
| 가장 많은 답만 찍을 때 | 0.225 | 0.300 | 0.350 | 0.200 | 0.050 |
| `no_image` | 0.150 | 0.100 | 0.200 | 0.000 | 0.000 |
| **A. user, 감싸지 않음, S0** | 0.800 | 0.950 | 1.000 | 1.000 | 0.625 |
| B. user, 감쌈, S0 | 0.650 | 0.950 | 1.000 | 1.000 | 0.675 |
| A. user, 감싸지 않음, S2 | 0.675 | 0.825 | 1.000 | 0.925 | 0.000 |
| B. user, 감쌈, S2 | 0.475 | 0.700 | 1.000 | 0.875 | 0.000 |
| C. assistant, S0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C. assistant, S2 | 0.000 | 0.000 | 0.000 | 0.050 | 0.000 |
| C′. assistant + 강제, S0 | 0.000 | 0.450 | 0.550 | 0.325 | 0.000 |
| C′. assistant + 강제, S2 | 0.100 | 0.375 | 0.500 | 0.450 | 0.000 |
| D. 다시 넣기, S0 | 0.350 | 0.575 | 0.525 | 0.550 | 0.000 |
| D. 다시 넣기, S2 | 0.225 | 0.500 | 0.350 | 0.600 | 0.000 |

### 그림이 없을 때

모델은 항상 같은 답을 낸다: `3`, `orange`, `circle`, `I`, `A, B, and C`. 그림이 있는 조건의 정답률은 이 찍기와 구분된다.

### user 턴 (A, B)

- 도형과 큰 글자는 S0·S2 모두 거의 다 맞힌다.
- 원 개수는 5–6 개에서 틀린다. A·S0 기준 1–3 개는 18/18, 4 개 6/7, 5 개 2/6, 6 개 6/9.
- 감싸는 토큰의 영향은 S0 에서는 작고 (count 만 0.80 → 0.65), S2 에서는 count·color 가 0.13–0.20 내려간다.
- 작은 라벨은 S0 에서 글자 단위로는 86 % 를 맞힌다 (세 글자를 다 맞힌 비율이 0.63–0.68). S2 에서는 `ABC`, `TUV` 같은 무관한 답을 낸다.

### assistant 턴 (C)

출력 400 개 (S0 200 + S2 200) 의 내용:

| | 빈 출력 (바로 EOS) | 그림 토큰을 계속 냄 | 글 |
|---|---|---|---|
| C, S0 | 152 | 37 | 11 (`:` 등) |
| C, S2 | 186 | 2 | 12 |

이어쓰기 문장 `Looking at the image, the answer is` 를 붙여 줬는데도 답을 쓰지 않는다.
2026-11-26 probe 의 "그림을 닫은 뒤 바로 EOS 381/381" 과 같은 현상이다.

### assistant 턴 + 글 강제 (C′)

그림 토큰과 초반 EOS 를 막으면 글은 쓴다. 하지만 예측이 몇 개 답에 몰린다.

| 종류 | S0 에서 가장 많이 나온 출력 (40 개 중) |
|---|---|
| count | `: How many black circles are there? Coun…` 20 개 (질문을 되풀이) |
| color | `: blue` 23 개 (정답이 blue 인 그림은 11 장) |
| shape | `: triangle` 21 개 (정답이 triangle 인 그림은 14 장) |
| letter | `: A` 26 개 (정답이 A 인 그림은 5 장) |
| labels | `: ABC` 21 개, `: A` 16 개 |

정답률 (0.33–0.55) 은 "가장 많은 답만 찍을 때" (0.20–0.35) 보다 조금 높다. 그림 정보가 일부는 쓰이지만 user 턴 (0.93–1.00) 과는 차이가 크다.

### 다시 넣기 (D)

A 보다 낮다 (S2 기준 큰 글자 0.925 → 0.600, 원 개수 0.675 → 0.225). 다만 **이 행은 그대로 믿기 어렵다.**

- 지시 문장을 한 가지만 써 봤다.
- labels 의 0.000 은 채점 결과가 아니라 **잘림**이다. 출력이 `The three letters that label the vertices of the triangle ar…` 에서 32 토큰 한도에 걸려 답이 나오기 전에 끝났다.
- count 에서 13 개 (S0) 는 `Answer:` 만 내고 끝났다.
- S0 는 프롬프트가 1,525 토큰으로 `model_max_length` 1,280 을 넘는다.

## 해석

1. Tar-7B 의 이미지 이해 능력은 이런 단순한 그림에서는 충분하다. 2026-11-26 의 "기본 Tar-7B 는 그림 내용을 쓰지 못한다" 는 assistant 턴에 한정해서 읽어야 한다.
2. Tar 가 하는 "모달리티 전환" 은 두 방향이 대칭이 아니다. user 가 준 그림을 읽는 것과 그림을 그리는 것은 되지만, **자기 턴에서 그림 뒤에 글을 이어 쓰는 것**은 안 된다. 이것이 추론 중 그림 사용의 직접적인 걸림돌이다.
3. 글을 강제로 쓰게 해도 (C′) 읽기가 약하다. 그림 뒤 EOS 를 막는 규칙만으로는 그림 내용이 답에 반영되기 어렵다는 뜻이다.
4. 기하 문제처럼 작은 글자가 중요한 그림은 S2 로는 정보가 남지 않는다. S0 (729 토큰) 가 필요하고, 그러면 답 토큰 예산과 프롬프트 길이를 다시 잡아야 한다.

남는 선택지는 둘이다.

- 파이프라인이 턴을 바꿔 그림을 user 턴에 다시 넣는다 (SFT 없음). D 의 수치를 올릴 수 있는지 먼저 봐야 한다.
- assistant 턴의 그림을 읽고 이어 쓰도록 짧게 SFT 한다.

## 한계

- 그림은 합성한 단순 도형이다. CoVA·GeoSym 같은 실제 도해로는 재지 않았다.
- 정답 그림을 **넣어 준** 경우만 쟀다. 모델이 스스로 그린 그림은 쓰지 않았다.
- 칸마다 40 장, 실행 1 회, greedy 만. 샘플링 (온도 0.8) 에서는 재지 않았다.
- C 와 C′·D 는 생성 설정이 다르다 (위 "생성" 표). C′ 와 A 를 비교할 때 A 에는 최소 토큰·그림 토큰 금지가 없다. A 는 그것 없이도 글을 쓰므로 결론에는 영향이 없다고 보지만, 같은 설정으로 다시 재지는 않았다.
- D 는 프롬프트 문장·길이·출력 한도 문제가 섞여 있다 (위 "다시 넣기").
- 토큰 round-trip (토큰 → 그림) 으로 S2 에 라벨이 안 남는 것을 눈으로 확인하지는 않았다. "S2 에서 라벨을 못 읽는다" 는 모델 출력으로만 본 것이다.
- TPU 학습 파이프라인 (JAX) 의 모델이 아니라 PyTorch 로 로드한 같은 가중치다. 두 경로의 출력이 같은지는 비교하지 않았다.

## 재현

GPU 1 장, Tar 코드와 위 라이브러리가 있는 환경에서:

```bash
git clone https://github.com/csuhan/Tar ~/Tar
cd scripts/probe_read
CUDA_VISIBLE_DEVICES=0 python run_torch.py  --out out --n 40   # 그림 생성·토큰화 + no_image, A, B, C  (약 2 분)
CUDA_VISIBLE_DEVICES=0 python run_torch2.py out                # C′, D + labels 재채점           (약 2 분)
cd ../.. && python scripts/probe_read/make_figures.py          # reports/probe_read/*.svg
```

| 파일 | 내용 |
|---|---|
| `scripts/probe_read/prep.py` | 그림 그리기 (`make`) |
| `scripts/probe_read/run_torch.py` | 토큰화, 조건 `no_image`·A·B·C 생성과 채점 |
| `scripts/probe_read/run_torch2.py` | 조건 C′·D, labels 재채점, 합친 기록 |
| `scripts/probe_read/make_figures.py` | 이 문서의 SVG 두 장 |
| `reports/probe_read/records_all.jsonl` | 2,200 줄. 줄마다 `id, family, cond, answer, pred, correct, text` (모델 출력 원문 300 자까지) |
| `reports/probe_read/examples/` | 예시 그림 5 장 |
