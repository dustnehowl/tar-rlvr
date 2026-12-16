"""Figure for reports/sft_read_design.md: one training sample and where the loss is applied.
  python scripts/probe_read/make_sft_figure.py
"""
from xml.sax.saxutils import escape as E
INK, INK2, GRID, SURF, BOX = "#191919", "#666666", "#e6e6e6", "#ffffff", "#f3f3f3"
IMG, LOSS = "#257de0", "#f47230"
FONT = "font-family=\"-apple-system,'Segoe UI','Noto Sans KR','Malgun Gothic',sans-serif\""
tw = lambda t: sum(12.5 if ord(c) > 0x2E80 else 7.2 for c in t)
W, H = 760, 398
o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" {FONT} role="img" aria-label="SFT 학습 샘플과 loss 를 거는 위치">',
     f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
     f'<text x="16" y="28" font-size="17" font-weight="600" fill="{INK}">SFT 학습 샘플 하나와 loss 를 거는 위치</text>',
     f'<text x="16" y="48" font-size="12.5" fill="{INK2}">주황 테두리 = loss 가 걸리는 토큰. 나머지는 입력으로만 들어간다 (label = -100).</text>']
turns = [("system", [("txt", "You are a helpful assistant.")]),
         ("user", [("txt", "What sport are the girls playing?"), ("txt", "↵ Answer the question using a single word or phrase.")]),
         ("assistant", [("tok", "<im_start>"), ("tok", "<S0> 또는 <S2>"), ("img", "<I…> × 729 또는 81"), ("tok", "<im_end>"), ("loss", "↵"), ("loss", "soccer"), ("loss", "<|im_end|>")])]
y = 70
for role, parts in turns:
    ws = [max(40, tw(t) + 24) for _, t in parts]
    o.append(f'<rect x="16" y="{y}" width="{sum(ws) + 6 * (len(parts) - 1) + 20}" height="56" rx="8" fill="{BOX}" stroke="{GRID}"/>')
    o.append(f'<text x="26" y="{y + 15}" font-size="11" font-weight="600" fill="{INK2}">{role}</text>')
    x = 26
    for (k, t), w in zip(parts, ws):
        fill = IMG if k == "img" else SURF
        stroke = {"img": IMG, "tok": IMG, "txt": "#bdbdbd", "loss": LOSS}[k]
        o.append(f'<rect x="{x}" y="{y + 22}" width="{w}" height="26" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="{2.5 if k == "loss" else 1.5}"/>')
        o.append(f'<text x="{x + w / 2}" y="{y + 39.5}" font-size="12" text-anchor="middle" fill="{"#ffffff" if k == "img" else INK}">{E(t)}</text>')
        if role == "assistant":
            parts_x = locals().setdefault("px", {}); parts_x[t] = (x, w)
        x += w + 6
    y += 68
x0 = px["<im_start>"][0]; x1 = px["<im_end>"][0] + px["<im_end>"][1]; x2 = px["↵"][0]; x3 = px["<|im_end|>"][0] + px["<|im_end|>"][1]
by = y - 4
for (a, b, col, title, sub) in ((x0, x1, INK2, "loss 없음", "그릴지 말지 · 어떤 크기로 · 무엇을 그릴지는 학습하지 않는다"),
                                (x2, x3, LOSS, "loss 있음", "그림 뒤에 글을 이어 쓰고, 그림 내용으로 답하는 것만 학습한다")):
    o.append(f'<path d="M{a} {by} v8 H{b} v-8" fill="none" stroke="{col}" stroke-width="1.5"/>')
o.append(f'<text x="{x0}" y="{by + 28}" font-size="13" font-weight="600" fill="{INK}">loss 없음</text>')
o.append(f'<text x="{x0}" y="{by + 46}" font-size="12" fill="{INK2}">그릴지 말지, 어떤 크기로, 무엇을 그릴지는</text>')
o.append(f'<text x="{x0}" y="{by + 62}" font-size="12" fill="{INK2}">학습하지 않는다. 정답 그림을 넣어 준다.</text>')
o.append(f'<text x="{x2}" y="{by + 28}" font-size="13" font-weight="600" fill="{INK}">loss 있음</text>')
o.append(f'<text x="{x2}" y="{by + 46}" font-size="12" fill="{INK2}">그림 뒤에 글을 이어 쓰고,</text>')
o.append(f'<text x="{x2}" y="{by + 62}" font-size="12" fill="{INK2}">그림 내용으로 답하는 것만 학습한다.</text>')
ly = H - 20
for lx, (fill, stroke, sw, t) in zip((16, 200, 400, 560), [(IMG, IMG, 1.5, "그림 토큰 <I…>"), (SURF, IMG, 1.5, "그림 경계 토큰"), (SURF, "#bdbdbd", 1.5, "넣어 준 글"), (SURF, LOSS, 2.5, "loss 가 걸리는 토큰")]):
    o.append(f'<rect x="{lx}" y="{ly - 12}" width="22" height="14" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    o.append(f'<text x="{lx + 30}" y="{ly}" font-size="12" fill="{INK2}">{E(t)}</text>')
o.append("</svg>")
open("reports/sft_read/sample_format.svg", "w").write("\n".join(o))


def results():
    """Before/after heatmap from reports/sft_read/summary_{base,sft}.json (letter = case-insensitive, sft_rescore.py)."""
    import json, os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import make_figures as mf
    S = {t: json.load(open(f"reports/sft_read/summary_{t}.json")) for t in ("base", "sft")}
    rows, acc = [], {}
    for s, n in ((0, "729토큰"), (2, "81토큰")):
        for cond, cn in (("user_bare", "user 턴 (참고)"), ("asst_free", "assistant 턴, 뒤를 비워 둠")):
            for t, tn in (("base", "SFT 전"), ("sft", "SFT 후")):
                key = f"{t}:{cond}_S{s}"; rows.append((f"{cn} · {n}", key, tn))
                v = S[t][f"probe/{cond}_S{s}"]
                for f, _ in mf.FAMS:
                    acc[(key, f)] = v["letter_ci"] if f == "letter" else v[f]
    mf.D = "reports/sft_read"
    mf.heatmap(rows, mf.FAMS, acc, "읽기 SFT 전후 probe 정답률 (Tar-7B, greedy, 칸마다 40장)",
               "assistant 턴에 정답 그림만 두고 아무 제약 없이 생성. 큰 글자는 대소문자를 무시하고 채점.",
               "probe 그림은 학습에 쓰지 않았다. SFT: 일반 VQA 2,000건, LoRA r32, 250 step, loss 는 그림 뒤 글에만.", "before_after_heatmap.svg")


if __name__ == "__main__":
    results()
