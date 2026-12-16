"""Figures for reports/tar_image_reading_probe.md from reports/probe_read/records_all.jsonl (static SVG, light surface).
  python scripts/probe_read/make_figures.py
"""
import json, os
from xml.sax.saxutils import escape as E
D = "reports/probe_read"
R = [json.loads(l) for l in open(f"{D}/records_all.jsonl")]
FAMS = [("count", "원 개수"), ("color", "사각형 색"), ("shape", "도형 종류"), ("letter", "큰 글자"), ("labels", "작은 라벨 3개")]
ROWS = [  # (group, cond, label)
    ("그림 없음", "no_image", "질문만 (찍기 기준선)"),
    ("user 턴에 그림", "user_bare_S0", "A. 감싸지 않음 · 729토큰  ← Tar 원래 형식"),
    ("user 턴에 그림", "user_wrapped_S0", "B. <im_start>…<im_end> 로 감쌈 · 729토큰"),
    ("user 턴에 그림", "user_bare_S2", "A. 감싸지 않음 · 81토큰"),
    ("user 턴에 그림", "user_wrapped_S2", "B. 감쌈 · 81토큰"),
    ("assistant 턴에 그림", "asst_wrapped_S0", "C. 감쌈 + 이어쓰기 문장 · 729토큰"),
    ("assistant 턴에 그림", "asst_wrapped_S2", "C. 감쌈 + 이어쓰기 문장 · 81토큰"),
    ("assistant 턴에 그림", "asst_forced_S0", "C′. C + 글을 쓰도록 강제 · 729토큰"),
    ("assistant 턴에 그림", "asst_forced_S2", "C′. C + 글을 쓰도록 강제 · 81토큰"),
    ("그린 그림을 user 턴에 다시 넣기", "reuser_bare_S0", "D. 729토큰"),
    ("그린 그림을 user 턴에 다시 넣기", "reuser_bare_S2", "D. 81토큰"),
]
acc = {(c, f): sum(x["correct"] for x in R if x["cond"] == c and x["family"] == f) / 40 for _, c, _ in ROWS for f, _ in FAMS}
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
FONT = "font-family=\"-apple-system,'Segoe UI','Noto Sans KR','Malgun Gothic',sans-serif\""


def blue(v):  # sequential, one hue, light -> dark
    lo, hi = (243, 247, 253), (22, 82, 160)
    return "#%02x%02x%02x" % tuple(round(a + (b - a) * v) for a, b in zip(lo, hi))


def heatmap():
    LW, CW, CH, TOP, GAP = 390, 104, 34, 78, 14
    groups = list(dict.fromkeys(g for g, _, _ in ROWS))
    H = TOP + len(ROWS) * (CH + 2) + (len(groups) - 1) * GAP + len(groups) * 22 + 46
    W = LW + len(FAMS) * (CW + 2) + 24
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" {FONT} role="img" aria-label="그림 넣는 방식별 정답률">',
         f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
         f'<text x="16" y="28" font-size="17" font-weight="600" fill="{INK}">그림 넣는 방식별 정답률 (base Tar-7B, greedy, 칸마다 40장)</text>',
         f'<text x="16" y="48" font-size="12.5" fill="{INK2}">색이 진할수록 정답률이 높다. 답은 그림에만 있다.</text>']
    for j, (f, name) in enumerate(FAMS):
        x = LW + j * (CW + 2) + CW / 2
        o.append(f'<text x="{x}" y="{TOP - 8}" font-size="13" font-weight="600" text-anchor="middle" fill="{INK}">{E(name)}</text>')
    y = TOP; prev = None
    for g, c, label in ROWS:
        if g != prev:
            if prev is not None:
                y += GAP
            o.append(f'<text x="16" y="{y + 15}" font-size="12.5" font-weight="600" fill="{INK2}">{E(g)}</text>')
            o.append(f'<line x1="16" y1="{y + 20}" x2="{W - 16}" y2="{y + 20}" stroke="{GRID}"/>')
            y += 24; prev = g
        o.append(f'<text x="28" y="{y + CH / 2 + 4.5}" font-size="13" fill="{INK}">{E(label)}</text>')
        for j, (f, _) in enumerate(FAMS):
            v = acc[(c, f)]; x = LW + j * (CW + 2)
            o.append(f'<rect x="{x}" y="{y}" width="{CW}" height="{CH}" rx="4" fill="{blue(v)}"><title>{E(label)} / {f}: {v:.3f}</title></rect>')
            o.append(f'<text x="{x + CW / 2}" y="{y + CH / 2 + 5}" font-size="14" font-weight="600" text-anchor="middle" fill="{"#ffffff" if v >= 0.55 else INK}">{v:.2f}</text>')
        y += CH + 2
    o.append(f'<text x="16" y="{y + 26}" font-size="12" fill="{INK2}">찍기 확률: 원 개수 1/6 · 색 1/6 · 도형 1/4 · 큰 글자 1/8 · 작은 라벨 ≈ 0.   40장 기준 표준오차는 최대 약 0.08.</text>')
    o.append("</svg>")
    open(f"{D}/accuracy_heatmap.svg", "w").write("\n".join(o))


def layouts():
    IMG, GEN, BOX = "#257de0", "#f47230", "#f3f3f3"
    rows = [
        ("A. user 턴, 감싸지 않음", "Tar 공식 이해 형식 (i2t_inference.py)",
         [("user", [("img", "<I…> × N"), ("txt", "↵ 질문")]), ("assistant", [("gen", "모델이 여기부터 씀")])]),
        ("B. user 턴, 감쌈", "그림 앞뒤에 생성용 토큰을 붙임",
         [("user", [("tok", "<im_start><Sx>"), ("img", "<I…> × N"), ("tok", "<im_end>"), ("txt", "↵ 질문")]), ("assistant", [("gen", "모델이 여기부터 씀")])]),
        ("C. assistant 턴, 감쌈", "11-26 실험과 같은 위치. C′ 는 그림 토큰·초반 EOS 를 막아 글을 쓰게 함",
         [("user", [("txt", "질문")]), ("assistant", [("tok", "<im_start><Sx>"), ("img", "<I…> × N"), ("tok", "<im_end>"), ("txt", "↵ Looking at the image, the answer is"), ("gen", "모델")])]),
        ("D. 그린 그림을 user 턴에 다시 넣기", "assistant 턴의 그림을 새 user 턴에 감싸지 않고 한 번 더 넣음",
         [("user", [("txt", "질문")]), ("assistant", [("tok", "<im_start><Sx>"), ("img", "<I…> × N"), ("tok", "<im_end>")]),
          ("user", [("img", "<I…> × N"), ("txt", "↵ This is the image. Now answer the question.")]), ("assistant", [("gen", "모델")])]),
    ]
    W, RH = 1120, 112
    H = 64 + len(rows) * RH + 44
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" {FONT} role="img" aria-label="그림을 넣는 네 가지 방식">',
         f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
         f'<text x="16" y="28" font-size="17" font-weight="600" fill="{INK}">그림을 넣는 네 가지 방식</text>',
         f'<text x="16" y="48" font-size="12.5" fill="{INK2}">모든 방식에 system 턴 "You are a helpful assistant." 가 앞에 붙는다. N = 729 (S0) 또는 81 (S2).</text>']
    for i, (title, sub, turns) in enumerate(rows):
        y = 64 + i * RH
        o.append(f'<text x="16" y="{y + 18}" font-size="14" font-weight="600" fill="{INK}">{E(title)}</text>')
        o.append(f'<text x="16" y="{y + 36}" font-size="12" fill="{INK2}">{E(sub)}</text>')
        x = 16
        for role, parts in turns:
            w_parts = [max(74, sum(12.5 if ord(ch) > 0x2E80 else 7.2 for ch in t) + 24) if k != "img" else 108 for k, t in parts]
            tw = sum(w_parts) + 6 * (len(parts) - 1) + 20
            o.append(f'<rect x="{x}" y="{y + 46}" width="{tw}" height="52" rx="8" fill="{BOX}" stroke="{GRID}"/>')
            o.append(f'<text x="{x + 10}" y="{y + 60}" font-size="11" font-weight="600" fill="{INK2}">{role}</text>')
            px = x + 10
            for (k, t), w in zip(parts, w_parts):
                fill = {"img": IMG, "gen": SURF, "tok": SURF, "txt": SURF}[k]
                stroke = {"img": IMG, "gen": GEN, "tok": IMG, "txt": "#bdbdbd"}[k]
                dash = ' stroke-dasharray="5 4"' if k == "gen" else ""
                o.append(f'<rect x="{px}" y="{y + 66}" width="{w}" height="26" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1.5"{dash}/>')
                o.append(f'<text x="{px + w / 2}" y="{y + 83.5}" font-size="12" text-anchor="middle" fill="{"#ffffff" if k == "img" else INK}">{E(t)}</text>')
                px += w + 6
            x += tw + 10
    ly = H - 22
    for lx, (fill, stroke, dash, t) in zip((16, 200, 450, 620), [(IMG, IMG, "", "그림 토큰 <I…>"), (SURF, IMG, "", "그림 경계 토큰 (생성용)"), (SURF, "#bdbdbd", "", "넣어 준 글"), (SURF, GEN, ' stroke-dasharray="5 4"', "모델이 생성하는 부분")]):
        o.append(f'<rect x="{lx}" y="{ly - 12}" width="22" height="14" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.5"{dash}/>')
        o.append(f'<text x="{lx + 30}" y="{ly}" font-size="12" fill="{INK2}">{E(t)}</text>')
    o.append("</svg>")
    open(f"{D}/prompt_layouts.svg", "w").write("\n".join(o))


heatmap(); layouts()
print("wrote", os.listdir(D))
