"""Figure for reports/rl_modality_design.md: what each kind of completion is paid.
  python scripts/probe_read/make_rl_figure.py
"""
from xml.sax.saxutils import escape as E
INK, INK2, GRID, SURF, BOX = "#191919", "#666666", "#e6e6e6", "#ffffff", "#f3f3f3"
IMG, GEN = "#257de0", "#bdbdbd"
FONT = "font-family=\"-apple-system,'Segoe UI','Noto Sans KR','Malgun Gothic',sans-serif\""
tw = lambda t: sum(12.5 if ord(c) > 0x2E80 else 7.2 for c in t)
ROWS = [
    ("문제 풀이 과제 (GSM8K)", [
        ([("txt", "풀이 … \\boxed{18}"), ("eos", "끝")], "1", "1", "글로 끝남, 정답"),
        ([("txt", "풀이 …"), ("img", "그림"), ("txt", "… \\boxed{18}"), ("eos", "끝")], "1", "1", "중간 그림은 보지 않음"),
        ([("txt", "풀이 … \\boxed{20}"), ("eos", "끝")], "0", "1", "글로 끝남, 오답"),
        ([("txt", "풀이 …"), ("img", "그림"), ("eos", "끝")], "0", "0", "그림으로 끝남"),
        ([("txt", "풀이 … 풀이 … 풀이 …"), ("cut", "잘림")], "0", "0", "토큰 한도"),
    ]),
    ("그리기 과제 (t2i)", [
        ([("img", "그림 (프롬프트와 맞음)"), ("eos", "끝")], "1", "1", "그림으로 끝남, 내용 맞음"),
        ([("txt", "OK, drawing."), ("img", "그림 (맞음)"), ("eos", "끝")], "1", "1", "앞의 글은 허용"),
        ([("img", "그림 (맞음)"), ("txt", "yes"), ("eos", "끝")], "1", "0", "그림 뒤 군더더기 글"),
        ([("img", "그림 (틀림)"), ("eos", "끝")], "0", "1", "그림으로 끝남, 내용 틀림"),
        ([("txt", "A red circle is …"), ("eos", "끝")], "0", "0", "그림 없음"),
    ]),
]
X_T, X_M, X_N, RH = 560, 650, 730, 34
W = 1010; H = 70 + sum(40 + len(r) * RH + 14 for _, r in ROWS) + 30
o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" {FONT} role="img" aria-label="완성된 답의 형태별 보상">',
     f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
     f'<text x="16" y="28" font-size="17" font-weight="600" fill="{INK}">완성된 답의 형태별 보상:  R = R_과제 + λ · R_모달리티</text>',
     f'<text x="16" y="48" font-size="12.5" fill="{INK2}">R_모달리티는 마지막에 나온 것만 본다. 풀이 중간에 그림을 그렸는지는 어느 항에도 들어가지 않는다.</text>']
y = 70
for title, rows in ROWS:
    o.append(f'<text x="16" y="{y + 16}" font-size="13.5" font-weight="600" fill="{INK}">{E(title)}</text>')
    for x, t in ((X_T, "R_과제"), (X_M, "R_모달리티"), (X_N, "설명")):
        o.append(f'<text x="{x}" y="{y + 16}" font-size="12" font-weight="600" fill="{INK2}" text-anchor="{"start" if x == X_N else "middle"}">{E(t)}</text>')
    o.append(f'<line x1="16" y1="{y + 24}" x2="{W - 16}" y2="{y + 24}" stroke="{GRID}"/>')
    y += 34
    for parts, rt, rm, note in rows:
        x = 28
        for k, t in parts:
            w = max(38, tw(t) + 20)
            fill = {"img": IMG, "txt": SURF, "eos": BOX, "cut": SURF}[k]; stroke = {"img": IMG, "txt": GEN, "eos": GEN, "cut": INK2}[k]
            dash = ' stroke-dasharray="4 3"' if k == "cut" else ""
            o.append(f'<rect x="{x}" y="{y}" width="{w}" height="24" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1.5"{dash}/>')
            o.append(f'<text x="{x + w / 2}" y="{y + 16.5}" font-size="12" text-anchor="middle" fill="{"#ffffff" if k == "img" else INK}">{E(t)}</text>')
            x += w + 5
        for xx, v in ((X_T, rt), (X_M, rm)):
            o.append(f'<rect x="{xx - 17}" y="{y}" width="34" height="24" rx="5" fill="{"#1652a0" if v == "1" else "#f3f7fd"}"/>')
            o.append(f'<text x="{xx}" y="{y + 17}" font-size="13" font-weight="600" text-anchor="middle" fill="{"#ffffff" if v == "1" else INK}">{v}</text>')
        o.append(f'<text x="{X_N}" y="{y + 16.5}" font-size="12" fill="{INK2}">{E(note)}</text>')
        y += RH
    y += 20
o.append(f'<text x="16" y="{H - 14}" font-size="12" fill="{INK2}">파란 칸 = 그림 블록 (&lt;im_start&gt;&lt;S2&gt; + 그림 토큰 81 개 + &lt;im_end&gt;).  "끝" = 턴 종료 토큰.</text>')
o.append("</svg>")
open("reports/rl_modality/reward_cases.svg", "w").write("\n".join(o))
