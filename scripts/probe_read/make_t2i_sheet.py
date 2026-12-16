"""Contact sheets for reports/t2i_self_read.md from decoded images (t2i_self_read.py output dir).
  python scripts/probe_read/make_t2i_sheet.py <t2i_out_dir> reports/t2i_self_read
"""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
G = {t: {j["id"]: j for j in map(json.loads, open(f"{src}/gens_{t}.jsonl"))} for t in ("base", "sft")}
font = lambda s: ImageFont.load_default(size=s)
ROWS = [("base", 0, "base, S0 (729 tokens)"), ("sft", 0, "SFT, S0 (729 tokens)"), ("base", 2, "base, S2 (81 tokens)"), ("sft", 2, "SFT, S2 (81 tokens)")]


def sheet(prefixes, name, cell=168):
    LW, TH = 150, 46
    W, H = LW + len(prefixes) * (cell + 6) + 6, TH + len(ROWS) * (cell + 6) + 6
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    for c, p in enumerate(prefixes):
        prompt = G["base"][f"{p}_s0_0"]["prompt"].replace(" on a white background.", "").replace(" in black", "")
        words, lines, cur = prompt.split(), [], ""
        for w in words:
            if len(cur) + len(w) > 24:
                lines.append(cur); cur = w
            else:
                cur = (cur + " " + w).strip()
        lines.append(cur)
        for k, ln in enumerate(lines[:3]):
            d.text((LW + c * (cell + 6) + 4, 4 + k * 13), ln, fill="#191919", font=font(11))
    for r, (t, s, label) in enumerate(ROWS):
        y = TH + r * (cell + 6)
        d.text((8, y + cell // 2 - 8), label, fill="#191919", font=font(12))
        for c, p in enumerate(prefixes):
            f = f"{src}/img_{t}/{p}_s{s}_0.png"; x = LW + c * (cell + 6)
            if os.path.exists(f):
                im.paste(Image.open(f).convert("RGB").resize((cell, cell), Image.BICUBIC), (x, y))
            else:
                d.rectangle([x, y, x + cell, y + cell], outline="#bdbdbd"); d.text((x + 8, y + 8), "not decoded", fill="#666666", font=font(11))
            n = G[t][f"{p}_s{s}_0"]["n_img_before_stop"]
            if n != (729 if s == 0 else 81):
                d.rectangle([x, y, x + cell - 1, y + 16], fill="#ffffff"); d.text((x + 3, y + 2), f"{n} image tokens (padded)", fill="#191919", font=font(11))
    im.save(f"{dst}/{name}.png", optimize=True); print(name, im.size)


sheet(["colorshape_00", "colorshape_05", "colorshape_10", "colorshape_03", "letter_24", "letter_25", "count_32", "count_34", "count_36"], "sheet_structured", cell=150)
sheet([f"natural_{i}" for i in range(38, 44)], "sheet_natural", cell=200)
