"""User-side image reading probe, step 1 (CPU, PyTorch): render simple images with a known answer and encode
them with TA-Tok at S0 (729 tokens) and S2 (81 tokens). Writes <out>/probes.jsonl and <out>/img/*.png.

Families (the answer is only in the image):
  count   1..6 black discs                 "How many black circles are in the image?"
  color   one large square, 6 colours      "What colour is the square?"
  shape   one large shape, 4 kinds         "What shape is shown?"
  letter  one large capital letter A..H    "Which capital letter is shown?"
  labels  triangle with 3 small vertex letters (like a geometry figure)   "Which three letters label the vertices?"

  python scripts/probe_read/prep.py --out logs/probe_read --n 40
"""
import argparse, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from PIL import Image, ImageDraw, ImageFont

W = 384
COLORS = {"red": (220, 30, 30), "blue": (30, 60, 220), "green": (30, 160, 60), "yellow": (240, 220, 30),
          "purple": (140, 50, 180), "orange": (245, 140, 20)}
SHAPES = ["circle", "square", "triangle", "star"]
LETTERS = list("ABCDEFGH")


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def blank():
    im = Image.new("RGB", (W, W), "white")
    return im, ImageDraw.Draw(im)


def make(family, rng):
    im, d = blank()
    if family == "count":
        k = rng.randint(1, 6); pts = []
        while len(pts) < k:
            x, y = rng.randint(50, W - 50), rng.randint(50, W - 50)
            if all((x - a) ** 2 + (y - b) ** 2 > 80 ** 2 for a, b in pts):
                pts.append((x, y))
        for x, y in pts:
            d.ellipse([x - 32, y - 32, x + 32, y + 32], fill="black")
        return im, str(k), "How many black circles are in the image? Answer with a single number."
    if family == "color":
        c = rng.choice(list(COLORS)); s = rng.randint(120, 200); x, y = rng.randint(20, W - s - 20), rng.randint(20, W - s - 20)
        d.rectangle([x, y, x + s, y + s], fill=COLORS[c])
        return im, c, "What colour is the square? Answer with one word: " + ", ".join(COLORS) + "."
    if family == "shape":
        s = rng.choice(SHAPES); cx, cy, r = W // 2 + rng.randint(-40, 40), W // 2 + rng.randint(-40, 40), rng.randint(90, 120)
        if s == "circle":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill="black")
        elif s == "square":
            d.rectangle([cx - r, cy - r, cx + r, cy + r], fill="black")
        elif s == "triangle":
            d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill="black")
        else:
            pts = []
            for i in range(10):
                a = -math.pi / 2 + i * math.pi / 5; rr = r if i % 2 == 0 else r * 0.42
                pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
            d.polygon(pts, fill="black")
        return im, s, "What shape is shown? Answer with one word: " + ", ".join(SHAPES) + "."
    if family == "letter":
        c = rng.choice(LETTERS); f = font(240)
        d.text((W // 2, W // 2), c, font=f, fill="black", anchor="mm")
        return im, c, "Which capital letter is shown in the image? Answer with the letter only."
    if family == "labels":
        ls = rng.sample(list("ABCDEFGHKLMNPQRST"), 3)
        pts = [(rng.randint(150, 230), rng.randint(60, 100)), (rng.randint(50, 110), rng.randint(270, 320)), (rng.randint(270, 330), rng.randint(270, 320))]
        d.polygon(pts, outline="black", width=4)
        f = font(30)
        for (x, y), c, off in zip(pts, ls, [(0, -26), (-24, 18), (24, 18)]):
            d.text((x + off[0], y + off[1]), c, font=f, fill="black", anchor="mm")
        return im, "".join(sorted(ls)), "A triangle is drawn with a letter at each vertex. Which three letters label the vertices? Answer with the three letters."
    raise ValueError(family)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs/probe_read")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    os.makedirs(a.out + "/img", exist_ok=True)
    from tar_rlvr.vis.tatok import TATok
    tt = TATok(device=a.device)
    rng = random.Random(0)
    with open(a.out + "/probes.jsonl", "w") as f:
        for fam in ("count", "color", "shape", "letter", "labels"):
            for i in range(a.n):
                im, ans, q = make(fam, rng)
                path = f"{a.out}/img/{fam}_{i:03d}.png"; im.save(path)
                rec = {"id": f"{fam}_{i:03d}", "family": fam, "answer": ans, "question": q, "image": path,
                       "s0": tt.encode(im, 0)[1], "s2": tt.encode(im, 2)[1]}
                f.write(json.dumps(rec) + "\n")
            print("[prep]", fam, "done", flush=True)
    # round-trip sheet for a few images: what survives the tokenizer (decode is 256 px)
    rows = [json.loads(l) for l in open(a.out + "/probes.jsonl")]
    pick = [r for r in rows if r["id"].endswith("_000") or r["id"].endswith("_001")]
    sheet = Image.new("RGB", (256 * 3, 256 * len(pick)), "white")
    for j, r in enumerate(pick):
        sheet.paste(Image.open(r["image"]).resize((256, 256)), (0, 256 * j))
        sheet.paste(tt.decode(0, r["s0"]).resize((256, 256)), (256, 256 * j))
        sheet.paste(tt.decode(2, r["s2"]).resize((256, 256)), (512, 256 * j))
    sheet.save(a.out + "/roundtrip.png")
    print("[prep] wrote", len(rows), "probes; roundtrip sheet: original | S0 | S2")


if __name__ == "__main__":
    main()
