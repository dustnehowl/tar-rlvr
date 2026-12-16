"""GeoSym Stage 1 — step 1: sample 300 problems (150 entry + 150 hard, proportional over subtype), pick corrupt partners,
tokenize the rendered diagrams with TA-Tok (S0 = 729, S2 = 81 tokens).

The diagram (1600x1200) is padded with white to a square (keeps angles) and resized to 384x384 (bicubic) before TA-Tok.
Corrupt partner = another sampled problem with a different image, same tier and same base shape when possible.

  CUDA_VISIBLE_DEVICES=1 python prep.py --data /data/geosym127k --out ~/geosym_stage1/run
"""
import argparse, collections, io, json, os, random, re, sys
import torch, easydict
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import hf_hub_download
from torchvision.transforms.functional import to_tensor

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/data/geosym127k"); ap.add_argument("--out", required=True)
ap.add_argument("--n-per-tier", type=int, default=150); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tar-repo", default=os.path.expanduser("~/tar-grpo-exp1/Tar"))
a = ap.parse_args()
os.makedirs(f"{a.out}/images", exist_ok=True)
rng = random.Random(a.seed)

SHAPES = ["triangle", "rectangle", "square", "circle", "trapezoid", "parallelogram", "rhombus", "pentagon", "hexagon", "polygon"]
DEP = {"as_shown": r"\bas shown\b|\bshown (in|below|above|here)\b|\b(see|refer to) the (figure|diagram|image)\b",
       "from_figure": r"\b(from|based on|according to|using|in) the (figure|diagram|image|picture)\b(?! is| shows| consists| contains)",
       "no_number": None}


def base_shape(q):
    pos = [(m.start(), s) for s in SHAPES for m in [re.search(s, q, re.I)] if m]
    return min(pos)[1] if pos else "other"


def flags(q):
    f = [k for k, p in DEP.items() if p and re.search(p, q, re.I)]
    if not re.search(r"\d", q):
        f.append("no_number")
    return f


rows = []
for tier in ("entry", "hard"):
    pf = pq.ParquetFile(f"{a.data}/geosym_all_v3_diff_{tier}_images.parquet")
    meta = [json.loads(l) for l in open(f"{a.data}/geosym_all_v3_diff_{tier}.jsonl")]
    assert pf.metadata.num_rows == len(meta)
    by = collections.defaultdict(list)
    for i, r in enumerate(meta):
        by[r["subtype"]].append(i)
    quota = {k: round(a.n_per_tier * len(v) / len(meta)) for k, v in by.items()}
    while sum(quota.values()) != a.n_per_tier:
        k = max(quota, key=lambda k: len(by[k])); quota[k] += 1 if sum(quota.values()) < a.n_per_tier else -1
    pick, seen = [], set()
    for k in sorted(by):
        idx = by[k][:]; rng.shuffle(idx); got = 0
        for i in idx:
            if got == quota[k]:
                break
            if meta[i]["image"] in seen:
                continue
            seen.add(meta[i]["image"]); pick.append(i); got += 1
    want = set(pick); off = 0; imgs = {}
    for g in range(pf.num_row_groups):          # row order of the parquet == jsonl order (checked below on the question text)
        n = pf.metadata.row_group(g).num_rows
        loc = sorted(i - off for i in want if off <= i < off + n)
        if loc:
            t = pf.read_row_group(g, columns=["image", "conversations"])
            for j in loc:
                rec = t.slice(j, 1).to_pylist()[0]
                assert rec["conversations"][0]["value"] == meta[off + j]["conversations"][0]["value"]
                imgs[off + j] = rec["image"]["bytes"]
        off += n
    for i in pick:
        r = meta[i]; q = r["conversations"][0]["value"]
        assert q.startswith("<image>\n")
        q = q[len("<image>\n"):]
        pid = f"{tier}_{i:05d}"
        open(f"{a.out}/images/{pid}.png", "wb").write(imgs[i])
        rows.append({"pid": pid, "tier": tier, "subtype": r["subtype"], "type": r["type"], "level": r["level"], "diff": r["diff"], "question": q,
                     "gt": r["gt"], "answer": r["answer"], "image": r["image"], "shape": base_shape(q), "dep_flags": flags(q)})
    print(tier, "sampled", len(pick), "subtype", dict(collections.Counter(meta[i]["subtype"] for i in pick)), flush=True)

# corrupt partner: derangement inside (tier, shape) groups; groups of size 1 fall back to the tier
groups = collections.defaultdict(list)
for k, r in enumerate(rows):
    groups[(r["tier"], r["shape"])].append(k)
small = collections.defaultdict(list)
for key in [k for k, v in groups.items() if len(v) < 2]:
    small[(key[0], "_mixed")] += groups.pop(key)
for key, v in small.items():
    (groups[key].extend(v) if len(v) > 1 else groups[max((k for k in groups if k[0] == key[0]), key=lambda k: len(groups[k]))].extend(v))
for key, v in groups.items():
    sh = v[:]; rng.shuffle(sh)
    for x, y in zip(sh, sh[1:] + sh[:1]):
        rows[x]["corrupt_pid"] = rows[y]["pid"]; rows[x]["corrupt_same_shape"] = rows[x]["shape"] == rows[y]["shape"]
assert all(r["corrupt_pid"] != r["pid"] for r in rows)

sys.path.insert(0, a.tar_repo)
torch.serialization.add_safe_globals([easydict.EasyDict])
from tok.ta_tok import TextAlignedTokenizer
dev = "cuda"
vt = TextAlignedTokenizer.from_checkpoint(hf_hub_download("csuhan/TA-Tok", "ta_tok.pth"), load_teacher=False, input_type="indices").to(dev).eval()


def square(im, size=384):
    im = im.convert("RGB"); s = max(im.size)
    c = Image.new("RGB", (s, s), "white"); c.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return c.resize((size, size), Image.BICUBIC)


with torch.no_grad():
    for s0 in range(0, len(rows), 16):
        ch = rows[s0:s0 + 16]
        x = torch.stack([to_tensor(square(Image.open(f"{a.out}/images/{r['pid']}.png"))) for r in ch]).to(dev)
        for sc in (0, 2):
            codes = vt.encode(x, pool_scale=sc + 1)["bottleneck_rep"].flatten(1).cpu().tolist()
            for r, c in zip(ch, codes):
                r[f"s{sc}"] = c
assert len(rows[0]["s0"]) == 729 and len(rows[0]["s2"]) == 81
with open(f"{a.out}/problems.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("rows", len(rows), "| shape", dict(collections.Counter(r["shape"] for r in rows)), "| corrupt same shape", sum(r["corrupt_same_shape"] for r in rows),
      "| dep flags", dict(collections.Counter(f for r in rows for f in r["dep_flags"])), "| any flag", sum(bool(r["dep_flags"]) for r in rows))
