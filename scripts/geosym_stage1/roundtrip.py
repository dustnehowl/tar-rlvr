"""GeoSym Stage 1 — step 4a: label round-trip images. For 30 problems: original, TA-Tok input (384 px square), resized copies,
and the S0 / S2 tokens decoded back to pixels (AR de-tokenizer 512 px, cfg 4.0 — the decoder Tar uses for its own images).

  CUDA_VISIBLE_DEVICES=1 python roundtrip.py --run ~/geosym_stage1/run --tar-repo ~/Tar
"""
import argparse, json, os, random, sys
import torch, easydict
from PIL import Image
from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--tar-repo", default=os.path.expanduser("~/Tar")); ap.add_argument("--n", type=int, default=30)
a = ap.parse_args(); a.run = os.path.expanduser(a.run)
rows = [json.loads(l) for l in open(f"{a.run}/problems.jsonl")]
rng = random.Random(1); pick = sorted(rng.sample(range(len(rows)), a.n))
out = f"{a.run}/roundtrip"; os.makedirs(out, exist_ok=True)
sys.path.insert(0, a.tar_repo)
torch.serialization.add_safe_globals([easydict.EasyDict])
from tok.mm_autoencoder import MMAutoEncoder
dev = "cuda"
vt = MMAutoEncoder(ar_path=hf_hub_download("csuhan/TA-Tok", "ar_dtok_lp_512px.pth"), encoder_path=hf_hub_download("csuhan/TA-Tok", "ta_tok.pth"),
                   decoder_path=hf_hub_download("peizesun/llamagen_t2i", "vq_ds16_t2i.pt"), encoder_args={"input_type": "rec"}, decoder_args={}).eval().to(dtype=torch.bfloat16, device=dev)


def square(im, size=None):
    im = im.convert("RGB"); s = max(im.size)
    c = Image.new("RGB", (s, s), "white"); c.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return c.resize((size, size), Image.BICUBIC) if size else c


torch.manual_seed(0)
meta = []
for k in pick:
    r = rows[k]; im = Image.open(f"{a.run}/images/{r['pid']}.png").convert("RGB")
    im.save(f"{out}/{r['pid']}_orig.png")
    for w in (800, 512, 384, 256, 192, 128):
        im.resize((w, w * im.height // im.width), Image.BICUBIC).save(f"{out}/{r['pid']}_w{w}.png")
    square(im, 384).save(f"{out}/{r['pid']}_sq384.png")
    for sc in (0, 2):
        vt.ar_model.cls_token_num = len(r[f"s{sc}"]); vt.encoder.pool_scale = sc + 1
        with torch.no_grad():
            x = vt.decode_from_encoder_indices(torch.tensor(r[f"s{sc}"]).unsqueeze(0).to(dev), {"cfg_scale": 4.0})
        x = Image.fromarray(x[0].numpy())
        x.save(f"{out}/{r['pid']}_rtS{sc}.png")
    meta.append(r["pid"]); print(r["pid"], flush=True)
json.dump(meta, open(f"{out}/pids.json", "w"))
# contact sheet: original (square) | TA-Tok input 384 | S0 round-trip | S2 round-trip
T = 256
for part, chunk in enumerate([meta[:15], meta[15:]]):
    sheet = Image.new("RGB", (4 * T * 2 + 10, len(chunk) // 2 * T + (len(chunk) % 2) * T), "white")
    for i, p in enumerate(chunk):
        col, row = i % 2, i // 2
        for j, v in enumerate(("orig", "sq384", "rtS0", "rtS2")):
            im = Image.open(f"{out}/{p}_{v}.png"); im = square(im, T) if v == "orig" else im.resize((T, T), Image.BICUBIC)
            sheet.paste(im, (col * (4 * T + 10) + j * T, row * T))
    sheet.save(f"{out}/sheet_{part}.png")
print("DONE")
