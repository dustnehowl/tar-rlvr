"""Rescore `letter` in sft_read.py records ignoring case (the SFT model answers in lower case, "\nb"), and add the result
to summary_{tag}.json as probe/<cond>/letter_ci. The original case-sensitive `letter` is kept.
  python sft_rescore.py sft
"""
import json, re, sys
out = sys.argv[1]
for tag in ("base", "sft"):
    R = [json.loads(l) for l in open(f"{out}/records_{tag}.jsonl")]
    s = json.load(open(f"{out}/summary_{tag}.json"))
    for c in sorted({r["cond"] for r in R if r["set"] == "probe"}):
        x = [r for r in R if r["set"] == "probe" and r["cond"] == c and r["family"] == "letter"]
        ok = 0
        for r in x:
            m = re.findall(r"(?<![A-Za-z])[A-Za-z](?![A-Za-z])", re.sub(r"<[^>]+>", " ", r["text"]))
            ok += bool(m) and m[0].upper() == r["answer"]
        s[f"probe/{c}"]["letter_ci"] = ok / len(x)
    json.dump(s, open(f"{out}/summary_{tag}.json", "w"), indent=1)
    print(tag, {c.split("/")[1]: v["letter_ci"] for c, v in s.items() if c.startswith("probe/")})
