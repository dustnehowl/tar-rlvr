"""Send a rollout benchmark log to W&B as its own run (group "rollout-bench"), separate from training runs.

  /mnt/work/wandb-venv/bin/python bench_to_wandb.py bench_<tag>.log --name bench-<tag> --entity <entity> [--follow]

Reads the `[bench] {...}` per-update lines; with --follow keeps tailing until BENCH_EXIT appears.
"""
import argparse, json, re, time
import wandb

ap = argparse.ArgumentParser()
ap.add_argument("log"); ap.add_argument("--name", required=True)
ap.add_argument("--project", default="tar-rlvr"); ap.add_argument("--entity", default=None)
ap.add_argument("--follow", action="store_true"); ap.add_argument("--note", default="")
a = ap.parse_args()

run = wandb.init(entity=a.entity, project=a.project, name=a.name, id=a.name, resume="allow",
                 group="rollout-bench", job_type="benchmark", notes=a.note)
wandb.define_metric("bench/update")
wandb.define_metric("bench/*", step_metric="bench/update")
seen, done, pos = set(), False, 0
while True:
    with open(a.log, errors="replace") as f:
        f.seek(pos); chunk = f.read(); pos = f.tell()
    for line in chunk.splitlines():
        if line.startswith("[bench] RESULT "):
            r = json.loads(line[len("[bench] RESULT "):])
            for k, v in r.items():
                if k == "updates": continue
                if isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
                    run.summary[f"{k}_max"] = max(v)
                run.summary[k] = v
        elif line.startswith("[bench] {"):
            r = json.loads(line[len("[bench] "):])
            if "update" not in r or r["update"] in seen: continue
            seen.add(r["update"])
            wandb.log({f"bench/{k}": (int(v) if isinstance(v, bool) else v) for k, v in r.items()})
        elif m := re.match(r"BENCH_EXIT=(\d+)", line):
            run.summary["exit_code"] = int(m.group(1)); done = True
    if done or not a.follow: break
    time.sleep(10)
wandb.finish()
print("uploaded", len(seen), "updates to", run.url)
