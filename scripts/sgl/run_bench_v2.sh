#!/bin/bash
# usage: run_bench_v2.sh <tag> <bench args...>  — vanilla_v2 benchmark (tunix main env) in tmux session "v2b"
tag=$1; shift
if tmux has-session -t sglb 2>/dev/null; then echo "sglang bench still running; not starting"; exit 1; fi
tmux kill-session -t v2b 2>/dev/null
pgrep -f '^/mnt/work/venv312-v2/bin/python' | xargs -r kill; sleep 3
cd /mnt/work/tar-rlvr
tmux new -d -s v2b "PYTHONPATH=/mnt/work/tar-rlvr /mnt/work/venv312-v2/bin/python /mnt/work/sgl-setup/bench_rollout.py --engine v2 $* --config configs/tpu_v6e_7b_r08_gsm8k.yaml --out /mnt/work/sgl-setup/bench_$tag.json > /mnt/work/sgl-setup/bench_$tag.log 2>&1; echo BENCH_EXIT=\$? >> /mnt/work/sgl-setup/bench_$tag.log"
echo "launched $tag"
