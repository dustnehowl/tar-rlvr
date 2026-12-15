#!/bin/bash
# usage: run_bench.sh <tag> <bench args...>   — runs one benchmark in tmux session "sglb"
tag=$1; shift
tmux kill-session -t sglb 2>/dev/null
pgrep -f '^/mnt/work/venv312-sgl/bin/python' | xargs -r kill; sleep 3
D=/mnt/work/tar7b_lm_sgl; mkdir -p $D
for f in /mnt/work/tar7b_lm/*; do b=$(basename $f); [ "$b" = config.json ] || ln -sfn $f $D/$b; done
python3 -c "import json; c=json.load(open('/mnt/work/tar7b_lm/config.json')); c['architectures']=['Qwen2ForCausalLM']; c['vocab_size']=-(-c['vocab_size']//4)*4; json.dump(c,open('$D/config.json','w'),indent=1)"
cd /mnt/work/tar-rlvr
tmux new -d -s sglb "PYTHONPATH=/mnt/work/tar-rlvr /mnt/work/venv312-sgl/bin/python /mnt/work/sgl-setup/bench_rollout.py $* --sgl-model-path $D --config configs/tpu_v6e_7b_r08_gsm8k.yaml --out /mnt/work/sgl-setup/bench_$tag.json > /mnt/work/sgl-setup/bench_$tag.log 2>&1; echo BENCH_EXIT=\$? >> /mnt/work/sgl-setup/bench_$tag.log"
echo "launched $tag"
