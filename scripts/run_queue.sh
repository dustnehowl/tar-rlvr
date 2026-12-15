#!/bin/bash
# 학습을 순서대로 돌린다. 각 run 마다 W&B 업로더(사이드카)를 붙이고, 학습이 끝나면 다음 run 으로.
# 사용: [WANDB_TAGS=a,b,c] WANDB_API_KEY=... nohup scripts/run_queue.sh <config>:<run 이름> [<config>:<run 이름> ...] > logs/queue.log 2>&1 &
# 같은 run 이름으로 다시 돌리면 checkpoint_dir/<이름> 에서 이어서 학습한다 (VM 재부팅 후 재개용).
set -u
cd "$(dirname "$0")/.."
source ${VENV:-/mnt/work/venv311}/bin/activate   # VENV=/mnt/work/venv312-v2 : Tunix main (vanilla_v2 rollout)
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
export HF_HOME=${HF_HOME:-/mnt/work/hf}
[ -f .env ] && { set -a; . ./.env; set +a; }   # WANDB_API_KEY (git 에 안 올라감)
ENTITY=${WANDB_ENTITY:-dustnehowl}

# 시작 가드: TPU 칩이 MIN_DEVICES 개보다 적으면 아무 run 도 시작하지 않는다
# (2026-12-15: VM 이 v6e-4 대신 v6e-1 로 재생성돼 mesh [[4,1]] 에서 바로 죽었다).
MIN_DEVICES=${MIN_DEVICES:-4}
ndev=$(python -c "import jax; print(jax.device_count())" 2>/dev/null | tail -1)
if ! [[ "$ndev" =~ ^[0-9]+$ ]] || [ "$ndev" -lt "$MIN_DEVICES" ]; then
  echo "[queue] $(date -u +%FT%TZ) 중단: jax.device_count()=${ndev:-?} < $MIN_DEVICES (MIN_DEVICES 로 조정)"
  exit 1
fi
echo "[queue] jax.device_count()=$ndev (>= $MIN_DEVICES)"

for item in "$@"; do
  cfg=${item%%:*}; name=${item#*:}
  echo "[queue] $(date -u +%FT%TZ) 시작: $name ($cfg)"
  python scripts/train.py --config "$cfg" --run-name "$name" --debug >> "logs/$name.log" 2>&1 &
  pid=$!
  echo "[queue] train PID $pid → logs/$name.log"
  # 모델 로드 후 텔레메트리 디렉토리가 생기면 업로더 시작 (최대 1시간 대기)
  for _ in $(seq 1 120); do
    [ -f "logs/runs/$name/config.json" ] && break
    kill -0 $pid 2>/dev/null || break
    sleep 30
  done
  if [ -f "logs/runs/$name/config.json" ] && [ -n "${WANDB_API_KEY:-}" ]; then
    /mnt/work/wandb-venv/bin/python scripts/wandb_sync.py "logs/runs/$name" --entity "$ENTITY" --follow --until-pid $pid --tags "${WANDB_TAGS:-}" \
      >> "logs/wandb_sync_$name.log" 2>&1 &
    echo "[queue] wandb_sync PID $!"
  fi
  wait $pid
  rc=$?   # 바로 저장: echo 안의 $(date) 가 $? 를 0 으로 덮어썼다
  echo "[queue] $(date -u +%FT%TZ) 종료: $name (exit $rc)"
done
echo "[queue] 전부 끝"
