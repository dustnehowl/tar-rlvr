import argparse, yaml
from tar_rlvr.train.grpo import train

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--max-steps", type=int, default=None)
p.add_argument("--debug", action="store_true", help="단계별 로그 출력")
p.add_argument("--run-name", default=None, help="텔레메트리 디렉토리 logs/runs/<이름> (기본: 시각)")
p.add_argument("--report-mem", action="store_true", help="끝나면 디바이스별 peak HBM 출력 (dry run 용)")
a = p.parse_args()
with open(a.config) as f:
    cfg = yaml.safe_load(f)
train(cfg, max_steps=a.max_steps, debug=a.debug, run_name=a.run_name)
if a.report_mem:
    import jax
    for d in jax.local_devices():
        st = d.memory_stats() or {}
        print(f"[mem] {d}: peak {st.get('peak_bytes_in_use', 0) / 2**30:.2f} GiB / limit {st.get('bytes_limit', 0) / 2**30:.2f} GiB", flush=True)
