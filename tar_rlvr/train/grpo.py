"""GRPO 학습 진입점 — Tunix 0.1.5 RLCluster + GRPOLearner 어댑터.
API 바뀌면 이 파일만 고친다. scripts/check_env.py 가 심볼 존재를 먼저 확인한다.

Tunix 데이터 규약: train_ds 는 *배치* dict 의 iterable. 각 배치 = {"prompts": [str,...], 그외 컬럼: [...]}.
추가 컬럼(task, ref)은 reward_fn 에 **kwargs 로 그대로 전달된다.
"""
from __future__ import annotations
import jax, optax
import numpy as np
import jax.numpy as jnp
from flax import nnx

from tar_rlvr.rewards import build_reward_fns
from tar_rlvr.data.synthetic import make_synthetic
from tar_rlvr.model import tar as tar_lib

CHAT_SYSTEM = "You are a helpful assistant."


def _pow2(n):
    return 1 << (n - 1).bit_length()


def build_mesh(spec):
    shape, axes = tuple(spec[0]), tuple(spec[1])
    return jax.make_mesh(shape, axes, axis_types=(jax.sharding.AxisType.Auto,) * len(shape))


def build_model_and_tokenizer(cfg, mesh, with_lora: bool = True):
    m = cfg["model"]
    lora = m.get("lora", {}) if with_lora else {}
    if m["kind"] == "tiny":
        from tar_rlvr.model.tiny_tokenizer import ByteTokenizer
        tok = ByteTokenizer(m["num_visual_tokens"])
        model, _ = tar_lib.make_tiny(mesh, tok.vocab_size)
        if lora.get("enabled"):
            model = apply_lora(model, mesh, lora)
        return model, tok
    if m.get("local_path"):                       # 이미 vision_tower 를 뺀 safetensors 디렉토리
        path, stripped = m["local_path"], True
    else:
        from huggingface_hub import snapshot_download
        path, stripped = snapshot_download(m["hf_id"], ignore_patterns=["*.pth"]), False
    model, _ = tar_lib.load_tar7b(path, mesh, remat=m.get("remat", False), already_stripped=stripped)
    if lora.get("enabled"):
        model = apply_lora(model, mesh, lora)
    tok_path = m.get("tokenizer_path") or path
    return model, tar_lib.load_tokenizer(tok_path)


def apply_lora(model, mesh, lora_cfg):
    import qwix
    provider = qwix.LoraProvider(
        module_path=".*q_proj|.*k_proj|.*v_proj|.*o_proj|.*gate_proj|.*down_proj|.*up_proj",
        rank=lora_cfg["rank"], alpha=lora_cfg["alpha"],
    )
    # rngs 필수: 없으면 LoRA A/B 가 둘 다 0 으로 초기화돼 gradient 가 0 → 영원히 안 배움.
    lora_model = qwix.apply_lora_to_model(
        model, provider, **model.get_model_input(), rngs=nnx.Rngs(lora_cfg.get("seed", 0))
    )
    # qwix 동적 서브클래스가 flax 0.12 에서 pytree=True 로 생성돼 nnx.state() 가 비는 문제 우회
    type(lora_model)._pytree__is_pytree = False
    # 새로 생긴 LoRA 파라미터만 샤딩한다. 전체 state 에 걸면 backbone 배열이 새로 만들어져
    # reference(=base) 와 backbone 공유가 깨진다 → KL 기록용 reference 가 7B 를 통째로 한 벌 더 쓰게 됨.
    with mesh:
        state = nnx.state(lora_model, nnx.LoRAParam)
        nnx.update(lora_model, jax.lax.with_sharding_constraint(state, nnx.get_partition_spec(state)))
    return lora_model


def format_prompt(tok, text: str) -> str:
    """Instruct 모델은 chat template 없이는 바로 EOS 를 내버린다. HF 토크나이저면 템플릿 적용."""
    if not hasattr(tok, "apply_chat_template"):
        return text   # tiny ByteTokenizer
    msgs = [{"role": "system", "content": CHAT_SYSTEM}, {"role": "user", "content": text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _heldout_split(rows, n, seed):
    """qid 정렬 후 고정 시드 셔플, 앞 n 개 = held-out. (r06/r07 과 같은 규칙 → 같은 held-out 100)"""
    import random as _random
    order = sorted(rows, key=lambda r: str(r.get("qid", r["prompts"])))
    _random.Random(seed).shuffle(order)
    held = {id(r) for r in order[:n]}
    return order[:n], [r for r in rows if id(r) not in held]


def _drop_mc(rows):
    import json as _json
    return [r for r in rows if "options" not in _json.loads(str(r["ref"]))]


def _eval_set(spec: dict, tok) -> list[dict]:
    """eval.sets 의 한 항목 → 프롬프트 행.
      {source: gsm8k, split: test, n: 500, seed: 0}
      {source: cova_heldout, data: {...cova data 설정...}, n_prompts: 100, seed: 4242, exclude_mc: true}"""
    if spec["source"] == "gsm8k":
        from tar_rlvr.data.gsm8k import load_gsm8k
        rows = load_gsm8k(spec, split=spec.get("split", "test"), n=spec.get("n"), seed=spec.get("seed", 0))
    elif spec["source"] == "cova_heldout":
        from tar_rlvr.data.cova import load_cova
        rows, _ = _heldout_split(load_cova(spec["data"]), spec.get("n_prompts", 100), spec.get("seed", 4242))
        if spec.get("exclude_mc"):
            rows = _drop_mc(rows)
    else:
        raise ValueError(f"eval set source 모름: {spec['source']}")
    for r in rows:
        r["prompts"] = format_prompt(tok, r["prompts"])
    return rows


def build_dataset(cfg, batch_size: int, tok, max_steps: int | None = None, return_eval: bool = False):
    """return_eval=True 면 (batches, eval_sets: {이름: 행 목록}).
    eval.sets 가 없으면 예전 방식: 학습 풀에서 eval.n_prompts 개를 고정 시드로 떼어 held-out ("main" 하나)."""
    d = cfg["data"]
    if d["source"] == "synthetic":
        rows = make_synthetic(d["n_samples"], instruction_kind=d.get("instruction", "sketch"))
    elif d["source"] == "gsm8k":
        from tar_rlvr.data.gsm8k import load_gsm8k
        rows = load_gsm8k(d, split=d.get("split", "train"))
    else:
        from tar_rlvr.data.cova import load_cova
        rows = load_cova(d)
    for r in rows:
        r["prompts"] = format_prompt(tok, r["prompts"])
    ev = cfg.get("eval") or {}
    eval_sets = {}
    if ev.get("sets"):
        for name, spec in ev["sets"].items():
            eval_sets[name] = _eval_set(spec, tok)
            print(f"[data] eval set {name}: {len(eval_sets[name])} rows")
        train_q = {r["qid"] for r in rows}
        for name, er in eval_sets.items():
            overlap = sum(r["qid"] in train_q for r in er)
            if overlap:
                raise ValueError(f"eval set {name} 의 {overlap} 행이 학습 데이터와 겹침")
    else:
        n_eval = min(int(ev.get("n_prompts") or 0), max(0, len(rows) - batch_size))
        eval_rows = []
        if n_eval:
            eval_rows, rows = _heldout_split(rows, n_eval, ev.get("seed", 4242))
            print(f"[data] held-out eval: {len(eval_rows)} rows (학습에서 제외) → train {len(rows)} rows")
        if d.get("exclude_mc"):
            # held-out 분할 뒤에 거른다 → validation 은 r06/r07 held-out 100 의 비객관식 부분집합 (비교 가능)
            nt, ne = len(rows), len(eval_rows)
            rows, eval_rows = _drop_mc(rows), _drop_mc(eval_rows)
            print(f"[data] exclude_mc: train {nt} → {len(rows)}, validation {ne} → {len(eval_rows)}")
        if eval_rows:
            eval_sets["main"] = eval_rows
    # 값은 np.array 여야 한다: Tunix 가 jax.tree.map(np.repeat) 로 G 배 복제하는데 list[str] 이면 구조가 깨진다.
    # Tunix 는 train_ds 를 한 번만 순회하고 멈춘다 → max_steps 만큼 되도록 에폭 반복 (에폭마다 재셔플)
    import math, random, numpy as np
    n_batches = len(rows) // batch_size
    epochs = max(1, math.ceil(max_steps / n_batches)) if max_steps else 1
    batches = []
    for ep in range(epochs):
        order = list(rows)
        random.Random(1000 + ep).shuffle(order)
        for i in range(0, len(order) - batch_size + 1, batch_size):
            chunk = order[i:i + batch_size]
            batches.append({k: np.array([r[k] for r in chunk]) for k in chunk[0]})
    if max_steps:
        batches = batches[:max_steps]   # 7,473 행이면 1 epoch 만으로도 max_steps 보다 많다
    print(f"[data] {len(rows)} rows × {epochs} epochs = {len(batches)} batches of {batch_size} (max_steps={max_steps})")
    return (batches, eval_sets) if return_eval else batches


def train(cfg: dict, max_steps: int | None = None, debug: bool = False, run_name: str | None = None):
    """flax eager-sharding 은 변수 생성 시 mesh 컨텍스트를 요구 → 전체를 set_mesh 안에서."""
    from tunix.utils import compat
    mesh = build_mesh(cfg["mesh"])
    if cfg["grpo"].get("rollout_engine", "vanilla") == "vanilla_v2":
        # vanilla_v2 (Tunix main) 는 모델에 paged attention 경로가 필요하다. Tunix 는 Qwen3/Gemma4 만 구현 → Qwen2 포트.
        # qwix LoRA 가 모델 생성 시점의 __call__ 을 감싸므로 모델을 만들기 전에 설치해야 한다.
        from tar_rlvr.model import qwen2_paged
        qwen2_paged.install()
    with compat.set_mesh(mesh):
        return _train(cfg, mesh, max_steps, debug, run_name)


def _train(cfg, mesh, max_steps, debug, run_name=None):
    from tunix.rl import rl_cluster as rl_cluster_lib
    from tunix.rl.grpo import grpo_learner as grpo_lib
    from tunix.rl.rollout import base_rollout
    from tar_rlvr.train.continuation import install_continuation, install_bridge_mask, visual_metrics

    g = cfg["grpo"]
    steps = max_steps or g["max_steps"]
    tcfg = cfg.get("telemetry", {})
    want_ref = g["beta"] > 0 or tcfg.get("log_kl", False)
    if want_ref and cfg["model"].get("lora", {}).get("enabled"):
        # LoRA 면 reference = LoRA 를 씌우기 전 base. 같은 backbone 을 공유해 가중치 복사가 생기지 않는다.
        reference, tok = build_model_and_tokenizer(cfg, mesh, with_lora=False)
        policy = apply_lora(reference, mesh, cfg["model"]["lora"])
    else:
        policy, tok = build_model_and_tokenizer(cfg, mesh)
        reference = build_model_and_tokenizer(cfg, mesh, with_lora=False)[0] if want_ref else None
    dataset, eval_sets = build_dataset(cfg, g["batch_size"], tok, max_steps=steps, return_eval=True)
    reward_fns = build_reward_fns(cfg["rewards"])
    metric_fns = [visual_metrics]          # 시각 사용률 등 핵심 지표는 항상 기록
    import time as _time
    run_name = run_name or _time.strftime("run_%Y%m%d_%H%M%S")
    tel = None
    if tcfg.get("enabled", True):
        from tar_rlvr.train.telemetry import Telemetry
        tel = Telemetry(cfg, tok, run_dir=f"logs/runs/{run_name}")
        metric_fns.append(tel.metric_fn)
        print(f"[telemetry] logs/runs/{run_name}/ 에 기록 — 업로드: scripts/wandb_sync.py logs/runs/{run_name}")
    if debug:
        from tar_rlvr.train import debug_log
        debug_log.banner("[0. 토크나이저]")
        for name in ("bos_token", "eos_token", "pad_token"):
            print(f"{name} = {getattr(tok, name, None)!r}")
        debug_log.banner("[1. 데이터] 첫 배치")
        for k, v in dataset[0].items():
            print(f"--- {k}\n{v[0]}")
        reward_fns[0] = debug_log.make_logging_reward(reward_fns[0])
        metric_fns.append(debug_log.make_logging_metric([f.__name__ for f in reward_fns], g["num_generations"]))

    engine = g.get("rollout_engine", "vanilla")
    v2 = g.get("rollout_v2") or {}
    v2_kwargs = {}
    if engine == "vanilla_v2":
        dp, tp = int(v2.get("dp", 4)), int(v2.get("tp", 1))
        v2_kwargs = dict(
            data_parallel_size=dp, tensor_parallel_size=tp, top_p=None,
            rollout_vanilla_v2_hbm_utilization=float(v2.get("hbm_utilization", 0.8)),
            # rank 당 동시 시퀀스 수: 한 update 의 completion 전부를 한 번에 돌린다
            rollout_vanilla_v2_max_num_seqs=int(v2.get("max_num_seqs", g["batch_size"] * g["num_generations"] // dp)),
        )
    cluster_cfg = rl_cluster_lib.ClusterConfig(
        role_to_mesh={r: mesh for r in rl_cluster_lib.Role},
        rollout_engine=engine,
        offload_to_cpu=False,
        training_config=rl_cluster_lib.RLTrainingConfig(
            actor_optimizer=optax.adamw(g["learning_rate"]),
            eval_every_n_steps=g.get("eval_every", 10),
            max_steps=steps,
            mini_batch_size=g["batch_size"],   # 프롬프트 수 기준 (generations 곱하지 않음)
            train_micro_batch_size=g.get("train_micro_batch_size"),
            compute_logps_micro_batch_size=g.get("logps_micro_batch_size"),
            rollout_micro_batch_size=g.get("rollout_micro_batch_size"),
            # checkpoint_dir/<run_name>. 같은 run 이름으로 다시 실행하면 Tunix 가 마지막 체크포인트에서 이어간다
            # (데이터도 그만큼 건너뜀). VM 이 꺼져도 run 을 살리기 위한 것.
            checkpoint_root_directory=f"{cfg['checkpoint_dir'].rstrip('/')}/{run_name}" if cfg.get("checkpoint_dir") else None,
            checkpointing_options=_ckpt_options(cfg.get("checkpoint_every_secs", 900)) if cfg.get("checkpoint_dir") else None,
            metrics_logging_options=tel.metrics_logging_options() if tel else None,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=g["max_completion_length"],
            max_prompt_length=g["max_prompt_length"],
            kv_cache_size=_pow2(g["max_prompt_length"] + g["max_completion_length"]),
            temperature=g.get("temperature", 1.0),
            **v2_kwargs,
        ),
    )
    split = int(g.get("train_rows_per_step") or 0)   # 학습 step 하나에 넣을 completion 행 수 (G 보다 작게 → 그룹을 쪼갬)
    if split and g["num_generations"] % split:
        raise ValueError(f"train_rows_per_step={split} 는 num_generations={g['num_generations']} 의 약수여야 한다")
    k_split = g["num_generations"] // split if split else 1
    with _actor_grad_acc_multiplier(k_split):
        cluster = rl_cluster_lib.RLCluster(actor=policy, reference=reference, tokenizer=tok, cluster_config=cluster_cfg)
    if engine == "vanilla_v2":
        install_strip_eos(cluster, tok)
    if k_split > 1:
        install_train_split(cluster, k_split)
    cont = g.get("continuation", {})
    if cont.get("enabled", True):
        install_continuation(cluster, tok, max_completion=g["max_completion_length"],
                             min_cont=cont.get("min_tokens", 96),
                             bridge=cont.get("bridge", "\nBased on the sketch, "), debug=debug)
    fi = g.get("forced_image") or {}
    if g.get("forbid_tokens"):
        # text-only: 샘플러 logits mask (oracle_eval.py --forbid 와 같은 Sampler.forbidden_tokens). 학습·eval 롤아웃 모두.
        if cont.get("enabled", True) or fi.get("enabled"):
            raise ValueError("forbid_tokens (text-only) 는 continuation / forced_image 를 끈 상태에서만 쓴다")
        ids = install_forbidden_tokens(cluster, tok, g["forbid_tokens"])
        metric_fns.append(make_text_only_check(g["forbid_tokens"], step_fn=lambda: int(cluster.global_steps)))
        print(f"[text-only] 샘플러 logits mask: {dict(zip(g['forbid_tokens'], ids))}")
    learner = grpo_lib.GRPOLearner(
        rl_cluster=cluster,
        # beta=0 이면 KL 은 기록만 한다 → 음수가 안 나오는 k3 추정치(low_var_kl). beta>0 이면 기존 기본값 유지.
        algo_config=grpo_lib.GRPOConfig(num_generations=g["num_generations"], beta=g["beta"], epsilon=g["epsilon"],
                                        kl_loss_mode=g.get("kl_loss_mode", "low_var_kl" if g["beta"] == 0 else "kl"),
                                        loss_agg_mode=g.get("loss_agg_mode", "sequence-mean-token-mean")),
        reward_fns=reward_fns,
        metric_fns=metric_fns,
    )
    if k_split > 1:
        # 재개 시 데이터 건너뛰기 보정: Tunix 는 actor_trainer.iter_steps (= train_steps × actor grad-acc) 만큼
        # 데이터 iterator 를 건너뛴다. train_split 이 actor grad-acc 를 k 배로 올려 두었으므로 그대로면 k 배 많이 건너뛴다
        # (update 76 재개 시 608 대신 1,216 프롬프트). iterator 한 칸 = train_micro_batch_size 프롬프트, update 당 batch/micro 칸.
        per_update = g["batch_size"] // (g.get("train_micro_batch_size") or g["batch_size"])
        done = int(cluster.actor_trainer.train_steps)
        if learner._last_iter_step != done * per_update:
            print(f"[train_split] 재개 data skip 보정: {learner._last_iter_step} → {done * per_update} (update {done} × {per_update})")
        learner._last_iter_step = done * per_update
    if cont.get("enabled", True) and cont.get("mask_bridge", False):
        install_bridge_mask(learner)
    elif cont.get("mask_bridge", False):
        raise ValueError("continuation.mask_bridge 는 continuation.enabled 와 같이 쓴다")
    if fi.get("enabled"):
        if cont.get("enabled", True):
            raise ValueError("forced_image 는 continuation 과 같이 쓰지 않는다 (그림 뒤 EOS 에 텍스트를 붙이지 않는 실험)")
        from tar_rlvr.train import forced_image
        forced_image.install(learner, g["num_generations"], fi.get("per_group", 2), fi.get("prefix", forced_image.DEFAULT_PREFIX))
    if tel:
        tel.attach(cluster, learner, eval_sets)
    # Tunix 는 actor 를 내부 복사본으로 학습하므로 반드시 actor_trainer.model 을 봐야 한다
    before = _lora_snapshot(cluster.actor_trainer.model) if debug else None
    learner.train(dataset)
    if tel:
        tel.finish()   # 마지막 update 의 time/* 기록 + 마지막 step eval
    if debug:
        after = _lora_snapshot(cluster.actor_trainer.model)
        delta = float(jnp.sqrt(sum(jnp.sum(jnp.square(a - b)) for a, b in zip(after, before))))
        print(f"\n[check] LoRA update L2 = {delta:.3e}  (lr={g['learning_rate']}; 0 이면 gradient 가 안 흐르는 것)")
    return learner


def _ckpt_options(every_secs: int):
    import orbax.checkpoint as ocp
    return ocp.CheckpointManagerOptions(
        save_decision_policy=ocp.checkpoint_managers.ContinuousCheckpointingPolicy(minimum_interval_secs=every_secs),
        max_to_keep=2)


def _lora_snapshot(model):
    return [x.astype(jnp.float32) for x in jax.tree.leaves(nnx.state(model, nnx.LoRAParam))]


def install_strip_eos(cluster, tok):
    """vanilla_v2 는 completion 의 토큰·텍스트 끝에 EOS 를 남긴다. 기존 vanilla 샘플러는 첫 EOS 앞에서 자른다.
    채점 (텍스트 끝의 답 추출) 과 학습 토큰이 기존과 같도록 끝의 EOS 하나를 떼어낸다 (학습·eval 롤아웃 모두)."""
    import dataclasses
    ro = cluster.rollout
    gen = ro.generate
    eos = int(ro.eos_id())
    eos_text = tok.decode([eos])

    def generate(*a, **kw):
        out = gen(*a, **kw)
        if getattr(out, "logprobs", None) is not None or getattr(out, "logits", None) is not None:
            raise NotImplementedError("install_strip_eos: logprobs/logits 를 같이 자르는 경로는 없다")
        toks = [np.asarray(t)[:-1] if len(t) and int(t[-1]) == eos else np.asarray(t) for t in out.tokens]
        text = [x[:-len(eos_text)] if eos_text and x.endswith(eos_text) else x for x in out.text]
        return dataclasses.replace(out, tokens=toks, text=text)

    ro.generate = generate
    print(f"[vanilla_v2] completion 끝의 EOS ({eos_text!r}, id {eos}) 를 떼어낸다")


def install_forbidden_tokens(cluster, tok, names):
    """롤아웃 샘플러가 names 토큰을 절대 내지 않게 한다 (logits = -inf, 모든 decode step, greedy 포함).
    Tunix vanilla rollout 은 forbidden_tokens 를 넘기지 않으므로 샘플러 인스턴스의 클래스를 바꿔 주입한다."""
    ids = [tok.convert_tokens_to_ids(n) for n in names]
    unk = getattr(tok, "unk_token_id", None)
    if any(i is None or (unk is not None and i == unk) for i in ids):
        raise ValueError(f"forbid_tokens 중 토크나이저에 없는 토큰: {dict(zip(names, ids))}")
    forbid = tuple(int(i) for i in ids)
    if cluster.cluster_config.rollout_engine == "vanilla_v2":
        # vanilla_v2 엔진에는 forbidden_tokens 가 없다 → Qwen2 paged 경로가 logits 를 돌려주기 직전에 마스크 (첫 생성 전에 설정)
        from tar_rlvr.model import qwen2_paged
        qwen2_paged.FORBIDDEN_IDS = forbid
        return list(forbid)
    sampler = cluster.rollout._sampler
    base = type(sampler)

    class _Forbid(base):
        def __call__(self, *a, forbidden_tokens=None, **kw):
            merged = tuple(dict.fromkeys(tuple(forbidden_tokens or ()) + forbid))
            return base.__call__(self, *a, forbidden_tokens=merged, **kw)

    _Forbid.__name__ = f"Forbid{base.__name__}"
    sampler.__class__ = _Forbid
    return list(forbid)


def make_text_only_check(names, step_fn):
    """step 0 에서 금지 토큰이 하나라도 나오면 멈춘다. 이후엔 개수만 기록 (visual/forbidden_token_completions)."""
    import numpy as np

    def text_only_check(prompts, completions, rewards, advantages=None, **cols):
        comps = [c.decode("utf-8", "replace") if isinstance(c, (bytes, bytearray)) else str(c) for c in completions]
        bad = sum(any(n in c for n in names) for c in comps)
        if step_fn() == 0 and bad:
            raise RuntimeError(f"text-only assert 실패 (step 0): 금지 토큰 {names} 를 포함한 completion {bad}/{len(comps)}")
        return {"visual/forbidden_token_completions": (float(bad), np.sum)}

    return text_only_check


import contextlib


@contextlib.contextmanager
def _actor_grad_acc_multiplier(k: int):
    """RLCluster 가 actor Trainer 를 만들 때만 gradient_accumulation_steps 를 k 배로 (데이터 준비 쪽은 그대로).
    actor_config 는 RLCluster 안에서 deepcopy 되므로 cluster_config 는 안 바뀐다.
    Trainer 는 이 값으로 optax.MultiSteps(k 배) 와 train_steps (= optimizer update 수) 를 센다."""
    if k <= 1:
        yield
        return
    from tunix.rl import rl_cluster as rl_cluster_lib
    Orig = rl_cluster_lib.rl_trainer.Trainer

    def make(*a, training_config=None, **kw):
        if training_config is not None and getattr(training_config, "metrics_prefix", None) == "actor":
            gas = training_config.gradient_accumulation_steps or 1
            training_config.gradient_accumulation_steps = gas * k
            print(f"[train_split] actor gradient_accumulation_steps {gas} → {gas * k}")
        return Orig(*a, training_config=training_config, **kw)

    rl_cluster_lib.rl_trainer.Trainer = make
    try:
        yield
    finally:
        rl_cluster_lib.rl_trainer.Trainer = Orig


def install_train_split(cluster, k: int):
    """update_actor 에 들어오는 TrainExample (프롬프트 1개 × G 행) 을 행 방향으로 k 조각으로 나눠 학습 step k 번.
    advantage 는 이미 그룹 단위로 계산돼 있다. token-mean 의 분모는 조각별 토큰 수가 된다 (그룹 전체가 아니라)."""
    import dataclasses as _dc
    orig = cluster.update_actor

    def split_one(ex):
        B = int(np.asarray(ex.completion_ids).shape[0])
        if B % k:
            raise RuntimeError(f"train_split: 행 {B} 가 {k} 로 안 나뉨")
        n = B // k
        out = []
        for j in range(k):
            upd = {}
            for f in _dc.fields(ex):
                v = getattr(ex, f.name)
                if v is not None and hasattr(v, "shape") and len(v.shape) >= 1 and v.shape[0] == B:
                    upd[f.name] = v[j * n:(j + 1) * n]
            out.append(ex.replace(**upd))
        return out

    def update_actor(train_ds, eval_ds, skip_jit=False):
        parts = [p for ex in train_ds for p in split_one(ex)]
        return orig(parts, eval_ds, skip_jit)

    cluster.update_actor = update_actor
    print(f"[train_split] 학습 micro-batch 를 {k} 조각으로 나눔")
