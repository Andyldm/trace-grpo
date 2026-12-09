#!/usr/bin/env bash
set -x

# ============================================================
# Tau2-bench PPO training with Privileged-Info Injection
#
# 模型与 GPU 配置：
#   模型: Qwen3-8B  /data/hf_hub/models/Qwen3-8B
#   GPU:  0-7（8 卡）  trainer.n_gpus_per_node=8
#
# 默认 privileged_info_ratio=0.4（TRACE privileged-info injection）。
# airline/retail context 8192+4096=12288（prompt 较短，够用）。
# telecom context 10240+4096=14336（policy ~6000 tokens；default 多轮对话需更大 response，超长轨迹由 overlong_filter mask）。
# 无特权 baseline：PRIVILEGED_INFO_RATIO=0.0 bash exp/train_tau2_agent.sh
#
# Checkpoint / 续训：
#   默认 TAU2_RESUME_MODE=auto：同 TRAINER_EXPERIMENT_NAME 下自动从最新 global_step_* 续训。
#   全新开跑：TAU2_RESUME_MODE=disable 或换 TRAINER_EXPERIMENT_NAME。
#   默认 TAU2_SAVE_FREQ=10（每 10 step 存盘；OOM 后最多丢 ~9 step）。
#   max_actor_ckpt_to_keep=null：保留全部 checkpoint，不自动删旧档。
#
# 使用前：
#   1. 安装 tau2（与训练用同一解释器）：
#        pip install -e examples/tau2-bench-main/
#      or: export TAU2_SRC=/path/to/tau2-bench/src
#   2. 注册数据集（官方 train/test：split_tasks.json；airline/retail/telecom 域）：
#        $PYTHON -m examples.tau2bench.prepare_tau2_data \
#            --domains airline
#      （已注册可跳过：SKIP_PREPARE=1 ./exp/train_tau2_agent.sh）
#
# ---- 域选择 -------------------------------------------------------
#   默认 TAU2_DOMAIN=telecom（default 模式，agent ↔ user sim，对齐官方 leaderboard）
#
#   直接跑 telecom：
#     bash exp/train_tau2_agent.sh
#
#   切回 airline / retail：
#     TAU2_DOMAIN=airline bash exp/train_tau2_agent.sh
#     TAU2_DOMAIN=retail  bash exp/train_tau2_agent.sh
#
#   telecom solo 模式（agent 直接调 user tools，无 user sim，省 API 费用）：
#     TAU2_DOMAIN=telecom TAU2_FORCE_NON_SOLO=0 bash exp/train_tau2_agent.sh
#     （solo 模式不需要 OPENAI_API_KEY）
# ============================================================

# ---- artifact paths -------------------------------------------------------
RLLM_ARTIFACT_ROOT="${RLLM_ARTIFACT_ROOT:-/data/rllm}"
# Ray session / spill 放 /data，避免占满 /tmp；与 bfcl 脚本一致
export RAY_TMPDIR="${RAY_TMPDIR:-${RLLM_ARTIFACT_ROOT}/ray_tmp}"
export RAY_spill_dir="${RAY_spill_dir:-${RLLM_ARTIFACT_ROOT}/ray_spill}"
TRAINER_PROJECT_NAME="${TRAINER_PROJECT_NAME:-rllm-agent}"
TAU2_DOMAIN="${TAU2_DOMAIN:-telecom}"
# TAU2_FORCE_NON_SOLO：telecom 默认走 default 模式（agent ↔ user sim，对齐官方 leaderboard）。
# 设 TAU2_FORCE_NON_SOLO=0 可切回 solo 模式（无 user sim，省 API 费用）。
# 对 airline/retail 无影响（它们本来就是 non-solo）。
if [ "${TAU2_DOMAIN}" = "telecom" ]; then
    TAU2_FORCE_NON_SOLO="${TAU2_FORCE_NON_SOLO:-1}"
else
    TAU2_FORCE_NON_SOLO="${TAU2_FORCE_NON_SOLO:-0}"
fi
# 实验名：telecom solo 加 -solo 后缀以区分 default 版
if [ "${TAU2_DOMAIN}" = "telecom" ] && [ "${TAU2_FORCE_NON_SOLO}" = "0" ]; then
    _DOMAIN_SUFFIX="telecom-solo"
else
    _DOMAIN_SUFFIX="${TAU2_DOMAIN}"
fi
TRAINER_EXPERIMENT_NAME="${TRAINER_EXPERIMENT_NAME:-info-tau2bench-${_DOMAIN_SUFFIX}-agent-Qwen3-8B}"
ACTOR_MODEL_PATH_SRC="${ACTOR_MODEL_PATH_SRC:-/data/hf_hub/models/Qwen3-8B}"
# 将模型预热到 /dev/shm（tmpfs），避免 8 个 FSDP rank 同时从慢盘读 16GB
# 触发的 gloo barrier 600s 超时。SKIP_SHM_PREHEAT=1 可禁用。
ACTOR_MODEL_PATH="${ACTOR_MODEL_PATH:-/dev/shm/verl-cache/Qwen3-8B}"
HYDRA_RUN_TS="$(date +%Y%m%d_%H%M%S)"

# ---- env vars -------------------------------------------------------------
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
# vLLM V1 CuMem 与 expandable_segments:True 不兼容（会 assert）
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False,garbage_collection_threshold:0.8"
export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_ITERATION_TIMEOUT_S=100000000000

# 修复 _build_model_optimizer 阶段 gloo barrier 600s 超时：
# /data 是慢盘 + 8 个 FSDP rank 同时读 16GB safetensors，shard 加载实测 130-240s/个，
# 5 个 shard 共 ~19 分钟，超过默认 600s barrier timeout 导致 Connection closed by peer。
# 解法：把模型预热到 /dev/shm（503GB tmpfs）+ 加大 gloo/nccl timeout。
export TORCH_GLOO_TIMEOUT_SECONDS=3600
export GLOO_SOCKET_IFNAME=lo
export NCCL_TIMEOUT=3600
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# SwanLab：有 API KEY 走云端，否则本地 swanlog
if [ -n "${SWANLAB_API_KEY:-}" ]; then
    export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
else
    export SWANLAB_MODE="local"
fi
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${RLLM_ARTIFACT_ROOT}/swanlog}"
export VERL_FILE_LOGGER_ROOT="${VERL_FILE_LOGGER_ROOT:-${RLLM_ARTIFACT_ROOT}/verl_file_logs}"
export TENSORBOARD_DIR="${TENSORBOARD_DIR:-${RLLM_ARTIFACT_ROOT}/tensorboard/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}}"

# tau2 可选 PYTHONPATH 注入（不 pip install 时用）
TAU2_SRC="${TAU2_SRC:-}"
if [ -n "${TAU2_SRC}" ]; then
    export PYTHONPATH="${TAU2_SRC}:${PYTHONPATH:-}"
fi

mkdir -p \
    "${SWANLAB_LOG_DIR}" \
    "${VERL_FILE_LOGGER_ROOT}" \
    "${RAY_TMPDIR}" \
    "${RAY_spill_dir}" \
    "${RLLM_ARTIFACT_ROOT}/checkpoints/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}" \
    "${RLLM_ARTIFACT_ROOT}/logs/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}" \
    "${RLLM_ARTIFACT_ROOT}/hydra/${TRAINER_PROJECT_NAME}" \
    "${RLLM_ARTIFACT_ROOT}/sdk"

# ---- GPU：默认 8 卡（0-7）；可通过 CUDA_VISIBLE_DEVICES 覆盖（如避开被占用的卡）----
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

# ---- Python 解释器：与 appworld / prepare 保持同一 venv ------------------
PYTHON="${PYTHON:-python}"

# 定位仓库根
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
RLLM_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd -P)"
cd "${RLLM_REPO_ROOT}" || exit 1
export PYTHONPATH="${RLLM_REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

# tau2 user sim (openai/gpt-4o-mini via OpenAI-compatible API). Secrets in exp/.env (gitignored).
if [ -f "${SCRIPT_DIR}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/.env"
    set +a
fi
export OPENAI_API_BASE="${OPENAI_API_BASE:-https://api.openai.com/v1}"
if [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "[warn] OPENAI_API_KEY unset — tau2 user simulator will fail."
fi

# tau2 user sim 经 litellm/httpx 调 OpenAI 兼容 API。tmux/Clash 常注入
# ALL_PROXY=socks5h://127.0.0.1:7891，但 venv 未装 socksio → user sim 全挂、reward 恒 0。
# Clear proxy env for user sim by default. Set TAU2_KEEP_PROXY=1 to keep proxy settings.
if [ "${TAU2_KEEP_PROXY:-0}" != "1" ]; then
    unset ALL_PROXY all_proxy HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy
    echo "[tau2] cleared proxy env for user sim (set TAU2_KEEP_PROXY=1 to keep)."
fi

# default 模式（telecom 或 airline/retail）启动前做一次 user sim 连通性检查
_NEEDS_USER_SIM=0
if [ "${TAU2_DOMAIN}" = "telecom" ] && [ "${TAU2_FORCE_NON_SOLO}" = "1" ]; then
    _NEEDS_USER_SIM=1
elif [ "${TAU2_DOMAIN}" != "telecom" ]; then
    _NEEDS_USER_SIM=1
fi
if [ "${SKIP_USER_SIM_CHECK:-0}" != "1" ] && [ "${_NEEDS_USER_SIM}" = "1" ] && [ -n "${OPENAI_API_KEY:-}" ]; then
    echo "[tau2] checking user sim API (${OPENAI_API_BASE}) ..."
    if ! "${PYTHON}" - <<'PY'
import os, sys
sys.path.insert(0, "examples/tau2-bench-main/src")
from tau2.data_model.message import UserMessage
from tau2.utils.llm_utils import generate

resp = generate(
    model="openai/gpt-4o-mini",
    messages=[UserMessage(role="user", content="Reply with exactly: OK")],
    max_tokens=8,
    temperature=0.0,
)
content = (resp.content or "").strip()
if not content:
    raise SystemExit("empty user sim response")
print(f"[tau2] user sim OK: {content[:40]!r}")
PY
    then
        echo "[error] user sim API check failed — fix OPENAI_API_KEY / OPENAI_API_BASE or proxy, then retry."
        echo "        To skip: SKIP_USER_SIM_CHECK=1 bash exp/train_tau2_agent.sh"
        exit 1
    fi
fi

# 注册 tau2bench → DatasetRegistry（可 SKIP_PREPARE=1 跳过）
# Run with -m so package root is on sys.path (matches DatasetRegistry).
if [ "${SKIP_PREPARE:-0}" != "1" ]; then
    "${PYTHON}" -m examples.tau2bench.prepare_tau2_data \
        --domains "${TAU2_DOMAIN}"
fi

# ---- 将模型预热到 /dev/shm（tmpfs）----------------------------------------
# 重启机器后 /dev/shm 会清空，需要重新拷贝；SKIP_SHM_PREHEAT=1 可跳过。
if [ "${SKIP_SHM_PREHEAT:-0}" != "1" ]; then
    SHM_FLAG="${ACTOR_MODEL_PATH}/.copy_complete"
    if [ -f "${SHM_FLAG}" ]; then
        echo "[shm preheat] model already cached at ${ACTOR_MODEL_PATH}, skip copy."
    else
        echo "[shm preheat] copying ${ACTOR_MODEL_PATH_SRC} -> ${ACTOR_MODEL_PATH} ..."
        rm -rf "${ACTOR_MODEL_PATH}"
        mkdir -p "$(dirname "${ACTOR_MODEL_PATH}")"
        cp -r "${ACTOR_MODEL_PATH_SRC}" "${ACTOR_MODEL_PATH}"
        touch "${SHM_FLAG}"
        echo "[shm preheat] done. size: $(du -sh "${ACTOR_MODEL_PATH}" | cut -f1)"
    fi
fi

# 启动前清理残留 Ray，避免 GCS startup timeout（Deadline Exceeded）
RAY_BIN="$(dirname "${PYTHON}")/ray"
if [ -x "${RAY_BIN}" ]; then
    echo "[ray] stopping leftover Ray processes ..."
    "${RAY_BIN}" stop --force 2>/dev/null || true
    sleep 3
fi

# ============================================================
# 超参说明（8 × A6000-48GB / Qwen3-8B）
# airline ρ=0.4（8192+4096）；算法超参仍对齐 rlz4（lr/kl 等）
# ============================================================
#
# ---- 步数预算（drop_last=True）----
#   airline : 30 train tasks → floor(30/8)=3  steps/epoch × 15 = 45  total steps
#   retail  : 74 train tasks → floor(74/8)=9  steps/epoch × 15 = 135 total steps
#   telecom : 74 train tasks → floor(74/8)=9  steps/epoch × 15 = 135 total steps
#   换卡数时勿改 train_batch_size / total_epochs，否则步数会变。
#
# ---- 显存关键参数 ----
#   airline/retail: 8192+4096=12288；telecom: 10240+4096=14336
#   - train_batch_size=8 / ppo_mini_batch_size=8 / multiplier=1
#   - 单步轨迹数 = 8 × 8 = 64
#   - max_num_seqs=4
#   - privileged_info_ratio=0.4（PRIVILEGED_INFO_RATIO 可覆盖）
#   - gpu_memory_utilization / max_num_seqs / ppo_mini_batch 见 TAU2_OOM_SAFE（默认档 2）
#
# ---- 算法超参（与 rlz4 ρ=0 成功 run 一致）----
#   - lr=1e-6 / use_kl_loss=True / kl_loss_coef=0.003 / kl_coef=0.001
#
# ---- 2026-06-06 backward OOM 说明 ----
#   14336 序列 + thinking 开 → backward 峰值高于 12288；若 OOM 可 TAU2_MAX_RESPONSE=3072 或 TAU2_OOM_SAFE=2。
#   各卡另有 pid 3197759 常驻 ~2.2GB，进一步压缩余量。
#
# ---- Rollout 长尾控制 ----
# 64 条轨迹必须等最慢一条结束；不设 timeout 时偶发 hang 可拖 1h+。
# airline/retail/telecom 统一 1800s（30min，30 步）；更长可用 TAU2_MAX_STEPS 覆盖。
# fallback_when_all_filtered=True：全组被 rejection 过滤时仍更新，避免 epoch 空转导致 step 不足。
# overlong_filter 对 TIMEOUT/TRUNCATION/MAX_STEPS 轨迹 mask 梯度。
#
# ---- Reward 监控 ----
# 训练与验证均使用官方 binary reward（与 tau2 排行榜一致）。
# Tau2Env 仍会同时记录 traj/binary_reward_mean 和 traj/ratio_reward_mean 供对比。
#
# ---- 跑稳后可探索 ----
#   - rejection_sample.multiplier 1→2
#   - rollout.n 8→12
#   - lr 1e-6→2e-6（val 涨稳后再提）
#   - rollout.temperature 0.6→0.75（val 稳定后再加探索）
#
# ---- 再 OOM 时（12288 backward 仍可能 OOM，默认档 2）----
#   TAU2_OOM_SAFE=2（默认）: gpu_mem=0.40, max_num_seqs=2, ppo_mini_batch=4
#   TAU2_OOM_SAFE=1: gpu_mem=0.50, max_num_seqs=2, ppo_mini_batch=8
#   TAU2_OOM_SAFE=0（显存充裕）: gpu_mem=0.55, max_num_seqs=4, ppo_mini_batch=8
#   勿减 train_batch_size（会直接改变 45 步预算）。
# ============================================================

# ---- 序列长度 ----
# airline/retail 默认 8192+4096 够用（初始 prompt ~2500 tokens）。
# telecom：policy 本身就 ~5700–7000 tokens（solo 含 user_tools 更大），
#   8192 不够；16384 backward 易 OOM。默认 10240+4096（default 模式 TRUNCATION 更少），可用环境变量覆盖。
if [ "${TAU2_DOMAIN}" = "telecom" ]; then
    TAU2_MAX_PROMPT="${TAU2_MAX_PROMPT:-10240}"
    TAU2_MAX_RESPONSE="${TAU2_MAX_RESPONSE:-4096}"
else
    TAU2_MAX_PROMPT="${TAU2_MAX_PROMPT:-8192}"
    TAU2_MAX_RESPONSE="${TAU2_MAX_RESPONSE:-4096}"
fi
TAU2_MAX_SEQ_LEN=$((TAU2_MAX_PROMPT + TAU2_MAX_RESPONSE))
PRIVILEGED_INFO_RATIO="${PRIVILEGED_INFO_RATIO:-0.4}"

# ---- 交互步数 ----
# telecom 官方 eval 用 100 步，但训练 50 步会显著拉长轨迹、加重 OOM 与 rollout 长尾。
# 三域训练默认统一 30 步；未跑满的任务由 overlong_filter 处理 MAX_STEPS 截断。
# 需要更长交互：TAU2_MAX_STEPS=40 bash exp/train_tau2_agent.sh
TAU2_MAX_STEPS="${TAU2_MAX_STEPS:-30}"
TAU2_TRAJECTORY_TIMEOUT="${TAU2_TRAJECTORY_TIMEOUT:-1800}"

# ---- Checkpoint / resume ----
TAU2_RESUME_MODE="${TAU2_RESUME_MODE:-auto}"
TAU2_SAVE_FREQ="${TAU2_SAVE_FREQ:-10}"
TAU2_MAX_CKPT_KEEP="${TAU2_MAX_CKPT_KEEP:-null}"
CKPT_DIR="${RLLM_ARTIFACT_ROOT}/checkpoints/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}"
if compgen -G "${CKPT_DIR}/global_step_*" >/dev/null; then
    LATEST_CKPT=$(ls -d "${CKPT_DIR}"/global_step_* 2>/dev/null | sort -t_ -k3 -n | tail -1)
    echo "[tau2] existing checkpoint: ${LATEST_CKPT} (resume_mode=${TAU2_RESUME_MODE})"
elif [ "${TAU2_RESUME_MODE}" = "auto" ]; then
    echo "[tau2] no checkpoint in ${CKPT_DIR}; will train from scratch."
fi

# ---- OOM 档位 ----
# airline/retail 12288 seq len；telecom 14336 seq len（KV cache 仍高于 airline，gpu_mem 相应提高）
TAU2_OOM_SAFE="${TAU2_OOM_SAFE:-2}"
if [ "${TAU2_DOMAIN}" = "telecom" ]; then
    _GPU_MEM_0=0.60; _GPU_MEM_1=0.55; _GPU_MEM_2=0.45
else
    _GPU_MEM_0=0.55; _GPU_MEM_1=0.50; _GPU_MEM_2=0.40
fi
case "${TAU2_OOM_SAFE}" in
    0)
        TAU2_GPU_MEMORY_UTIL="${TAU2_GPU_MEMORY_UTIL:-${_GPU_MEM_0}}"
        TAU2_MAX_NUM_SEQS="${TAU2_MAX_NUM_SEQS:-4}"
        TAU2_PPO_MINI_BATCH="${TAU2_PPO_MINI_BATCH:-8}"
        ;;
    1)
        TAU2_GPU_MEMORY_UTIL="${TAU2_GPU_MEMORY_UTIL:-${_GPU_MEM_1}}"
        TAU2_MAX_NUM_SEQS="${TAU2_MAX_NUM_SEQS:-2}"
        TAU2_PPO_MINI_BATCH="${TAU2_PPO_MINI_BATCH:-8}"
        ;;
    *)
        TAU2_GPU_MEMORY_UTIL="${TAU2_GPU_MEMORY_UTIL:-${_GPU_MEM_2}}"
        TAU2_MAX_NUM_SEQS="${TAU2_MAX_NUM_SEQS:-2}"
        TAU2_PPO_MINI_BATCH="${TAU2_PPO_MINI_BATCH:-4}"
        ;;
esac

echo "[tau2 train] domain=${TAU2_DOMAIN} seq=${TAU2_MAX_SEQ_LEN} (prompt=${TAU2_MAX_PROMPT} response=${TAU2_MAX_RESPONSE}) max_steps=${TAU2_MAX_STEPS} timeout=${TAU2_TRAJECTORY_TIMEOUT} rho=${PRIVILEGED_INFO_RATIO} OOM_SAFE=${TAU2_OOM_SAFE} gpu_mem=${TAU2_GPU_MEMORY_UTIL} max_num_seqs=${TAU2_MAX_NUM_SEQS} ppo_mini_batch=${TAU2_PPO_MINI_BATCH} resume=${TAU2_RESUME_MODE} save_freq=${TAU2_SAVE_FREQ} ckpt_keep=${TAU2_MAX_CKPT_KEEP}"

"${PYTHON}" -m examples.tau2bench.train_tau2_agent \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=8 \
    data.val_batch_size=16 \
    data.max_prompt_length="${TAU2_MAX_PROMPT}" \
    data.max_response_length="${TAU2_MAX_RESPONSE}" \
    actor_rollout_ref.model.path="${ACTOR_MODEL_PATH}" \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum \
    actor_rollout_ref.actor.ppo_mini_batch_size="${TAU2_PPO_MINI_BATCH}" \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${TAU2_MAX_SEQ_LEN}" \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.kl_loss_coef=0.003 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode="async" \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${TAU2_GPU_MEMORY_UTIL}" \
    actor_rollout_ref.rollout.max_model_len="${TAU2_MAX_SEQ_LEN}" \
    actor_rollout_ref.rollout.max_num_batched_tokens="${TAU2_MAX_SEQ_LEN}" \
    actor_rollout_ref.rollout.max_num_seqs="${TAU2_MAX_NUM_SEQS}" \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${TAU2_MAX_SEQ_LEN}" \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${TAU2_MAX_SEQ_LEN}" \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    rllm.mask_truncated_samples=True \
    rllm.agent.trajectory_timeout="${TAU2_TRAJECTORY_TIMEOUT:-1800}" \
    rllm.agent.overlong_filter=True \
    trainer.critic_warmup=0 \
    trainer.logger=['console','swanlab'] \
    trainer.project_name="${TRAINER_PROJECT_NAME}" \
    trainer.experiment_name="${TRAINER_EXPERIMENT_NAME}" \
    trainer.default_local_dir="${RLLM_ARTIFACT_ROOT}/checkpoints/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}" \
    trainer.episode_log_dir="${RLLM_ARTIFACT_ROOT}/logs/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}" \
    hydra.run.dir="${RLLM_ARTIFACT_ROOT}/hydra/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}_${HYDRA_RUN_TS}" \
    rllm.sdk.store.path="${RLLM_ARTIFACT_ROOT}/sdk/traces.db" \
    trainer.val_before_train=True \
    trainer.resume_mode="${TAU2_RESUME_MODE}" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq="${TAU2_SAVE_FREQ}" \
    trainer.max_actor_ckpt_to_keep="${TAU2_MAX_CKPT_KEEP}" \
    trainer.test_freq=10 \
    trainer.default_hdfs_dir=null \
    rllm.rejection_sample.enable=True \
    rllm.rejection_sample.multiplier=1 \
    rllm.rejection_sample.fallback_when_all_filtered=True \
    rllm.agent.max_steps="${TAU2_MAX_STEPS}" \
    +rllm.agent.engine_args.privileged_info_ratio="${PRIVILEGED_INFO_RATIO}" \
    rllm.stepwise_advantage.enable=False \
    rllm.disable_thinking=True \
    +rllm.agent.agent_args.max_steps="${TAU2_MAX_STEPS}" \
    +rllm.agent.agent_args.use_accumulate_thinking=True \
    +rllm.env.env_args.max_steps="${TAU2_MAX_STEPS}" \
    +rllm.env.env_args.tau2_reward_mode=binary \
    +rllm.env.env_args.user_sim_llm=openai/gpt-4o-mini \
    +rllm.env.env_args.force_non_solo="$([ "${TAU2_FORCE_NON_SOLO}" = "1" ] && echo True || echo False)" \
    trainer.total_epochs=15 \
    "$@"

# ============================================================
# Post-training official evaluation (默认跳过；论文对比用训练 val 即可)
# 需要 leaderboard 评测时：RUN_EVAL=1 bash exp/train_tau2_agent.sh
#
# 1. Merge FSDP checkpoint → HuggingFace format
# 2. Run eval: base split × 4 trials × gpt-4.1 user sim
# 3. Log results to SwanLab cloud
# ============================================================
if [ "${SKIP_EVAL:-1}" != "1" ]; then
    CKPT_BASE="${RLLM_ARTIFACT_ROOT}/checkpoints/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}"
    # Find the latest global_step checkpoint
    LATEST_STEP_DIR=$(ls -d "${CKPT_BASE}"/global_step_* 2>/dev/null | sort -t_ -k3 -n | tail -1)

    if [ -z "${LATEST_STEP_DIR}" ]; then
        echo "[eval] No checkpoint found in ${CKPT_BASE}, skipping eval."
    else
        ACTOR_CKPT="${LATEST_STEP_DIR}/actor"
        MERGED_DIR="${LATEST_STEP_DIR}/actor_merged_hf"
        STEP_NAME=$(basename "${LATEST_STEP_DIR}")
        echo "[eval] Found checkpoint: ${STEP_NAME}"

        # Step 1: Merge FSDP shards → HuggingFace model
        if [ -d "${MERGED_DIR}" ] && [ -f "${MERGED_DIR}/config.json" ]; then
            echo "[eval] Merged HF model already exists at ${MERGED_DIR}, skip merge."
        else
            echo "[eval] Merging FSDP checkpoint → ${MERGED_DIR} ..."
            "${PYTHON}" -m verl.model_merger merge \
                --backend fsdp \
                --local_dir "${ACTOR_CKPT}" \
                --target_dir "${MERGED_DIR}"
            echo "[eval] Merge done."
        fi

        # Step 2: Run official evaluation (single GPU)
        echo "[eval] Running official eval: base × 4 trials × gpt-4.1 user sim ..."
        CUDA_VISIBLE_DEVICES="0" \
        "${PYTHON}" -m examples.tau2bench.eval_tau2_official \
            --model-path "${MERGED_DIR}" \
            --domain "${TAU2_DOMAIN}" \
            --task-split base \
            --num-trials 4 \
            --max-steps 100 \
            --user-sim-llm gpt-4.1 \
            --disable-thinking \
            --tensor-parallel-size 1 \
            --swanlab-project "${TRAINER_PROJECT_NAME}" \
            --swanlab-experiment "${TRAINER_EXPERIMENT_NAME}-eval-${STEP_NAME}" \
            --output-file "${RLLM_ARTIFACT_ROOT}/logs/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}/eval_official_${STEP_NAME}.json"
        echo "[eval] Done."
    fi
fi
