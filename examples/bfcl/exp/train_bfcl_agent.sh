#!/usr/bin/env bash
# ============================================================
# BFCL v4 多轮工具调用 Agent GRPO 训练脚本
#
# 算法：GRPO（algorithm.adv_estimator=grpo）
# TRACE info: privileged_info_ratio=0.4
#
# 模型：Qwen3-8B  /data/hf_hub/models/Qwen3-8B
# GPU：0–7（8 张卡），trainer.n_gpus_per_node=8
#
# 数据：BFCL v4 multi_turn_miss_param（缺参数 / miss parameter）
#   Train：前 160 题（索引 0–159）
#   Val  ：后 40 题（索引 160–199，与训练集不重叠）
#   改用其他类别：BFCL_TRAIN_CATEGORY / BFCL_VAL_CATEGORY（见 prepare 段默认值）
#
# 使用方式：
#   bash examples/bfcl/exp/train_bfcl_agent.sh
#   SKIP_PREPARE=1 bash examples/bfcl/exp/train_bfcl_agent.sh  # 已注册同一类别后可跳过
# ============================================================
set -x

# ---- artifact paths -------------------------------------------------------
RLLM_ARTIFACT_ROOT="${RLLM_ARTIFACT_ROOT:-/data/rllm}"
TRAINER_PROJECT_NAME="${TRAINER_PROJECT_NAME:-rllm-agent}"
HYDRA_RUN_TS="$(date +%Y%m%d_%H%M%S)"
TRAINER_EXPERIMENT_NAME="${TRAINER_EXPERIMENT_NAME:-info-bfcl-missparam-Qwen3-8B-${HYDRA_RUN_TS}}"
ACTOR_MODEL_PATH="${ACTOR_MODEL_PATH:-/data/hf_hub/models/Qwen3-8B}"

# Ray：session / spill 放 /data，避免占满根盘 /tmp
export RAY_TMPDIR="${RAY_TMPDIR:-${RLLM_ARTIFACT_ROOT}/ray_tmp}"
export RAY_spill_dir="${RAY_spill_dir:-${RLLM_ARTIFACT_ROOT}/ray_spill}"

# ---- env vars -------------------------------------------------------------
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_ITERATION_TIMEOUT_S=100000000000
export RLLM_VLLM_MAX_MODEL_LEN_SLACK=2048
export RLLM_VLLM_SEQ_BUDGET_HEADROOM="${RLLM_VLLM_SEQ_BUDGET_HEADROOM:-2048}"

if [ -n "${SWANLAB_API_KEY:-}" ]; then
    export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
else
    export SWANLAB_MODE="local"
fi
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${RLLM_ARTIFACT_ROOT}/swanlog}"
export VERL_FILE_LOGGER_ROOT="${VERL_FILE_LOGGER_ROOT:-${RLLM_ARTIFACT_ROOT}/verl_file_logs}"
export TENSORBOARD_DIR="${TENSORBOARD_DIR:-${RLLM_ARTIFACT_ROOT}/tensorboard/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}}"

mkdir -p \
    "${SWANLAB_LOG_DIR}" \
    "${VERL_FILE_LOGGER_ROOT}" \
    "${RAY_TMPDIR}" \
    "${RAY_spill_dir}" \
    "${RLLM_ARTIFACT_ROOT}/checkpoints/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}" \
    "${RLLM_ARTIFACT_ROOT}/logs/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}" \
    "${RLLM_ARTIFACT_ROOT}/hydra/${TRAINER_PROJECT_NAME}" \
    "${RLLM_ARTIFACT_ROOT}/sdk"

# ---- GPU 配置 -------------------------------------------------------------
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

PYTHON="${PYTHON:-python}"
PRIVILEGED_INFO_RATIO="${PRIVILEGED_INFO_RATIO:-0.4}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
RLLM_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd -P)"
cd "${RLLM_REPO_ROOT}" || exit 1
export PYTHONPATH="${RLLM_REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

# ---- 注册数据集（可 SKIP_PREPARE=1 跳过）---------------------------------
if [ "${SKIP_PREPARE:-0}" != "1" ]; then
    "${PYTHON}" examples/bfcl/prepare_bfcl_data.py \
        --data-dir "${BFCL_DATA_DIR:-/data/bfcl/v4}" \
        --train-categories "${BFCL_TRAIN_CATEGORY:-multi_turn_miss_param}" \
        --val-categories "${BFCL_VAL_CATEGORY:-multi_turn_miss_param}" \
        --train-max "${BFCL_TRAIN_MAX:-160}" \
        --val-max "${BFCL_VAL_MAX:-40}" \
        --val-offset "${BFCL_VAL_OFFSET:-160}"
fi

# ============================================================
# 超参说明（Qwen3-8B × 8×A6000-48GB）
# ============================================================
# 长度预算：
#   max_prompt_length=4096 / max_response_length=12288
#   rollout.max_model_len=32768 / ppo_max_token_len_per_gpu=20480
#   max_num_batched_tokens=32768
#
# 批次：
#   train_batch_size=16 × rollout.n=8 → 128 条轨迹/更新批次
#   ppo_mini_batch_size=2 / gen_batch_size=32 → 160/32=5 step/epoch × 15 epoch = 75 steps
#
# 奖励：bfcl_reward_mode=ratio
# 特权信息：privileged_info_ratio=0.4（noinfo 改为 0.0）
# ============================================================

"${PYTHON}" -m examples.bfcl.train_bfcl_agent \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=16 \
    data.val_batch_size=32 \
    data.max_prompt_length=4096 \
    data.max_response_length=12288 \
    actor_rollout_ref.model.path="${ACTOR_MODEL_PATH}" \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=20480 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode="async" \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.temperature=0.75 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
    actor_rollout_ref.rollout.max_model_len=32768 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.max_num_seqs=16 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    rllm.mask_truncated_samples=True \
    trainer.critic_warmup=0 \
    trainer.logger=['console','swanlab'] \
    trainer.project_name="${TRAINER_PROJECT_NAME}" \
    trainer.experiment_name="${TRAINER_EXPERIMENT_NAME}" \
    trainer.default_local_dir="${RLLM_ARTIFACT_ROOT}/checkpoints/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}" \
    trainer.episode_log_dir="${RLLM_ARTIFACT_ROOT}/logs/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}" \
    hydra.run.dir="${RLLM_ARTIFACT_ROOT}/hydra/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}_${HYDRA_RUN_TS}" \
    rllm.sdk.store.path="${RLLM_ARTIFACT_ROOT}/sdk/traces.db" \
    trainer.val_before_train=True \
    trainer.resume_mode=disable \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=5 \
    trainer.default_hdfs_dir=null \
    rllm.rejection_sample.enable=True \
    rllm.rejection_sample.multiplier=2 \
    rllm.rejection_sample.fallback_when_all_filtered=True \
    rllm.agent.max_steps=30 \
    +rllm.agent.engine_args.privileged_info_ratio="${PRIVILEGED_INFO_RATIO}" \
    rllm.stepwise_advantage.enable=False \
    rllm.disable_thinking=True \
    +rllm.agent.agent_args.max_steps=30 \
    +rllm.agent.agent_args.use_accumulate_thinking=True \
    +rllm.env.env_args.max_turns=30 \
    +rllm.env.env_args.max_steps_per_turn=20 \
    +rllm.env.env_args.bfcl_reward_mode=ratio \
    trainer.total_epochs=15 \
    "$@"
