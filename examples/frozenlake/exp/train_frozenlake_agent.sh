# Adapted by the TRACE authors from the rLLM FrozenLake training launcher.
set -x

# Locate package root (examples/frozenlake/exp -> ../../..)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
RLLM_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd -P)"
cd "${RLLM_REPO_ROOT}" || exit 1
export PYTHONPATH="${RLLM_REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"


#  checkpoint / 本地日志 / SwanLab / Hydra 等默认写入 /data/rllm（可用 RLLM_ARTIFACT_ROOT 覆盖）
RLLM_ARTIFACT_ROOT="${RLLM_ARTIFACT_ROOT:-/data/rllm}"
TRAINER_PROJECT_NAME="${TRAINER_PROJECT_NAME:-rllm-agent}"
TRAINER_EXPERIMENT_NAME="${TRAINER_EXPERIMENT_NAME:-info-frozenlake-agent-Qwen-Qwen3-0.6B-0423}"
PRIVILEGED_INFO_RATIO="${PRIVILEGED_INFO_RATIO:-0.4}"
ACTOR_MODEL_PATH="${ACTOR_MODEL_PATH:-/data/hf_hub/models/Qwen-Qwen3-0.6B}"
PRIVILEGED_LOSS_MASK="${PRIVILEGED_LOSS_MASK:-False}"
RLLM_DISABLE_THINKING="${RLLM_DISABLE_THINKING:-True}"
USE_DELIBERATION_PROMPT="${USE_DELIBERATION_PROMPT:-False}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_SEED="${DATA_SEED:-null}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-4}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.35}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-6144}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-10240}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-16384}"
ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-null}"
ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}"
HYDRA_RUN_TS="$(date +%Y%m%d_%H%M%S)"

# Avoid flash-attn binary on older glibc hosts.
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
# vLLM v1 使用 CuMem 内存池时与 expandable_segments:True 不兼容（会 AssertionError）
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_ITERATION_TIMEOUT_S=100000000000
# 与主脚本一致：已设 SWANLAB_API_KEY 时默认走云端；否则本地 swanlog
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
    "${RLLM_ARTIFACT_ROOT}/checkpoints/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}" \
    "${RLLM_ARTIFACT_ROOT}/logs/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}" \
    "${RLLM_ARTIFACT_ROOT}/hydra/${TRAINER_PROJECT_NAME}" \
    "${RLLM_ARTIFACT_ROOT}/sdk"

# 与 trainer.n_gpus_per_node 一致；允许外部指定空闲 GPU。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

# verl：ppo_max_token_len_per_gpu >= max_prompt_length + max_response_length；此处对齐为 16384 以降低 update_actor backward 显存
# env_args.max_steps 仅用于生成地图，每条轨迹的交互轮数由 agent.max_steps 限制为 10。

"${PYTHON_BIN}" -m examples.frozenlake.train_frozenlake_agent \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=64 \
    data.val_batch_size=128 \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    data.max_response_length="${MAX_RESPONSE_LENGTH}" \
    data.seed="${DATA_SEED}" \
    actor_rollout_ref.model.path="${ACTOR_MODEL_PATH}" \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.actor.optim.lr=7e-7 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode="async" \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION}" \
    actor_rollout_ref.rollout.max_model_len="${ROLLOUT_MAX_MODEL_LEN}" \
    actor_rollout_ref.rollout.max_num_batched_tokens="${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.8 \
    actor_rollout_ref.rollout.val_kwargs.top_k=20 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    rllm.mask_truncated_samples=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console','swanlab'] \
    trainer.project_name="${TRAINER_PROJECT_NAME}" \
    trainer.experiment_name="${TRAINER_EXPERIMENT_NAME}" \
    trainer.default_local_dir="${RLLM_ARTIFACT_ROOT}/checkpoints/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}" \
    trainer.episode_log_dir="${RLLM_ARTIFACT_ROOT}/logs/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}" \
    hydra.run.dir="${RLLM_ARTIFACT_ROOT}/hydra/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}_${HYDRA_RUN_TS}" \
    rllm.sdk.store.path="${RLLM_ARTIFACT_ROOT}/sdk/traces.db" \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node="${N_GPUS_PER_NODE}" \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=10 \
    trainer.default_hdfs_dir=null \
    rllm.rejection_sample.enable=False \
    rllm.rejection_sample.multiplier=1 \
    trainer.resume_mode=disable \
    +rllm.env.env_args.max_steps=8 \
    +rllm.env.env_args.is_slippery=False \
    rllm.agent.max_steps=10 \
    +rllm.agent.engine_args.privileged_info_ratio="${PRIVILEGED_INFO_RATIO}" \
    +rllm.agent.engine_args.privileged_loss_mask="${PRIVILEGED_LOSS_MASK}" \
    rllm.stepwise_advantage.enable=False \
    rllm.disable_thinking="${RLLM_DISABLE_THINKING}" \
    +rllm.agent.agent_args.max_steps=10 \
    +rllm.agent.agent_args.use_accumulate_history=True \
    +rllm.agent.agent_args.use_deliberation_prompt="${USE_DELIBERATION_PROMPT}" \
    trainer.total_epochs=1
