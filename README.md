# TRACE · Trajectory Shaping via In-Context Self-Guidance

**One More Step Makes a Difference: Trajectory Shaping via In-Context Self-Guidance for LLM Reinforcement Learning** · AAAI-27

Dongmin Li<sup>*</sup>, Hao Ma<sup>*</sup>, Weihao Zhang, Jinyuan Feng, Jingjing Huang, Zhiqiang Pu, Tenghai Qiu, Feimo Li, and Xiwen Ma.

<sup>*</sup> Dongmin Li and Hao Ma contributed equally and share first authorship.

## How TRACE works

When every rollout for a task fails with the same reward, GRPO has no relative advantage signal for that group. TRACE gives the policy a chance to reconsider its next move while collecting training trajectories.

![Figure 1. TRACE drafts and refines actions in a multi-turn rollout. The right panel summarizes results on FrozenLake, BFCL v4, and τ²-bench.](assets/figure-1.png)

At the start of each training trajectory, TRACE enables guidance with probability ρ (0.4 in the main experiments). On a guided trajectory, the policy drafts a candidate at each step, reads that draft alongside the current context, and generates the action to execute. GRPO uses the trajectory reward to optimize the executed action tokens. At evaluation, the policy generates each action in a single pass. The sampling decision is in the [rollout engine](rllm/engine/agent_execution_engine.py).

## Main results

Final validation success rates from the paper. FrozenLake scores are means over five independent runs per method. BFCL v4 and τ²-bench report the final raw score from one run per setting. Gains are absolute percentage points.

| Benchmark | Task | GRPO | TRACE + GRPO | Gain |
| --- | --- | ---: | ---: | ---: |
| FrozenLake | Grid navigation | 57.8% | 70.6% | +12.8 |
| BFCL v4 | Missing Function | 45.0% | 52.5% | +7.5 |
| BFCL v4 | Missing Parameter | 40.0% | 52.5% | +12.5 |
| BFCL v4 | Long Context | 45.0% | 52.5% | +7.5 |
| BFCL v4 | Base | 42.5% | 52.5% | +10.0 |
| τ²-bench | Retail | 35.0% | 50.0% | +15.0 |
| τ²-bench | Telecom | 30.0% | 42.5% | +12.5 |
| τ²-bench | Airline | 15.0% | 30.0% | +15.0 |

**Does the extra drafting time pay off?** After one hour of FrozenLake training, TRACE reached **67.4%** versus **58.2%** for GRPO. Each run contributes its last evaluation within the time budget. Both scores are means over five runs.

![FrozenLake validation score and actor KL loss versus elapsed training time for TRACE, GRPO, and CoT + GRPO. Shading shows one standard error across five seeds.](assets/frozenlake-wall-clock.png)

## Run the training examples

Use Python 3.10 or 3.11 and CUDA GPUs. From the unpacked `trace_code/` directory, install the [dependencies](requirements.txt) and choose a writable output directory.

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RLLM_ARTIFACT_ROOT="$PWD/runs"
```

The training scripts use the following defaults.

| Setting | FrozenLake | BFCL v4 | τ²-bench |
| --- | ---: | ---: | ---: |
| Trajectories per group | 4 | 4 | 8 |
| Learning rate | 7e-7 | 1e-6 | 1e-6 |
| Maximum response tokens | 10240 | 12288 | 4096 |

### FrozenLake · Qwen3-0.6B · 4 GPUs

Generate the maps once so both runs use the same registered splits. Set the model path to a local Qwen3-0.6B checkpoint.

```bash
python examples/frozenlake/prepare_frozenlake_data.py
model=/path/to/Qwen3-0.6B
for rho in 0.4 0.0; do
  CUDA_VISIBLE_DEVICES=0,1,2,3 ACTOR_MODEL_PATH="$model" \
    TRAINER_EXPERIMENT_NAME="frozenlake-rho-$rho" PRIVILEGED_INFO_RATIO="$rho" \
    bash examples/frozenlake/exp/train_frozenlake_agent.sh
done
```

The first run uses TRACE and the second uses the direct-action GRPO baseline.

### BFCL v4 · Qwen3-8B · 8 GPUs

Point `BFCL_DATA_DIR` at the public BFCL v4 data. The launcher prepares the Missing Parameter split by default, using the first 160 tasks for training and the next 40 for validation. Set `BFCL_TRAIN_CATEGORY` and `BFCL_VAL_CATEGORY` to select another category.

```bash
export BFCL_DATA_DIR=/path/to/bfcl/v4
for rho in 0.4 0.0; do
  ACTOR_MODEL_PATH=/path/to/Qwen3-8B \
    TRAINER_EXPERIMENT_NAME="bfcl-miss-param-rho-$rho" PRIVILEGED_INFO_RATIO="$rho" \
    bash examples/bfcl/exp/train_bfcl_agent.sh
done
```

### τ²-bench · Qwen3-8B · 8 GPUs

Install the public τ²-bench release from a local checkout. The example uses the Airline domain and a GPT-4o-mini user simulator. Supply `OPENAI_API_KEY` in the environment and set `OPENAI_API_BASE` if using a custom endpoint. The launcher prepares the selected domain.

```bash
python -m pip install -e /path/to/tau2-bench
domain=airline  # airline, retail, or telecom
for rho in 0.4 0.0; do
  SKIP_SHM_PREHEAT=1 ACTOR_MODEL_PATH=/path/to/Qwen3-8B \
    TAU2_DOMAIN="$domain" PRIVILEGED_INFO_RATIO="$rho" \
    TRAINER_EXPERIMENT_NAME="tau2-$domain-rho-$rho" TAU2_RESUME_MODE=disable \
    bash examples/tau2bench/exp/train_tau2_agent.sh
done
```

This example reads the model directly. To use shared-memory caching instead, set `SKIP_SHM_PREHEAT=0`, point `ACTOR_MODEL_PATH_SRC` at the original checkpoint, and set `ACTOR_MODEL_PATH` to a dedicated disposable cache directory. The launcher can delete and rebuild that cache. Use separate experiment names for TRACE and GRPO so their checkpoints stay separate.

### Outputs

Training writes checkpoints, episode logs, and Hydra runs under `RLLM_ARTIFACT_ROOT`. The figures and scores above come from the paper. The package includes the training code, example launchers, and README figures. Raw run logs and trained checkpoints are not included.

## License and credits

TRACE code is released under the [Apache License 2.0](LICENSE). For upstream components, including the BFCL simulator and function descriptions, see [third-party notices](THIRD_PARTY_NOTICES.md).
