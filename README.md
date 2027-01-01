# TRACE · Trajectory Shaping via In-Context Self-Guidance

**One More Step Makes a Difference: Trajectory Shaping via In-Context Self-Guidance for LLM Reinforcement Learning** · AAAI-27

Dongmin Li<sup>&#42;</sup>, Hao Ma<sup>&#42;</sup>, Weihao Zhang, Jinyuan Feng<sup>†</sup>, Jingjing Huang, Zhiqiang Pu<sup>‡</sup>, Tenghai Qiu, Feimo Li, and Xiwen Ma.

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

![Actor KL loss (top) and mean training episode score (bottom) versus training step for TRACE + GRPO and GRPO.](assets/frozenlake-training-curves.png)

**Figure 2. FrozenLake training curves across five runs per method.** Mean episode scores track closely over the first 40 steps. Around step 50, TRACE begins to pull ahead. Its actor KL is also lower through the middle of training.

**Does the extra drafting time pay off?** After one hour of FrozenLake training, TRACE reached **67.4%** versus **58.2%** for GRPO. Each run contributes its last evaluation within the time budget. Both scores are means over five runs.

<details>
<summary>Show the equal-time comparison</summary>

![FrozenLake validation score and actor KL loss versus elapsed training time for TRACE, GRPO, and CoT + GRPO. Shading shows one standard error across five seeds.](assets/frozenlake-wall-clock.png)

</details>

## Training dynamics on FrozenLake

### Which rollouts give GRPO a learning signal?

GRPO subtracts the group mean reward from each trajectory's reward and normalizes by the within-group standard deviation. Here, a successful trajectory receives a reward of 1 and a failed trajectory receives 0. If every rollout on a map fails, each reward equals the group mean, so every advantage is zero. The same holds when every rollout succeeds. A group needs both outcomes for the successful trajectories to receive positive advantages and the failed ones to receive negative advantages.

TRACE changes which trajectories the policy samples. Near training step 150 in the run shown in Figure 7, every rollout failed on about **40%** of maps under GRPO and **25%** under TRACE. TRACE also produced more partially solved groups. In those groups, GRPO can compare trajectories that reached the goal with others that fell short on the same map.

![Figure 7. Fractions of fully solved, partially solved, and fully failed groups and the fraction of rollouts with nonzero reward over the first 150 FrozenLake steps.](assets/frozenlake-rollout-groups.png)

### How much reward does each policy earn at a comparable KL?

Figure 8(a) plots mean training episode score against actor KL. Here KL measures how far the action policy moves from the reference policy on the contexts each method samples. At **KL ≈ 8**, TRACE + GRPO scored above **0.5**, GRPO about **0.4**, and CoT + GRPO just over **0.2**. CoT + GRPO also reached 0.5, but at a substantially larger divergence from the reference policy.

![Figure 8. Actor KL versus mean episode score (left) and policy entropy during training (right). Curves show means over five seeds, with shading for one standard error on either side.](assets/frozenlake-kl.png)

## Run the training examples

Use Python 3.10 or 3.11 and CUDA GPUs. From the unpacked `trace_code/` directory, install the [dependencies](requirements.txt) and choose a writable output directory.

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RLLM_ARTIFACT_ROOT="$PWD/runs"
```

The defaults for new runs follow [Table S1 of arXiv v2](https://arxiv.org/pdf/2612.14890v2#page=9). Set `PRIVILEGED_INFO_RATIO=0.0` for the GRPO baseline. The [previous launchers](https://github.com/Andyldm/trace-grpo/tree/9744cbfd439fab0153fed71a8f99eafe31d0f496/examples) used different defaults, including four trajectories per BFCL group.

| Setting | FrozenLake | BFCL v4 | τ²-bench |
| --- | ---: | ---: | ---: |
| Model | Qwen3-0.6B | Qwen3-8B | Qwen3-8B |
| TRACE guidance ratio (ρ) | 0.4 | 0.4 | 0.4 |
| Actor KL coefficient (β) | 0.001 | 0.001 | 0.001 |
| Clip range (ε) | 0.2 | 0.2 | 0.2 |
| Learning rate | 7e-7 | 1e-6 | 1e-6 |
| Trajectories per group (G) | 4 | 8 | 8 |
| Maximum response tokens | 10240 | 12288 | 12288 |
| Maximum turns per episode | 10 | 30 | 30 |
| Maximum PPO tokens per GPU | 16384 | 20480 | 20480 |

| Benchmark | Training | Validation | Split Protocol |
|---|---:|---:|---|
| FrozenLake | 10,000 | 100 | Procedurally generated |
| BFCL v4 | 160 | 40 | Custom split per subset |
| τ²-Bench Retail | 74 | 40 | Official train/test split |
| τ²-Bench Telecom | 74 | 40 | Official train/test split |
| τ²-Bench Airline | 30 | 20 | Official train/test split |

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

All three domains default to 8192 prompt tokens and 12288 response tokens. If you change `TAU2_MAX_PROMPT` or `TAU2_MAX_RESPONSE`, the PPO token budget per GPU changes to their sum.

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

## License and credits

TRACE code is released under the [Apache License 2.0](LICENSE). For upstream components, including the BFCL simulator and function descriptions, see [third-party notices](THIRD_PARTY_NOTICES.md).
