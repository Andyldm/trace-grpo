# TRACE · 通过上下文自引导塑造训练轨迹

**一步之差：通过上下文自引导塑造大语言模型强化学习中的轨迹** · AAAI-27

Dongmin Li<sup>&#42;</sup>、Hao Ma<sup>&#42;</sup>、Weihao Zhang、Jinyuan Feng<sup>†</sup>、Jingjing Huang、Zhiqiang Pu<sup>‡</sup>、Tenghai Qiu、Feimo Li、Xiwen Ma。

## TRACE 的工作原理

如果同一任务的一组采样轨迹全部失败，而且获得相同的奖励，GRPO 为组内每条轨迹计算出的相对优势就都是零。TRACE 在采集训练轨迹时，让策略有机会在执行下一步动作前重新考虑自己的选择。

![图 1：TRACE 在多轮交互中起草并修订动作。右侧汇总了 FrozenLake、BFCL v4 和 τ²-bench 的实验结果。](assets/figure-1.png)

每条训练轨迹开始时，TRACE 以概率 ρ 开启引导，主实验取 ρ = 0.4。一旦开启，策略在这条轨迹的每一步都会先起草一个候选动作，再结合草稿和当前上下文生成实际执行的动作。GRPO 根据整条轨迹的奖励，仅对实际执行动作的 token 进行优化。评估时，策略每一步只生成一次，直接执行该动作。抽样逻辑见[轨迹采样引擎](rllm/engine/agent_execution_engine.py)。

## 主要结果

下表列出论文报告的最终验证成功率。FrozenLake 的结果是每种方法独立运行五次的平均值。BFCL v4 和 τ²-bench 的每种设置各运行一次，表中取最后一次验证的原始分数。提升幅度以百分点计。

| 基准 | 任务 | GRPO | TRACE + GRPO | 提升（百分点） |
| --- | --- | ---: | ---: | ---: |
| FrozenLake | 网格导航 | 57.8% | 70.6% | +12.8 |
| BFCL v4 | 缺少函数 | 45.0% | 52.5% | +7.5 |
| BFCL v4 | 缺少参数 | 40.0% | 52.5% | +12.5 |
| BFCL v4 | 长上下文 | 45.0% | 52.5% | +7.5 |
| BFCL v4 | 基础任务 | 42.5% | 52.5% | +10.0 |
| τ²-bench | 零售 | 35.0% | 50.0% | +15.0 |
| τ²-bench | 电信 | 30.0% | 42.5% | +12.5 |
| τ²-bench | 航空 | 15.0% | 30.0% | +15.0 |

![上图为 actor KL 损失，下图为训练中的平均回合得分，横轴均为训练步数。](assets/frozenlake-training-curves.png)

**图 2　FrozenLake 训练曲线，每种方法独立运行五次。** 前 40 步，两种方法的平均回合得分接近。约从第 50 步起，TRACE 的得分逐渐拉开差距。训练中段，TRACE 的 actor KL 也低于 GRPO。

**把起草动作的时间也算进去，TRACE 还有优势吗？** 在 FrozenLake 上，两种方法都训练一小时，TRACE 的平均验证成功率为 **67.4%**，GRPO 为 **58.2%**。每次运行取一小时内最后一次验证的分数，再对五次运行取平均。

<details>
<summary>展开相同训练时间下的对比图</summary>

![FrozenLake 上 TRACE、GRPO 和 CoT + GRPO 的验证分数及策略模型 KL 损失随实际训练时间的变化。阴影表示五个随机种子下均值的正负一个标准误。](assets/frozenlake-wall-clock.png)

</details>

## FrozenLake 上的训练机制分析

### 哪些轨迹能给 GRPO 提供学习信号？

GRPO 把每条轨迹的奖励减去同组平均奖励，再按组内标准差归一化。这里采用二值奖励，成功得 1 分，失败得 0 分。如果同一张地图上采样的轨迹全部失败，每条轨迹的奖励和组均值都是 0，算出的优势也都是 0。全部成功时同理。只有一组里既有成功也有失败，成功轨迹才会得到正优势，失败轨迹才会得到负优势。

TRACE 改变的是采到哪些轨迹。在论文图 7 展示的这次运行中，第 150 个训练步附近，GRPO 约有 **40%** 的地图采到的轨迹全部失败，TRACE 约为 **25%**。上方两幅图的橙色区域显示，TRACE 采到的「部分成功」组也更多。这些组让 GRPO 能在同一张地图上比较走通和没走通的轨迹。

![论文图 7。FrozenLake 前 150 个训练步中，全成功、部分成功和全失败组所占的比例，以及非零奖励轨迹的比例。](assets/frozenlake-rollout-groups.png)

### 在相近的 KL 散度下，策略能拿到多少奖励？

图 8(a) 把训练中的平均回合得分和 actor KL 放在一起看。这里的 KL 衡量当前策略在各自采样的上下文中生成动作时偏离参考策略的程度。沿横轴找到 **KL ≈ 8**，TRACE + GRPO 的平均回合得分已超过 **0.5**，GRPO 约为 **0.4**，先写思维链再行动的 CoT + GRPO 略高于 **0.2**。CoT + GRPO 也能达到 0.5，但达到这一分数时，策略已偏离参考策略更远。

![论文图 8。左图为 actor KL 与平均回合得分，右图为训练中的策略熵。曲线是五个随机种子的均值，阴影为正负一个标准误。](assets/frozenlake-kl.png)

## 运行训练示例

使用 Python 3.10 或 3.11，以及支持 CUDA 的 GPU。进入解压后的 `trace_code/` 目录，安装[依赖](requirements.txt)，并指定可写的输出目录。

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RLLM_ARTIFACT_ROOT="$PWD/runs"
```

新训练任务的默认设置与 [arXiv v2 附录表 S1](https://arxiv.org/pdf/2612.14890v2#page=9) 一致。运行 GRPO 基线时，将 `PRIVILEGED_INFO_RATIO` 设为 `0.0`。[旧版启动脚本](https://github.com/Andyldm/trace-grpo/tree/9744cbfd439fab0153fed71a8f99eafe31d0f496/examples) 的部分默认值有所不同，其中 BFCL 每组采样 4 条轨迹。

| 设置 | FrozenLake | BFCL v4 | τ²-bench |
| --- | ---: | ---: | ---: |
| 模型 | Qwen3-0.6B | Qwen3-8B | Qwen3-8B |
| TRACE 引导比例（ρ） | 0.4 | 0.4 | 0.4 |
| Actor KL 系数（β） | 0.001 | 0.001 | 0.001 |
| 裁剪范围（ε） | 0.2 | 0.2 | 0.2 |
| 学习率 | 7e-7 | 1e-6 | 1e-6 |
| 每组轨迹数（G） | 4 | 8 | 8 |
| 最大响应长度（token） | 10240 | 12288 | 12288 |
| 每条轨迹最大交互轮数 | 10 | 30 | 30 |
| 每张 GPU 的 PPO token 上限 | 16384 | 20480 | 20480 |

| 基准 | 训练集 | 验证集 | 划分方式 |
|---|---:|---:|---|
| FrozenLake | 10,000 | 100 | 程序生成 |
| BFCL v4 | 160 | 40 | 各子集分别自定义划分 |
| τ²-Bench Retail | 74 | 40 | 官方训练集和测试集划分 |
| τ²-Bench Telecom | 74 | 40 | 官方训练集和测试集划分 |
| τ²-Bench Airline | 30 | 20 | 官方训练集和测试集划分 |

### FrozenLake · Qwen3-0.6B · 4 张 GPU

地图只需生成一次，这样两组实验就会使用同一份已注册的训练集和测试集。将模型路径设为本地 Qwen3-0.6B 检查点所在的目录。

```bash
python examples/frozenlake/prepare_frozenlake_data.py
model=/path/to/Qwen3-0.6B
for rho in 0.4 0.0; do
  CUDA_VISIBLE_DEVICES=0,1,2,3 ACTOR_MODEL_PATH="$model" \
    TRAINER_EXPERIMENT_NAME="frozenlake-rho-$rho" PRIVILEGED_INFO_RATIO="$rho" \
    bash examples/frozenlake/exp/train_frozenlake_agent.sh
done
```

第一次运行使用 TRACE，第二次运行使用直接生成动作的 GRPO 基线。

### BFCL v4 · Qwen3-8B · 8 张 GPU

将 `BFCL_DATA_DIR` 指向公开的 BFCL v4 数据目录。启动脚本默认准备 Missing Parameter（缺少参数）子集，取前 160 个任务用于训练，接下来的 40 个用于验证。可以通过 `BFCL_TRAIN_CATEGORY` 和 `BFCL_VAL_CATEGORY` 选择其他类别。

```bash
export BFCL_DATA_DIR=/path/to/bfcl/v4
for rho in 0.4 0.0; do
  ACTOR_MODEL_PATH=/path/to/Qwen3-8B \
    TRAINER_EXPERIMENT_NAME="bfcl-miss-param-rho-$rho" PRIVILEGED_INFO_RATIO="$rho" \
    bash examples/bfcl/exp/train_bfcl_agent.sh
done
```

### τ²-bench · Qwen3-8B · 8 张 GPU

三个领域默认使用 8192 个提示 token 和 12288 个响应 token。调整 `TAU2_MAX_PROMPT` 或 `TAU2_MAX_RESPONSE` 时，每张 GPU 的 PPO token 上限随之变为两者之和。

从本地源码目录安装公开发布的 τ²-bench。示例使用航空领域任务，由 GPT-4o-mini 模拟用户。在环境变量中设置 `OPENAI_API_KEY`；如使用自定义 API 端点，还需设置 `OPENAI_API_BASE`。启动脚本会准备所选领域的数据。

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

## 许可证与致谢

TRACE 代码采用 [Apache License 2.0](LICENSE)。rLLM、BFCL 模拟器和函数描述等上游组件的来源、许可证和署名见[第三方声明](THIRD_PARTY_NOTICES.md)。
