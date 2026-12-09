# TRACE · 通过上下文自引导塑造训练轨迹

**多走一步，效果不同：通过上下文自引导塑造大语言模型强化学习中的轨迹** · AAAI-27

Dongmin Li<sup>*</sup>、Hao Ma<sup>*</sup>、Weihao Zhang、Jinyuan Feng、Jingjing Huang、Zhiqiang Pu、Tenghai Qiu、Feimo Li、Xiwen Ma。

<sup>*</sup> Dongmin Li 和 Hao Ma 为共同第一作者。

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

**把起草动作的时间也算进去，TRACE 还有优势吗？** 在 FrozenLake 上，两种方法都训练一小时，TRACE 的平均验证成功率为 **67.4%**，GRPO 为 **58.2%**。每次运行取一小时内最后一次验证的分数，再对五次运行取平均。

![FrozenLake 上 TRACE、GRPO 和 CoT + GRPO 的验证分数及策略模型 KL 损失随实际训练时间的变化。阴影表示五个随机种子下均值的正负一个标准误。](assets/frozenlake-wall-clock.png)

## 运行训练示例

使用 Python 3.10 或 3.11，以及支持 CUDA 的 GPU。进入解压后的 `trace_code/` 目录，安装[依赖](requirements.txt)，并指定可写的输出目录。

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RLLM_ARTIFACT_ROOT="$PWD/runs"
```

训练脚本的默认设置如下。

| 设置 | FrozenLake | BFCL v4 | τ²-bench |
| --- | ---: | ---: | ---: |
| 每组轨迹数 | 4 | 4 | 8 |
| 学习率 | 7e-7 | 1e-6 | 1e-6 |
| 最大响应长度（token） | 10240 | 12288 | 4096 |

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

这个示例直接从模型目录读取权重。如需使用共享内存缓存，请设置 `SKIP_SHM_PREHEAT=0`，将 `ACTOR_MODEL_PATH_SRC` 指向原始模型检查点，并将 `ACTOR_MODEL_PATH` 指向专门用于缓存、可以删除的目录。启动脚本可能会删除并重建这个缓存目录。请为 TRACE 和 GRPO 设置不同的实验名称，以便分别保存检查点。

### 输出文件

训练生成的模型检查点、每条轨迹的日志和 Hydra 运行记录都保存在 `RLLM_ARTIFACT_ROOT` 下。上面的图和分数来自论文。代码包包含训练代码、示例启动脚本和 README 插图，不含原始运行日志或训练后的模型检查点。

## 许可证与致谢

TRACE 代码采用 [Apache License 2.0](LICENSE)。rLLM、BFCL 模拟器和函数描述等上游组件的来源、许可证和署名见[第三方声明](THIRD_PARTY_NOTICES.md)。
