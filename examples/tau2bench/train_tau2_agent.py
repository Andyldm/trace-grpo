"""
PPO training entry point for the tau2-bench agent.

Usage (see exp/train_tau2_agent.sh for the full launch command):

    python examples/tau2bench/train_tau2_agent.py \
        actor_rollout_ref.model.path=<model_path> \
        ...

Before running, register the datasets:

    python examples/tau2bench/prepare_tau2_data.py \
        --solo-only          # optional: only keep tasks with a ticket

Both scripts must use the same Python interpreter.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make tau2 importable if not installed via pip
_tau2_bench_src = Path(__file__).parents[1] / "tau2-bench-main" / "src"
if _tau2_bench_src.exists() and str(_tau2_bench_src) not in sys.path:
    sys.path.insert(0, str(_tau2_bench_src))

import hydra  # noqa: E402

from rllm.agents.tau2_agent import Tau2Agent  # noqa: E402
from rllm.data import DatasetRegistry  # noqa: E402
from rllm.environments.tau2.tau2_env import Tau2Env  # noqa: E402
from rllm.trainer.agent_trainer import AgentTrainer  # noqa: E402


def _require_tau2_datasets(dataset_name: str = "tau2bench"):
    """
    Verify that both train and test splits are registered.  Raises RuntimeError
    with a helpful message if they are missing.
    """
    train_dataset = DatasetRegistry.load_dataset(dataset_name, "train")
    val_dataset = DatasetRegistry.load_dataset(dataset_name, "test")

    if train_dataset is None or val_dataset is None:
        reg_file = DatasetRegistry._REGISTRY_FILE
        known = DatasetRegistry.get_dataset_names()
        splits = DatasetRegistry.get_dataset_splits(dataset_name) if dataset_name in known else []
        raise RuntimeError(
            f"未在 DatasetRegistry 找到 '{dataset_name}' 的 train/test 数据。\n"
            "请先在与训练相同的 Python 环境下运行：\n"
            "  python examples/tau2bench/prepare_tau2_data.py\n"
            f"Registry 文件: {reg_file}\n"
            f"已注册数据集: {known}\n"
            f"'{dataset_name}' 已有 split: {splits}\n"
            "No tau2bench train/test in DatasetRegistry. "
            "Run prepare_tau2_data.py with the same interpreter as training."
        )

    train_verl = train_dataset.get_verl_data_path()
    val_verl = val_dataset.get_verl_data_path()
    if not train_verl or not val_verl:
        raise RuntimeError(
            "缺少 verl 用 parquet（*_verl.parquet）。请重新运行 prepare_tau2_data.py。\n"
            f"train_verl={train_verl!r}, val_verl={val_verl!r}"
        )

    return train_dataset, val_dataset


@hydra.main(
    config_path="pkg://rllm.trainer.config",
    config_name="agent_ppo_trainer",
    version_base=None,
)
def main(config):
    dataset_name = config.get("tau2bench", {}).get("dataset_name", "tau2bench") if hasattr(config, "get") else "tau2bench"
    train_dataset, val_dataset = _require_tau2_datasets(dataset_name)

    trainer = AgentTrainer(
        agent_class=Tau2Agent,
        env_class=Tau2Env,
        config=config,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()
