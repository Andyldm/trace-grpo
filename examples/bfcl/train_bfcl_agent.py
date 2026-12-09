"""
PPO/GRPO training entry point for the BFCL v3 agent with privileged-info injection.

Usage (see exp/train_bfcl_agent.sh for the full launch command):

    python -m examples.bfcl.train_bfcl_agent \\
        actor_rollout_ref.model.path=<model_path> \\
        +rllm.agent.engine_args.privileged_info_ratio=0.4 \\
        ...

Before running, register the datasets:

    python examples/bfcl/prepare_bfcl_data.py

Both scripts must use the same Python interpreter.
"""

from __future__ import annotations

import hydra

from rllm.agents.bfcl_agent import BFCLAgent
from rllm.data import DatasetRegistry
from rllm.environments.bfcl.bfcl_env import BFCLEnv
from rllm.trainer.agent_trainer import AgentTrainer


def _require_bfcl_datasets(dataset_name: str = "bfcl"):
    """
    Verify that both train and test splits are registered in DatasetRegistry.
    Raises RuntimeError with actionable instructions if they are missing.
    """
    train_dataset = DatasetRegistry.load_dataset(dataset_name, "train")
    val_dataset = DatasetRegistry.load_dataset(dataset_name, "test")

    if train_dataset is None or val_dataset is None:
        reg_file = DatasetRegistry._REGISTRY_FILE
        known = DatasetRegistry.get_dataset_names()
        splits = (
            DatasetRegistry.get_dataset_splits(dataset_name)
            if dataset_name in known
            else []
        )
        raise RuntimeError(
            f"DatasetRegistry 中找不到 '{dataset_name}' 的 train/test 数据。\n"
            "请先在与训练相同的 Python 环境下运行：\n"
            "  python examples/bfcl/prepare_bfcl_data.py\n"
            f"Registry 文件: {reg_file}\n"
            f"已注册数据集: {known}\n"
            f"'{dataset_name}' 已有 split: {splits}\n\n"
            "Dataset registry missing.  Run prepare_bfcl_data.py first."
        )

    train_verl = train_dataset.get_verl_data_path()
    val_verl = val_dataset.get_verl_data_path()
    if not train_verl or not val_verl:
        raise RuntimeError(
            "缺少 verl 用 parquet（*_verl.parquet）。请重新运行 prepare_bfcl_data.py。\n"
            f"train_verl={train_verl!r}, val_verl={val_verl!r}"
        )

    return train_dataset, val_dataset


@hydra.main(
    config_path="pkg://rllm.trainer.config",
    config_name="agent_ppo_trainer",
    version_base=None,
)
def main(config):
    dataset_name = "bfcl"
    train_dataset, val_dataset = _require_bfcl_datasets(dataset_name)

    trainer = AgentTrainer(
        agent_class=BFCLAgent,
        env_class=BFCLEnv,
        config=config,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()
