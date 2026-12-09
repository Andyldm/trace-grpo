"""
Build and register tau2-bench train/test splits for rLLM AgentTrainer + verl PPO.

Each example is:
    {"domain": <str>, "task_id": <str>, "index": <int>, "uid": <str>}

Tau2Env.reset() uses domain + task_id to load the right environment and task.

Usage (run once with the same Python interpreter used for training):

    # All four domains — default: official tau2 train/test (split_tasks.json)
    python examples/tau2bench/prepare_tau2_data.py

    # Only airline / retail / telecom (official splits for these three)
    python examples/tau2bench/prepare_tau2_data.py --domains airline retail telecom

    # Old behavior: random last val_fraction of each domain's full task list
    python examples/tau2bench/prepare_tau2_data.py --legacy-split

    # Only airline, limit to 200 train tasks
    python examples/tau2bench/prepare_tau2_data.py \
        --domains airline \
        --train-max-tasks 200 \
        --val-max-tasks 50

    # All domains, solo tasks only (require ticket field)
    python examples/tau2bench/prepare_tau2_data.py --solo-only

Requirements:
    • tau2-bench installed or on PYTHONPATH:
          pip install -e examples/tau2-bench-main/
      or:
          export PYTHONPATH=$PYTHONPATH:/path/to/tau2-bench/src
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure tau2 is importable if not installed (add src/ to path)
_tau2_bench_src = Path(__file__).parents[1] / "tau2-bench-main" / "src"
if _tau2_bench_src.exists() and str(_tau2_bench_src) not in sys.path:
    sys.path.insert(0, str(_tau2_bench_src))

from rllm.data.dataset import DatasetRegistry  # noqa: E402


AVAILABLE_DOMAINS = ["airline", "retail", "telecom", "mock"]

# Fraction of tasks to use as validation (only for --legacy-split or domains without official train/test)
_DEFAULT_VAL_FRACTION = 0.1


def _filter_solo_tasks(tasks: list, solo_only: bool) -> list:
    if not solo_only:
        return list(tasks)
    from tau2.agent.llm_agent import LLMSoloAgent  # type: ignore[import]

    return [t for t in tasks if LLMSoloAgent.check_valid_task(t)]


def _load_tau2_tasks(domain: str, solo_only: bool = False):
    """Return list of tau2 Task objects for *domain* (default task set ≈ base), optionally solo-filtered."""
    from tau2.registry import registry  # type: ignore[import]

    tasks_loader = registry.get_tasks_loader(domain)
    tasks = tasks_loader()
    return _filter_solo_tasks(tasks, solo_only)


def _load_official_train_test(domain: str, solo_only: bool) -> tuple[list, list] | None:
    """
    Load tau2-bench official train / test splits from each domain's split_tasks.json.

    Returns None if this domain does not define both ``train`` and ``test`` keys
    (e.g. mock only has ``base``).
    """
    from tau2.registry import registry  # type: ignore[import]

    tasks_loader = registry.get_tasks_loader(domain)
    try:
        train_tasks = tasks_loader("train")
        test_tasks = tasks_loader("test")
    except (ValueError, KeyError):
        return None
    train_tasks = _filter_solo_tasks(train_tasks, solo_only)
    test_tasks = _filter_solo_tasks(test_tasks, solo_only)
    return train_tasks, test_tasks


def _legacy_random_split(domain: str, val_fraction: float, solo_only: bool) -> tuple[list, list]:
    """Previous behavior: all tasks (default loader set), solo filter, then last val_fraction as val."""
    from tau2.registry import registry  # type: ignore[import]

    tasks_loader = registry.get_tasks_loader(domain)
    tasks = tasks_loader()
    tasks = _filter_solo_tasks(tasks, solo_only)
    n_total = len(tasks)
    if n_total == 0:
        return [], []
    n_val = max(1, int(n_total * val_fraction))
    n_train = n_total - n_val
    domain_train = tasks[:n_train]
    domain_val = tasks[n_train:]
    return domain_train, domain_val


def prepare_tau2_data(
    domains: list[str] | None = None,
    val_fraction: float = _DEFAULT_VAL_FRACTION,
    train_max_tasks: int | None = None,
    val_max_tasks: int | None = None,
    solo_only: bool = False,
    dataset_name: str = "tau2bench",
    legacy_split: bool = False,
) -> tuple:
    """
    Register rLLM datasets for tau2-bench tasks.

    By default uses **official** ``train`` / ``test`` splits from each domain's
    ``split_tasks.json`` (airline, retail, telecom). Domains without both splits
    (e.g. mock: only ``base``) fall back to a random ``val_fraction`` split on
    the default task set. Set ``legacy_split=True`` to force the old behavior
    for every domain.

    Args:
        domains:         List of domain names (default: all four domains).
        val_fraction:    Only used for legacy split or domains without official train/test.
        train_max_tasks: Maximum tasks in the train split (across all domains).
        val_max_tasks:   Maximum tasks in the val/test split.
        solo_only:       Only include tasks that have a ``ticket`` (solo mode).
        dataset_name:    Name used to register in DatasetRegistry.
        legacy_split:    If True, ignore official splits; use val_fraction on full task list.

    Returns:
        (train_dataset, test_dataset)
    """
    if domains is None:
        domains = AVAILABLE_DOMAINS

    train_data: list[dict] = []
    val_data: list[dict] = []

    for domain in domains:
        print(f"Loading domain: {domain} ...", flush=True)

        if legacy_split:
            domain_train, domain_val = _legacy_random_split(
                domain, val_fraction=val_fraction, solo_only=solo_only
            )
            split_note = f"legacy last-{val_fraction:.0%} val"
        else:
            official = _load_official_train_test(domain, solo_only=solo_only)
            if official is not None:
                domain_train, domain_val = official
                split_note = "official train/test"
            else:
                domain_train, domain_val = _legacy_random_split(
                    domain, val_fraction=val_fraction, solo_only=solo_only
                )
                split_note = f"legacy last-{val_fraction:.0%} val (no official train/test)"

        for t in domain_train:
            train_data.append({"domain": domain, "task_id": str(t.id), "uid": str(t.id)})
        for t in domain_val:
            val_data.append({"domain": domain, "task_id": str(t.id), "uid": str(t.id)})

        if (
            solo_only
            and not domain_train
            and not domain_val
            and domain in ("airline", "retail")
        ):
            print(
                f"  note: {domain} official train/test has no tasks with a ticket (solo mode); "
                "dataset is empty for this domain.",
                flush=True,
            )

        print(f"  {domain}: {len(domain_train)} train, {len(domain_val)} test ({split_note})")

    # Add global index
    for i, item in enumerate(train_data):
        item["index"] = i
    for i, item in enumerate(val_data):
        item["index"] = i

    if train_max_tasks is not None:
        train_data = train_data[:train_max_tasks]
    if val_max_tasks is not None:
        val_data = val_data[:val_max_tasks]

    train_dataset = DatasetRegistry.register_dataset(dataset_name, train_data, "train")
    test_dataset = DatasetRegistry.register_dataset(dataset_name, val_data, "test")

    return train_dataset, test_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Register tau2-bench datasets for rLLM / verl PPO training."
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=AVAILABLE_DOMAINS,
        choices=AVAILABLE_DOMAINS,
        help="Domains to include (default: all four).",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=_DEFAULT_VAL_FRACTION,
        help="Only for --legacy-split or domains without official train/test (default: 0.1).",
    )
    parser.add_argument(
        "--legacy-split",
        action="store_true",
        help="Use old random split (last val_fraction) on the default task set for every domain.",
    )
    parser.add_argument(
        "--train-max-tasks",
        type=int,
        default=None,
        help="Truncate train split to this many total tasks.",
    )
    parser.add_argument(
        "--val-max-tasks",
        type=int,
        default=None,
        help="Truncate val/test split to this many total tasks.",
    )
    parser.add_argument(
        "--solo-only",
        action="store_true",
        help="Only include tasks that have a ticket (solo mode compatible).",
    )
    parser.add_argument(
        "--dataset-name",
        default="tau2bench",
        help="Name to register in DatasetRegistry (default: tau2bench).",
    )
    args = parser.parse_args()

    train_ds, test_ds = prepare_tau2_data(
        domains=args.domains,
        val_fraction=args.val_fraction,
        train_max_tasks=args.train_max_tasks,
        val_max_tasks=args.val_max_tasks,
        solo_only=args.solo_only,
        dataset_name=args.dataset_name,
        legacy_split=args.legacy_split,
    )

    print(f"\nTrain: {len(train_ds.get_data())} examples")
    print(f"Val:   {len(test_ds.get_data())} examples")
    if train_ds.get_data():
        print("Sample train:", train_ds.get_data()[0])


if __name__ == "__main__":
    main()
