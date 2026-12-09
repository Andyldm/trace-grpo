"""
Prepare BFCL v4 multi-turn data for rLLM training (state-based protocol).

Reads (from --data-dir, default /data/bfcl/v4):
    BFCL_v4_multi_turn_base.json
    BFCL_v4_multi_turn_long_context.json
    BFCL_v4_multi_turn_miss_func.json
    BFCL_v4_multi_turn_miss_param.json
    possible_answer/BFCL_v4_multi_turn_*.json     (ground-truth call sequences)

Each registered sample row contains:
    id, uid, index, category, task_data
where ``task_data`` is the full BFCL sample (question, initial_config,
involved_classes, excluded_function, path) MERGED with the official
``ground_truth`` field from possible_answer/, all serialised as a JSON string
so each Ray worker can deserialise it directly without external file I/O.

Usage:

    # Default: train on multi_turn_base (200), val on multi_turn_long_context (200)
    python examples/bfcl/prepare_bfcl_data.py

    # Custom categories / sizes
    python examples/bfcl/prepare_bfcl_data.py \
        --train-categories multi_turn_base multi_turn_miss_func \
        --val-categories multi_turn_long_context \
        --train-max 160 --val-max 40

    # Point at an alternate data dir (must contain possible_answer/ subdir)
    python examples/bfcl/prepare_bfcl_data.py --data-dir /data/bfcl/v4
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_DEFAULT_DATA_DIR = Path(os.environ.get("BFCL_DATA_DIR", "/data/bfcl/v4"))

_CATEGORY_FILES = {
    "multi_turn_base": "BFCL_v4_multi_turn_base.json",
    "multi_turn_long_context": "BFCL_v4_multi_turn_long_context.json",
    "multi_turn_miss_func": "BFCL_v4_multi_turn_miss_func.json",
    "multi_turn_miss_param": "BFCL_v4_multi_turn_miss_param.json",
}

_DEFAULT_TRAIN_CATEGORIES = ["multi_turn_base"]
_DEFAULT_VAL_CATEGORIES = ["multi_turn_long_context"]


def _load_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _load_category(category: str, data_dir: Path) -> list[dict]:
    fname = _CATEGORY_FILES[category]
    sample_path = data_dir / fname
    gt_path = data_dir / "possible_answer" / fname
    if not sample_path.exists():
        raise FileNotFoundError(
            f"Missing data file: {sample_path}.\n"
            "Place the BFCL v4 dataset under --data-dir, including a "
            "'possible_answer/' subdirectory."
        )
    if not gt_path.exists():
        raise FileNotFoundError(
            f"Missing ground-truth file: {gt_path}.\n"
            "Each category file MUST be paired with possible_answer/<same_name>."
        )
    samples = _load_jsonl(sample_path)
    gts = _load_jsonl(gt_path)
    gt_by_id = {g["id"]: g["ground_truth"] for g in gts}
    merged: list[dict] = []
    for s in samples:
        sid = s["id"]
        if sid not in gt_by_id:
            logger.warning("No ground_truth for id=%s, skipping", sid)
            continue
        s["ground_truth"] = gt_by_id[sid]
        merged.append(s)
    logger.info(
        "Loaded %d samples (with ground_truth) from %s", len(merged), fname
    )
    return merged


def _to_records(samples: list[dict], category: str, start_index: int = 0) -> list[dict]:
    records: list[dict] = []
    for offset, s in enumerate(samples):
        sid = s.get("id", f"{category}_{start_index + offset}")
        records.append({
            "id": sid,
            "uid": sid,
            "index": start_index + offset,
            "category": category,
            # data_source is used by val scorer to compute per-category accuracy
            "data_source": category,
            "task_data": json.dumps(s, ensure_ascii=False),
        })
    return records


def prepare_dataset(
    data_dir: Path,
    train_categories: list[str],
    val_categories: list[str],
    train_max: int | None = None,
    val_max: int | None = None,
    val_offset: int = 0,
    dataset_name: str = "bfcl",
):
    from rllm.data import DatasetRegistry

    train_records: list[dict] = []
    for cat in train_categories:
        samples = _load_category(cat, data_dir)
        if train_max is not None:
            samples = samples[:train_max]
        train_records.extend(_to_records(samples, cat, len(train_records)))

    val_records: list[dict] = []
    for cat in val_categories:
        samples = _load_category(cat, data_dir)
        if val_offset:
            samples = samples[val_offset:]
        if val_max is not None:
            samples = samples[:val_max]
        val_records.extend(_to_records(samples, cat, len(val_records)))

    print(
        f"Train: {len(train_records)} samples (categories: {train_categories})"
    )
    print(
        f"Val:   {len(val_records)} samples (categories: {val_categories})"
    )
    if train_records:
        sample = json.loads(train_records[0]["task_data"])
        print(
            f"Sample: id={train_records[0]['id']!r}, "
            f"turns={len(sample.get('question', []))}, "
            f"path_len={len(sample.get('path', []))}, "
            f"gt_turns={len(sample.get('ground_truth', []))}, "
            f"classes={sample.get('involved_classes', [])}"
        )

    train_dataset = DatasetRegistry.register_dataset(dataset_name, train_records, "train")
    test_dataset = DatasetRegistry.register_dataset(dataset_name, val_records, "test")
    return train_dataset, test_dataset


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=_DEFAULT_DATA_DIR)
    parser.add_argument(
        "--train-categories",
        nargs="+",
        default=_DEFAULT_TRAIN_CATEGORIES,
        choices=list(_CATEGORY_FILES.keys()),
    )
    parser.add_argument(
        "--val-categories",
        nargs="+",
        default=_DEFAULT_VAL_CATEGORIES,
        choices=list(_CATEGORY_FILES.keys()),
    )
    parser.add_argument("--train-max", type=int, default=None)
    parser.add_argument("--val-max", type=int, default=None)
    parser.add_argument("--val-offset", type=int, default=0,
                        help="Skip the first N val samples (use to avoid overlap with train)")
    parser.add_argument("--dataset-name", default="bfcl")
    args = parser.parse_args()

    if not args.data_dir.exists():
        print(
            f"--data-dir does not exist: {args.data_dir}",
            file=sys.stderr,
        )
        sys.exit(1)

    prepare_dataset(
        data_dir=args.data_dir,
        train_categories=args.train_categories,
        val_categories=args.val_categories,
        train_max=args.train_max,
        val_max=args.val_max,
        val_offset=args.val_offset,
        dataset_name=args.dataset_name,
    )


if __name__ == "__main__":
    main()
