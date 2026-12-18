"""Deterministic stratified train/validation/test splitting with duplicate-group leakage protection."""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


def create_stratified_splits(
    records: List[Dict[str, Any]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    output_csv: Path,
) -> pd.DataFrame:
    """Create deterministic stratified 70/15/15 splits, grouping identical SHA-256 hashes."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0.")

    df = pd.DataFrame(records).sort_values("relative_path").reset_index(drop=True)

    # Group by SHA-256 hash so identical byte duplicates can never split across train/val/test.
    # For groups, use the primary (first sorted) label for stratification; if any group spans
    # multiple classes, drop duplicate ambiguity by assigning the group together.
    unique_groups = (
        df.groupby("sha256", sort=True)
        .agg(label=("label", "first"), class_id=("class_id", "first"))
        .reset_index()
    )

    holdout_ratio = val_ratio + test_ratio
    sss_train = StratifiedShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_idx, holdout_idx = next(sss_train.split(unique_groups, unique_groups["class_id"]))

    train_hashes = set(unique_groups.iloc[train_idx]["sha256"])
    holdout_groups = unique_groups.iloc[holdout_idx].reset_index(drop=True)

    test_fraction_of_holdout = test_ratio / holdout_ratio
    sss_val_test = StratifiedShuffleSplit(
        n_splits=1, test_size=test_fraction_of_holdout, random_state=seed
    )
    val_idx, test_idx = next(sss_val_test.split(holdout_groups, holdout_groups["class_id"]))

    val_hashes = set(holdout_groups.iloc[val_idx]["sha256"])
    test_hashes = set(holdout_groups.iloc[test_idx]["sha256"])

    def _assign_split(sha: str) -> str:
        if sha in train_hashes:
            return "train"
        if sha in val_hashes:
            return "val"
        if sha in test_hashes:
            return "test"
        raise RuntimeError(f"Hash {sha} missing from split assignments.")

    df["split"] = df["sha256"].map(_assign_split)
    df.insert(0, "image_id", [f"img_{i:04d}" for i in range(len(df))])

    # Leakage and completeness verification assertions
    train_set = set(df.loc[df["split"] == "train", "sha256"])
    val_set = set(df.loc[df["split"] == "val", "sha256"])
    test_set = set(df.loc[df["split"] == "test", "sha256"])
    assert train_set.isdisjoint(val_set), "Hash leakage detected between train and val!"
    assert train_set.isdisjoint(test_set), "Hash leakage detected between train and test!"
    assert val_set.isdisjoint(test_set), "Hash leakage detected between val and test!"

    expected_classes = set(df["label"].unique())
    for split_name in ("train", "val", "test"):
        split_classes = set(df.loc[df["split"] == split_name, "label"].unique())
        assert split_classes == expected_classes, f"Split '{split_name}' missing classes: {expected_classes - split_classes}"

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df
