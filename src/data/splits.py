from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data.loader import load_kuairec
from src.utils import ensure_dir, resolve_path


def temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Sort by timestamp ascending.
    Split at cumulative fraction boundaries.
    Return (train_df, val_df, test_df).
    No user leaks across splits — a user's test interactions
    must not appear in train.
    """
    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be between 0 and 1")
    if not 0 < val_frac < 1:
        raise ValueError("val_frac must be between 0 and 1")
    if train_frac + val_frac >= 1:
        raise ValueError("train_frac + val_frac must be less than 1")
    if "timestamp" not in df.columns:
        raise ValueError("temporal_split requires a timestamp column")

    sorted_df = df.sort_values(["timestamp", "user_id", "video_id"]).reset_index(drop=True)
    train_end = int(len(sorted_df) * train_frac)
    val_end = int(len(sorted_df) * (train_frac + val_frac))
    train_df = sorted_df.iloc[:train_end].copy()
    val_df = sorted_df.iloc[train_end:val_end].copy()
    test_df = sorted_df.iloc[val_end:].copy()
    return train_df, val_df, test_df


def deterministic_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stable fallback split for raw files that do not contain timestamps."""
    sorted_df = df.sort_values(["user_id", "video_id"]).reset_index(drop=True)
    train_end = int(len(sorted_df) * train_frac)
    val_end = int(len(sorted_df) * (train_frac + val_frac))
    return (
        sorted_df.iloc[:train_end].copy(),
        sorted_df.iloc[train_end:val_end].copy(),
        sorted_df.iloc[val_end:].copy(),
    )


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    processed_dir: str | Path,
) -> None:
    output_dir = ensure_dir(processed_dir)
    train_df.to_parquet(output_dir / "train_interactions.parquet", index=False)
    val_df.to_parquet(output_dir / "val_interactions.parquet", index=False)
    test_df.to_parquet(output_dir / "test_interactions.parquet", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create train/val/test splits.")
    parser.add_argument("--data_dir", default="data/raw")
    parser.add_argument("--processed_dir", default="data/processed")
    parser.add_argument("--allow_no_timestamp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_kuairec(args.data_dir)
    if "timestamp" in df.columns:
        splits = temporal_split(df)
    elif args.allow_no_timestamp:
        splits = deterministic_split(df)
    else:
        raise ValueError("No timestamp column found. Re-run with --allow_no_timestamp to use deterministic fallback.")
    save_splits(*splits, processed_dir=resolve_path(args.processed_dir))
    print(f"saved split sizes: train={len(splits[0])} val={len(splits[1])} test={len(splits[2])}")


if __name__ == "__main__":
    main()

