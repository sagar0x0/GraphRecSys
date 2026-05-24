from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import resolve_path


INTERACTION_REQUIRED_COLUMNS = {
    "user_id",
    "video_id",
    "watch_ratio",
}
INTERACTION_CRITICAL_COLUMNS = ["user_id", "video_id", "watch_ratio"]


def _find_file(data_dir: str | Path, candidates: list[str]) -> Path:
    root = resolve_path(data_dir)
    for candidate in candidates:
        path = root / candidate
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find any of {candidates} under {root}")


def _validate_columns(df: pd.DataFrame, required: set[str], source: Path) -> None:
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def load_kuairec(data_dir: str) -> pd.DataFrame:
    """
    Load small_matrix.csv.
    Validate: no nulls in user_id, video_id, watch_ratio.
    Add columns: label_click, label_value.
    Return clean DataFrame.
    """
    path = _find_file(data_dir, ["small_matrix.csv", "small_matrix_processed.csv"])
    df = pd.read_csv(path)
    _validate_columns(df, INTERACTION_REQUIRED_COLUMNS, path)

    null_counts = df[INTERACTION_CRITICAL_COLUMNS].isnull().sum()
    bad_nulls = null_counts[null_counts > 0]
    if not bad_nulls.empty:
        raise ValueError(f"{path} contains null critical fields: {bad_nulls.to_dict()}")

    df = df.copy()
    df["user_id"] = df["user_id"].astype(np.int64)
    df["video_id"] = df["video_id"].astype(np.int64)
    df["watch_ratio"] = pd.to_numeric(df["watch_ratio"], errors="raise").astype(np.float32)

    for column in ["like", "follow", "comment", "forward"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="raise").fillna(0).astype(np.int8)
        else:
            df[column] = np.zeros(len(df), dtype=np.int8)

    if "timestamp" in df.columns:
        if pd.api.types.is_numeric_dtype(df["timestamp"]) or (df["timestamp"].dtype == object and df["timestamp"].dropna().astype(str).str.match(r'^\d+(\.\d+)?$').all()):
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit='s', errors="coerce")
        else:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        if df["timestamp"].isnull().any():
            df = df.dropna(subset=["timestamp"])

    df["watch_ratio"] = df["watch_ratio"].clip(lower=0)
    df["label_click"] = (df["watch_ratio"] >= 0.5).astype(np.int8)
    df["label_value"] = np.log1p(df["watch_ratio"]).astype(np.float32)
    return df


def load_item_features(data_dir: str) -> pd.DataFrame:
    """
    Load video_features.csv (category, duration, upload_time).
    Merge with item IDs.
    Return DataFrame indexed by video_id.
    """
    path = _find_file(data_dir, ["video_features.csv", "item_features.csv"])
    df = pd.read_csv(path)
    rename_map = {
        "item_id": "video_id",
        "video_duration": "duration",
        "category_id": "category",
    }
    df = df.rename(columns={key: value for key, value in rename_map.items() if key in df.columns})

    required = {"video_id", "duration"}
    _validate_columns(df, required, path)

    df = df.copy()
    df["video_id"] = df["video_id"].astype(np.int64)
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce").fillna(0).clip(lower=0).astype(np.float32)
    df["category"] = df["category"].fillna("unknown").astype(str) if "category" in df.columns else "unknown"
    df["upload_time"] = pd.to_datetime(df["upload_time"], errors="coerce") if "upload_time" in df.columns else pd.NaT
    return df.drop_duplicates("video_id").set_index("video_id").sort_index()


if __name__ == "__main__":
    loaded = load_kuairec("data/raw")
    print(loaded.head().to_string(index=False))
    print(f"rows={len(loaded):,} users={loaded['user_id'].nunique():,} items={loaded['video_id'].nunique():,}")

