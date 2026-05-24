from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import resolve_path


def _cyclical(values: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    angles = 2 * np.pi * values / period
    return np.sin(angles), np.cos(angles)


def _category_vector(category: object, dim: int = 16) -> np.ndarray:
    digest = hashlib.blake2b(str(category).encode("utf-8"), digest_size=dim).digest()
    values = np.frombuffer(digest, dtype=np.uint8).astype("float32")
    return (values / 127.5) - 1.0


def build_ranking_features(
    interactions: pd.DataFrame,
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    item_features: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      X:             np.ndarray [N, 1046]
      y_click:       np.ndarray [N]
      y_value:       np.ndarray [N]
    """
    required = {"user_id", "video_id", "label_click", "label_value"}
    missing = required.difference(interactions.columns)
    if missing:
        raise ValueError(f"interactions missing required columns: {sorted(missing)}")

    frame = interactions.copy()
    if "timestamp" in frame.columns:
        ts = pd.to_datetime(frame["timestamp"])
        hour = ts.dt.hour.fillna(0).to_numpy(dtype="float32")
        dow = ts.dt.dayofweek.fillna(0).to_numpy(dtype="float32")
    else:
        hour = np.zeros(len(frame), dtype="float32")
        dow = np.zeros(len(frame), dtype="float32")
    hour_sin, hour_cos = _cyclical(hour, 24)
    dow_sin, dow_cos = _cyclical(dow, 7)
    session_length = frame.get("session_length", pd.Series(np.ones(len(frame)), index=frame.index)).to_numpy(dtype="float32")
    user_context = np.stack([hour_sin, hour_cos, dow_sin, dow_cos, session_length], axis=1).astype("float32")

    user_ids = frame["user_id"].to_numpy(dtype=np.int64)
    item_ids = frame["video_id"].to_numpy(dtype=np.int64)
    if user_ids.max(initial=0) >= len(user_embeddings) or item_ids.max(initial=0) >= len(item_embeddings):
        raise ValueError("Interaction IDs exceed embedding table sizes")
    u_emb = user_embeddings[user_ids].astype("float32")
    i_emb = item_embeddings[item_ids].astype("float32")

    features = item_features.copy()
    if features.index.name != "video_id":
        features = features.set_index("video_id")
    joined = frame[["video_id"]].join(features, on="video_id")
    duration = np.log1p(pd.to_numeric(joined.get("duration", 0), errors="coerce").fillna(0).to_numpy(dtype="float32"))
    categories = joined.get("category", pd.Series(["unknown"] * len(frame))).fillna("unknown")
    category_matrix = np.vstack([_category_vector(category) for category in categories]).astype("float32")
    item_context = np.concatenate([duration.reshape(-1, 1), category_matrix], axis=1)

    X = np.concatenate([u_emb, i_emb, user_context, item_context], axis=1).astype("float32")
    if X.shape[1] != 1046:
        raise ValueError(f"Expected ranking feature dim 1046, got {X.shape[1]}")
    y_click = frame["label_click"].to_numpy(dtype="float32")
    y_value = frame["label_value"].to_numpy(dtype="float32")
    if not np.isfinite(X).all():
        raise ValueError("Ranking features contain NaN or inf")
    return X, y_click, y_value


def save_ranking_features(
    split_name: str,
    interactions: pd.DataFrame,
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    item_features: pd.DataFrame,
    processed_dir: str | Path = "data/processed",
) -> Path:
    X, y_click, y_value = build_ranking_features(interactions, user_embeddings, item_embeddings, item_features)
    output_path = resolve_path(processed_dir) / f"ranking_{split_name}.npz"
    np.savez_compressed(output_path, X=X, y_click=y_click, y_value=y_value)
    return output_path


def main() -> None:
    import pandas as pd
    from src.utils import resolve_path

    processed_dir = resolve_path("data/processed")
    user_embeddings = np.load(processed_dir / "user_embeddings.npy")
    item_embeddings = np.load(processed_dir / "item_embeddings.npy")

    item_features_path = processed_dir.parent / "raw" / "video_features.csv"
    if item_features_path.exists():
        from src.data.loader import load_item_features
        item_features = load_item_features(str(item_features_path.parent))
    else:
        # Fallback if no item features available
        item_features = pd.DataFrame(
            {"video_id": np.arange(len(item_embeddings)), "duration": 1.0, "category": "unknown"}
        ).set_index("video_id")

    for split in ["train", "val", "test"]:
        interactions = pd.read_parquet(processed_dir / f"{split}_interactions.parquet")
        if split == "train" and len(interactions) > 500000:
            interactions = interactions.sample(n=500000, random_state=42)
        out_path = save_ranking_features(split, interactions, user_embeddings, item_embeddings, item_features, processed_dir)
        print(f"Saved {split} features to {out_path}")

if __name__ == "__main__":
    main()
