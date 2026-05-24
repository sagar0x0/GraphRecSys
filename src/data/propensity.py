from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from src.utils import ensure_dir, resolve_path


def estimate_propensity(train_df: pd.DataFrame) -> pd.Series:
    """
    Simple frequency-based propensity estimator:
      propensity[item] = count(item in train) / count(max_item_in_train)

    Returns Series indexed by video_id.
    Clip propensity to [0.01, 1.0] to avoid exploding weights.
    Save to data/processed/propensity_scores.parquet
    """
    if "video_id" not in train_df.columns:
        raise ValueError("train_df must contain video_id")
    counts = train_df["video_id"].value_counts().sort_index()
    if counts.empty:
        raise ValueError("Cannot estimate propensity from empty train_df")
    propensity = (counts / counts.max()).clip(lower=0.01, upper=1.0).astype("float32")
    propensity.index.name = "video_id"
    propensity.name = "propensity"
    return propensity


def save_propensity(propensity: pd.Series, processed_dir: str | Path) -> Path:
    output_dir = ensure_dir(processed_dir)
    output_path = output_dir / "propensity_scores.parquet"
    propensity.reset_index().to_parquet(output_path, index=False)
    return output_path


def load_propensity(path: str | Path) -> dict[int, float]:
    frame = pd.read_parquet(resolve_path(path))
    return dict(zip(frame["video_id"].astype(int), frame["propensity"].astype(float), strict=False))


def get_ips_weight(
    item_ids: torch.Tensor,
    propensity: dict[int, float],
    clip_max: float = 10.0,
) -> torch.Tensor:
    """
    Returns IPS weight = 1 / propensity[item_id], clipped to clip_max.
    Used to reweight BPR loss during LightGCN training.
    """
    weights = []
    for item_id in item_ids.detach().cpu().tolist():
        prop = float(propensity.get(int(item_id), 1.0))
        prop = max(prop, 1e-12)
        weights.append(min(1.0 / prop, clip_max))
    return torch.as_tensor(weights, dtype=torch.float32, device=item_ids.device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate item exposure propensities.")
    parser.add_argument("--train_path", default="data/processed/train_interactions.parquet")
    parser.add_argument("--processed_dir", default="data/processed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_df = pd.read_parquet(resolve_path(args.train_path))
    propensity = estimate_propensity(train_df)
    path = save_propensity(propensity, args.processed_dir)
    print(f"saved {len(propensity)} propensity scores to {path}")


if __name__ == "__main__":
    main()

