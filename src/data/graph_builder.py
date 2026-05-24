from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import HeteroData

from src.utils import ensure_dir, resolve_path


def build_graph(
    train_df: pd.DataFrame,
    num_users: int | None = None,
    num_items: int | None = None,
) -> HeteroData:
    """
    Nodes:
      data['user'].num_nodes = num_unique_users
      data['item'].num_nodes = num_unique_items

    Edges:
      data['user', 'interacts', 'item'].edge_index  shape [2, num_edges]
      data['user', 'interacts', 'item'].edge_weight  shape [num_edges]
        edge_weight = watch_ratio (clipped to [0, 1])

    Also add reverse edges for undirected message passing.
    Save to data/processed/graph_data.pt
    """
    required = {"user_id", "video_id", "watch_ratio"}
    missing = required.difference(train_df.columns)
    if missing:
        raise ValueError(f"train_df missing required columns: {sorted(missing)}")

    if train_df.empty:
        raise ValueError("train_df must contain at least one interaction")

    if num_users is None:
        num_users = int(train_df["user_id"].max()) + 1
    if num_items is None:
        num_items = int(train_df["video_id"].max()) + 1

    user_ids = torch.as_tensor(train_df["user_id"].to_numpy(), dtype=torch.long)
    item_ids = torch.as_tensor(train_df["video_id"].to_numpy(), dtype=torch.long)
    edge_index = torch.stack([user_ids, item_ids], dim=0)
    edge_weight = torch.as_tensor(train_df["watch_ratio"].clip(0, 1).to_numpy(), dtype=torch.float32)

    data = HeteroData()
    data["user"].num_nodes = num_users
    data["item"].num_nodes = num_items
    data["user", "interacts", "item"].edge_index = edge_index
    data["user", "interacts", "item"].edge_weight = edge_weight
    data["item", "interacts_rev", "user"].edge_index = edge_index.flip(0)
    data["item", "interacts_rev", "user"].edge_weight = edge_weight.clone()
    return data


def save_graph(data: HeteroData, processed_dir: str | Path) -> Path:
    output_dir = ensure_dir(processed_dir)
    output_path = output_dir / "graph_data.pt"
    torch.save(data, output_path)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build PyG HeteroData graph from train interactions.")
    parser.add_argument("--train_path", default="data/processed/train_interactions.parquet")
    parser.add_argument("--processed_dir", default="data/processed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_df = pd.read_parquet(resolve_path(args.train_path))
    
    # Calculate max user and item IDs across all splits if they exist to cover all validation/test elements
    processed_dir = Path(args.processed_dir)
    max_user_id = int(train_df["user_id"].max())
    max_item_id = int(train_df["video_id"].max())
    for split in ["val", "test"]:
        split_path = resolve_path(processed_dir / f"{split}_interactions.parquet")
        if split_path.exists():
            split_df = pd.read_parquet(split_path)
            max_user_id = max(max_user_id, int(split_df["user_id"].max()))
            max_item_id = max(max_item_id, int(split_df["video_id"].max()))
            
    num_users = max_user_id + 1
    num_items = max_item_id + 1
    
    graph = build_graph(train_df, num_users=num_users, num_items=num_items)
    path = save_graph(graph, args.processed_dir)
    print(f"saved graph to {path} with {graph['user', 'interacts', 'item'].edge_index.shape[1]} edges")


if __name__ == "__main__":
    main()

