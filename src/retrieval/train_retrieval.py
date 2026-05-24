from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.data.graph_builder import build_graph
from src.data.propensity import estimate_propensity, get_ips_weight
from src.retrieval.bpr_loss import bpr_loss_with_ips
from src.retrieval.lightgcn import LightGCN
from src.retrieval.negative_sampler import NegativeSampler
from src.utils import ensure_dir, load_yaml, resolve_path


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def train_lightgcn(config: dict, no_ips: bool = False) -> LightGCN:
    """
    Train LightGCN with BPR loss and optional IPS reweighting.
    """
    try:
        import mlflow
    except ImportError:
        mlflow = None

    paths = config.get("paths", {})
    processed_dir = resolve_path(paths.get("processed_dir", "data/processed"))
    checkpoint_dir = ensure_dir(paths.get("checkpoint_dir", "checkpoints"))
    train_df = pd.read_parquet(processed_dir / "train_interactions.parquet")
    
    # Calculate max user and item IDs across all splits to avoid index errors in validation/test
    max_user_id = int(train_df["user_id"].max())
    max_item_id = int(train_df["video_id"].max())
    for split in ["val", "test"]:
        split_path = processed_dir / f"{split}_interactions.parquet"
        if split_path.exists():
            split_df = pd.read_parquet(split_path)
            max_user_id = max(max_user_id, int(split_df["user_id"].max()))
            max_item_id = max(max_item_id, int(split_df["video_id"].max()))
            
    num_users = max_user_id + 1
    num_items = max_item_id + 1

    graph = build_graph(train_df, num_users=num_users, num_items=num_items)
    edge_index = graph["user", "interacts", "item"].edge_index
    model_cfg = config["model"]
    train_cfg = config["training"]
    device = _device(train_cfg.get("device", "auto"))
    model = LightGCN(num_users, num_items, model_cfg["emb_dim"], model_cfg["num_layers"]).to(device)
    edge_index = edge_index.to(device)

    interactions = torch.tensor(train_df[["user_id", "video_id"]].to_numpy(), dtype=torch.long)
    dataset = TensorDataset(interactions[:, 0], interactions[:, 1])
    loader = DataLoader(dataset, batch_size=train_cfg["batch_size"], shuffle=True)
    sampler = NegativeSampler(train_df, num_items=num_items, strategy=train_cfg.get("neg_strategy", "uniform"))
    propensity = estimate_propensity(train_df).to_dict()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    if mlflow is not None:
        mlflow.start_run(run_name="lightgcn_no_ips" if no_ips else "lightgcn_ips")
        mlflow.log_params({**model_cfg, **{f"training_{k}": v for k, v in train_cfg.items()}, "no_ips": no_ips})

    best_loss = float("inf")
    for epoch in range(int(train_cfg["epochs"])):
        model.train()
        losses: list[float] = []
        for user_ids, pos_item_ids in tqdm(loader, desc=f"LightGCN epoch {epoch + 1}", leave=False):
            user_ids = user_ids.to(device)
            pos_item_ids = pos_item_ids.to(device)
            neg_item_ids = sampler.sample(user_ids.detach().cpu().tolist()).to(device)
            user_all, item_all = model(edge_index)
            user_emb = user_all[user_ids]
            pos_emb = item_all[pos_item_ids]
            neg_emb = item_all[neg_item_ids]
            ips = torch.ones_like(pos_item_ids, dtype=torch.float32) if no_ips else get_ips_weight(
                pos_item_ids,
                propensity,
                clip_max=float(config.get("ips", {}).get("clip_max", 10.0)),
            )
            loss = bpr_loss_with_ips(user_emb, pos_emb, neg_emb, ips, l2_reg=float(train_cfg["weight_decay"]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        epoch_loss = float(np.mean(losses)) if losses else 0.0
        if mlflow is not None:
            mlflow.log_metric("loss", epoch_loss, step=epoch)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            ckpt_name = "lightgcn_best_no_ips.pt" if no_ips else "lightgcn_best.pt"
            torch.save({"model_state_dict": model.state_dict(), "config": config}, checkpoint_dir / ckpt_name)

    model.eval()
    with torch.no_grad():
        user_emb, item_emb = model(edge_index)
    np.save(processed_dir / "user_embeddings.npy", user_emb.detach().cpu().numpy())
    np.save(processed_dir / "item_embeddings.npy", item_emb.detach().cpu().numpy())
    if mlflow is not None:
        mlflow.end_run()
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LightGCN retrieval model.")
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--no_ips", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_lightgcn(load_yaml(args.config), no_ips=args.no_ips)


if __name__ == "__main__":
    main()

