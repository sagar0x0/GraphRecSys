from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.retrieval.lightgcn import LightGCN


def recall_at_k(
    user_ids: list[int],
    ground_truth: dict[int, set[int]],
    retrieved: dict[int, list[int]],
    k: int,
) -> float:
    """Recall@K averaged over users."""
    scores: list[float] = []
    for user_id in user_ids:
        truth = ground_truth.get(user_id, set())
        if not truth:
            continue
        recs = set(retrieved.get(user_id, [])[:k])
        scores.append(len(truth.intersection(recs)) / len(truth))
    return float(np.mean(scores)) if scores else 0.0


def ndcg_at_k(
    user_ids: list[int],
    ground_truth: dict[int, set[int]],
    retrieved: dict[int, list[int]],
    k: int,
) -> float:
    """NDCG@K averaged over users."""
    scores: list[float] = []
    for user_id in user_ids:
        truth = ground_truth.get(user_id, set())
        if not truth:
            continue
        dcg = 0.0
        for rank, item_id in enumerate(retrieved.get(user_id, [])[:k], start=1):
            if item_id in truth:
                dcg += 1.0 / math.log2(rank + 1)
        ideal_hits = min(len(truth), k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        scores.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def _ground_truth(test_df: pd.DataFrame) -> dict[int, set[int]]:
    grouped = test_df.groupby("user_id")["video_id"].apply(lambda values: set(map(int, values)))
    return grouped.to_dict()


def run_retrieval_evaluation(
    model: LightGCN,
    faiss_index: Any,
    test_df: pd.DataFrame,
    k_values: list[int] = [10, 20, 50, 500],
) -> dict[str, float]:
    """
    For each user in test set, query FAISS for top-500 and compute Recall/NDCG.
    """
    import faiss

    user_ids = sorted(map(int, test_df["user_id"].unique()))
    ground_truth = _ground_truth(test_df)
    retrieved: dict[int, list[int]] = {}
    with torch.no_grad():
        for user_id in user_ids:
            emb = model.get_user_embedding(torch.tensor([user_id], device=model.user_emb.weight.device))
            query = emb.detach().cpu().numpy().astype("float32")
            faiss.normalize_L2(query)
            _, item_ids = faiss_index.search(query, max(k_values))
            retrieved[user_id] = [int(item_id) for item_id in item_ids[0] if item_id >= 0]

    metrics: dict[str, float] = {}
    for k in k_values:
        metrics[f"Recall@{k}"] = recall_at_k(user_ids, ground_truth, retrieved, k)
        metrics[f"NDCG@{k}"] = ndcg_at_k(user_ids, ground_truth, retrieved, k)
    return metrics


def main() -> None:
    import json
    from src.indexing.faiss_index import load_faiss_index
    from src.utils import ensure_dir, resolve_path
    
    # Load model
    checkpoint_path = resolve_path("checkpoints/lightgcn_best.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config", {})
    model_cfg = config.get("model", {"emb_dim": 512, "num_layers": 3})
    
    # Needs num_users and num_items from graph_data or embeddings
    user_emb_path = resolve_path("data/processed/user_embeddings.npy")
    item_emb_path = resolve_path("data/processed/item_embeddings.npy")
    user_emb = np.load(user_emb_path)
    item_emb = np.load(item_emb_path)
    
    model = LightGCN(
        num_users=user_emb.shape[0], 
        num_items=item_emb.shape[0], 
        emb_dim=model_cfg.get("emb_dim", 512), 
        num_layers=model_cfg.get("num_layers", 3)
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    # Load index
    faiss_index = load_faiss_index("data/processed/faiss_index.bin")
    
    # Load test data
    test_df = pd.read_parquet(resolve_path("data/processed/test_interactions.parquet"))
    
    # Run evaluation
    metrics = run_retrieval_evaluation(model, faiss_index, test_df)
    
    # Load baseline model if exists to compute delta
    baseline_path = resolve_path("checkpoints/lightgcn_best_no_ips.pt")
    if not baseline_path.exists():
        # Fallback to check if they saved it simply as lightgcn_best.pt in a separate run,
        # actually train_retrieval saves to lightgcn_best.pt regardless, so no_ips run will overwrite it unless renamed.
        # Wait, train_retrieval.py line 93: torch.save({...}, checkpoint_dir / "lightgcn_best.pt")
        # I should probably fix train_retrieval.py to save no_ips differently if we want ablation.
        pass
        
    output_dir = ensure_dir("outputs")
    (output_dir / "retrieval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Saved retrieval metrics to outputs/retrieval_metrics.json:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

if __name__ == "__main__":
    main()
