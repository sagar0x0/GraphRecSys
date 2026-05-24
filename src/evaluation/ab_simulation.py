from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.indexing.faiss_index import query_faiss
from src.ranking.feature_builder import build_ranking_features
from src.ranking.mmoe import MMoE
from src.serving.scorer import mmr_rerank, scalarize
from src.utils import ensure_dir


WEIGHT_CONFIGS = [
    {"name": "engagement_only", "w_eng": 1.0, "w_rev": 0.0, "lambda": 0.3},
    {"name": "eng_heavy", "w_eng": 0.8, "w_rev": 0.2, "lambda": 0.3},
    {"name": "balanced_60_40", "w_eng": 0.6, "w_rev": 0.4, "lambda": 0.3},
    {"name": "balanced_50_50", "w_eng": 0.5, "w_rev": 0.5, "lambda": 0.3},
    {"name": "balanced_40_60", "w_eng": 0.4, "w_rev": 0.6, "lambda": 0.3},
    {"name": "rev_heavy", "w_eng": 0.2, "w_rev": 0.8, "lambda": 0.3},
    {"name": "revenue_only", "w_eng": 0.0, "w_rev": 1.0, "lambda": 0.3},
    {"name": "diversity_boost", "w_eng": 0.5, "w_rev": 0.5, "lambda": 0.5},
    {"name": "no_diversity", "w_eng": 0.5, "w_rev": 0.5, "lambda": 0.0},
]


def _diversity(vectors: np.ndarray) -> float:
    if len(vectors) < 2:
        return 0.0
    normalized = vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)
    sim = normalized @ normalized.T
    upper = sim[np.triu_indices(len(vectors), k=1)]
    return float(1.0 - np.mean(upper))


def simulate_ab(
    mmoe_model: MMoE,
    faiss_index: object,
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    test_df: pd.DataFrame,
    weight_configs: list[dict],
) -> pd.DataFrame:
    """
    Simulate recommendations under each scoring weight configuration.
    """
    rows: list[dict[str, float | str]] = []
    users = sorted(map(int, test_df["user_id"].unique()))
    device = next(mmoe_model.parameters()).device
    mmoe_model.eval()
    item_features = pd.DataFrame(
        {"video_id": np.arange(len(item_embeddings)), "duration": 1.0, "category": "unknown"}
    ).set_index("video_id")
    for config in weight_configs:
        ctrs: list[float] = []
        gmvs: list[float] = []
        diversities: list[float] = []
        for user_id in users:
            _, candidate_ids = query_faiss(faiss_index, user_embeddings[user_id], top_k=500)
            candidate_ids = candidate_ids[candidate_ids >= 0]
            interactions = pd.DataFrame(
                {
                    "user_id": user_id,
                    "video_id": candidate_ids,
                    "label_click": 0,
                    "label_value": 0.0,
                }
            )
            X, _, _ = build_ranking_features(interactions, user_embeddings, item_embeddings, item_features)
            with torch.no_grad():
                p_click, e_value = mmoe_model(torch.tensor(X, dtype=torch.float32, device=device))
            p_np = p_click.cpu().numpy().reshape(-1)
            v_np = e_value.cpu().numpy().reshape(-1)
            scores = scalarize(p_np, v_np, float(config["w_eng"]), float(config["w_rev"]))
            top_ids = mmr_rerank(candidate_ids, item_embeddings[candidate_ids], scores, lambda_diversity=float(config.get("lambda", 0.3)))
            positions = [int(np.where(candidate_ids == item_id)[0][0]) for item_id in top_ids]
            ctrs.append(float(np.mean(p_np[positions])))
            gmvs.append(float(np.mean(v_np[positions])))
            diversities.append(_diversity(item_embeddings[top_ids]))
        rows.append(
            {
                "config_name": str(config["name"]),
                "mean_ctr": float(np.mean(ctrs)),
                "mean_gmv": float(np.mean(gmvs)),
                "mean_diversity": float(np.mean(diversities)),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(ensure_dir("outputs") / "ab_simulation.csv", index=False)
    return result


def main() -> None:
    import json
    from src.indexing.faiss_index import load_faiss_index
    from src.utils import resolve_path

    # Load MMoE
    checkpoint_path = resolve_path("checkpoints/mmoe_best.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_cfg = checkpoint.get("config", {}).get("model", {"input_dim": 1046, "expert_dim": 256, "num_experts": 4})
    
    model = MMoE(
        input_dim=int(model_cfg.get("input_dim", 1046)),
        expert_dim=int(model_cfg.get("expert_dim", 256)),
        num_experts=int(model_cfg.get("num_experts", 4)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    
    # Load index and embeddings
    faiss_index = load_faiss_index("data/processed/faiss_index.bin")
    user_embeddings = np.load(resolve_path("data/processed/user_embeddings.npy"))
    item_embeddings = np.load(resolve_path("data/processed/item_embeddings.npy"))
    
    # Load test df
    test_df = pd.read_parquet(resolve_path("data/processed/test_interactions.parquet"))
    
    print("Running A/B simulation...")
    result = simulate_ab(model, faiss_index, user_embeddings, item_embeddings, test_df, WEIGHT_CONFIGS)
    print(f"Simulation saved to outputs/ab_simulation.csv. Simulated {len(WEIGHT_CONFIGS)} configurations.")

if __name__ == "__main__":
    main()
