from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
import numpy as np
import torch
import json
from pathlib import Path

from src.serving.app import app
from src.serving.cache import EmbeddingCache
from src.ranking.mmoe import MMoE


@pytest.fixture
def test_client(tmp_path):
    # Mock files in tmp_path
    data_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True)
    
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir()
    
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    
    # Fake embeddings
    user_emb = np.random.randn(10, 512).astype("float32")
    item_emb = np.random.randn(50, 512).astype("float32")
    np.save(data_dir / "user_embeddings.npy", user_emb)
    np.save(data_dir / "item_embeddings.npy", item_emb)
    
    # Fake faiss index
    import faiss
    index = faiss.IndexFlatIP(512)
    faiss.normalize_L2(item_emb)
    index.add(item_emb)
    faiss.write_index(index, str(data_dir / "faiss_index.bin"))
    
    # Fake MMoE checkpoint
    model = MMoE(input_dim=1046, expert_dim=16, num_experts=2) # 512 + 512 + 22 = 1046
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {"model": {"input_dim": 1046, "expert_dim": 16, "num_experts": 2}}
    }, checkpoints_dir / "mmoe_best.pt")
    
    # Fake LightGCN checkpoint
    torch.save({
        "model_state_dict": {},
        "config": {"model": {"emb_dim": 512, "num_layers": 1}}
    }, checkpoints_dir / "lightgcn_best.pt")
    
    # Fake calibration
    with open(configs_dir / "calibration.json", "w") as f:
        json.dump({"a": 1.0, "b": 0.0}, f)
        
    # Mock state directly
    from src.serving.app import STATE
    
    config = {
        "model": {
            "retrieval_checkpoint_path": str(checkpoints_dir / "lightgcn_best.pt"),
            "ranking_checkpoint_path": str(checkpoints_dir / "mmoe_best.pt"),
            "calibration_path": str(configs_dir / "calibration.json"),
            "user_embeddings_path": str(data_dir / "user_embeddings.npy"),
            "item_embeddings_path": str(data_dir / "item_embeddings.npy"),
        },
        "faiss": {
            "index_path": str(data_dir / "faiss_index.bin"),
            "nprobe": 1,
            "top_k_retrieve": 10
        },
        "scoring": {
            "w_engagement": 0.6,
            "w_revenue": 0.4,
            "lambda_diversity": 0.3,
            "top_n_serve": 5
        },
        "redis": {
            "host": "localhost",
            "port": 6379,
            "embedding_dim": 512,
            "dtype": "float32"
        }
    }
    STATE["config"] = config
    STATE["user_embeddings"] = user_emb
    STATE["item_embeddings"] = item_emb
    STATE["index"] = index
    STATE["ranker"] = model
    STATE["calibration"] = {"a": 1.0, "b": 0.0}
    
    # Mock redis cache to avoid requiring real redis
    class MockCache:
        def get(self, user_id):
            return user_emb[user_id] if user_id < len(user_emb) else None
        def ping(self):
            return True
            
    STATE["cache"] = MockCache()
    
    return TestClient(app)


def test_health_endpoint(test_client):
    response = test_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_recommend_returns_items(test_client):
    response = test_client.get("/recommend/0")
    assert response.status_code == 200
    data = response.json()
    assert "user_id" in data
    assert "items" in data
    assert len(data["items"]) <= 5
    
    if len(data["items"]) > 0:
        first_item = data["items"][0]
        assert "item_id" in first_item
        assert "p_click" in first_item
        assert "e_value" in first_item
        assert "final_score" in first_item


def test_recommend_invalid_user(test_client):
    response = test_client.get("/recommend/999999")
    assert response.status_code == 404
    assert "unknown user_id" in response.json()["detail"]


def test_metrics_endpoint(test_client):
    response = test_client.get("/metrics")
    assert response.status_code == 200
    assert "recommend_requests_total" in response.text
