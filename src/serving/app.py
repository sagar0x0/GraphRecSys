from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.responses import Response

from src.indexing.faiss_index import load_faiss_index, query_faiss
from src.ranking.calibration import apply_calibration
from src.ranking.feature_builder import build_ranking_features
from src.ranking.mmoe import MMoE
from src.serving.cache import EmbeddingCache
from src.serving.schemas import RecommendResponse, RecommendedItem
from src.serving.scorer import mmr_rerank, scalarize
from src.utils import load_yaml, resolve_path


app = FastAPI(title="GraphRec-MultiOpt")
REQUESTS = Counter("recommend_requests_total", "Recommendation requests")
LATENCY = Histogram("recommend_latency_seconds", "Recommendation endpoint latency")
STATE: dict[str, Any] = {}


def _load_state() -> None:
    config = load_yaml("configs/serving.yaml")
    STATE["config"] = config
    STATE["user_embeddings"] = np.load(resolve_path(config["model"]["user_embeddings_path"]))
    STATE["item_embeddings"] = np.load(resolve_path(config["model"]["item_embeddings_path"]))
    STATE["index"] = load_faiss_index(config["faiss"]["index_path"])
    checkpoint = torch.load(resolve_path(config["model"]["ranking_checkpoint_path"]), map_location="cpu")
    model_cfg = checkpoint.get("config", {}).get("model", {"input_dim": 1046, "expert_dim": 256, "num_experts": 4})
    model = MMoE(
        input_dim=int(model_cfg.get("input_dim", 1046)),
        expert_dim=int(model_cfg.get("expert_dim", 256)),
        num_experts=int(model_cfg.get("num_experts", 4)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    STATE["ranker"] = model
    cal_path = resolve_path(config["model"]["calibration_path"])
    STATE["calibration"] = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {"a": 1.0, "b": 0.0}
    redis_cfg = config["redis"]
    try:
        STATE["cache"] = EmbeddingCache(
            host=redis_cfg["host"],
            port=int(redis_cfg["port"]),
            embedding_dim=int(redis_cfg["embedding_dim"]),
            dtype=redis_cfg["dtype"],
        )
    except Exception:
        STATE["cache"] = None


@app.on_event("startup")
async def startup() -> None:
    try:
        _load_state()
    except Exception as exc:
        STATE["startup_error"] = str(exc)


@app.get("/health")
async def health() -> dict[str, object]:
    cache = STATE.get("cache")
    return {
        "status": "ok" if "startup_error" not in STATE else "degraded",
        "startup_error": STATE.get("startup_error"),
        "faiss_index_size": getattr(STATE.get("index"), "ntotal", 0),
        "redis_ping": cache.ping() if cache is not None else False,
    }


@app.get("/recommend/{user_id}", response_model=RecommendResponse)
async def recommend(user_id: int) -> RecommendResponse:
    if "startup_error" in STATE:
        raise HTTPException(status_code=503, detail=STATE["startup_error"])
    start_total = time.perf_counter()
    REQUESTS.inc()
    config = STATE["config"]
    user_embeddings = STATE["user_embeddings"]
    item_embeddings = STATE["item_embeddings"]
    if user_id < 0 or user_id >= len(user_embeddings):
        raise HTTPException(status_code=404, detail="unknown user_id")

    cache = STATE.get("cache")
    cache_hit = False
    user_embedding = None
    if cache is not None:
        user_embedding = cache.get(user_id)
        cache_hit = user_embedding is not None
    if user_embedding is None:
        user_embedding = user_embeddings[user_id]
        if cache is not None:
            cache.set(user_id, user_embedding, ttl=int(config["redis"]["ttl_seconds"]))

    start_retrieval = time.perf_counter()
    distances, candidate_ids = query_faiss(
        STATE["index"],
        user_embedding,
        top_k=int(config["faiss"]["top_k_retrieve"]),
        nprobe=int(config["faiss"]["nprobe"]),
    )
    valid = candidate_ids >= 0
    candidate_ids = candidate_ids[valid]
    retrieval_latency_ms = (time.perf_counter() - start_retrieval) * 1000

    start_ranking = time.perf_counter()
    interactions = _candidate_frame(user_id, candidate_ids)
    item_features = _default_item_features(candidate_ids)
    X, _, _ = build_ranking_features(interactions, user_embeddings, item_embeddings, item_features)
    with torch.no_grad():
        p_click, e_value, logits = STATE["ranker"](torch.tensor(X, dtype=torch.float32), return_logits=True)
        cal = STATE["calibration"]
        p_click_cal = apply_calibration(logits, float(cal["a"]), float(cal["b"])).numpy().reshape(-1)
        e_value_np = e_value.numpy().reshape(-1)
    score_cfg = config["scoring"]
    scores = scalarize(p_click_cal, e_value_np, float(score_cfg["w_engagement"]), float(score_cfg["w_revenue"]))
    top_ids = mmr_rerank(
        candidate_ids,
        item_embeddings[candidate_ids],
        scores,
        top_n=int(score_cfg["top_n_serve"]),
        lambda_diversity=float(score_cfg["lambda_diversity"]),
    )
    id_to_pos = {int(item_id): idx for idx, item_id in enumerate(candidate_ids)}
    items = [
        RecommendedItem(
            item_id=item_id,
            p_click=float(p_click_cal[id_to_pos[item_id]]),
            e_value=float(e_value_np[id_to_pos[item_id]]),
            final_score=float(scores[id_to_pos[item_id]]),
        )
        for item_id in top_ids
    ]
    ranking_latency_ms = (time.perf_counter() - start_ranking) * 1000
    total_latency_ms = (time.perf_counter() - start_total) * 1000
    LATENCY.observe(total_latency_ms / 1000)
    return RecommendResponse(
        user_id=user_id,
        items=items,
        retrieval_latency_ms=retrieval_latency_ms,
        ranking_latency_ms=ranking_latency_ms,
        total_latency_ms=total_latency_ms,
        cache_hit=cache_hit,
    )


def _candidate_frame(user_id: int, candidate_ids: np.ndarray) -> Any:
    import pandas as pd

    return pd.DataFrame(
        {
            "user_id": user_id,
            "video_id": candidate_ids.astype(int),
            "label_click": np.zeros(len(candidate_ids), dtype="float32"),
            "label_value": np.zeros(len(candidate_ids), dtype="float32"),
        }
    )


def _default_item_features(candidate_ids: np.ndarray) -> Any:
    import pandas as pd

    return pd.DataFrame(
        {
            "video_id": candidate_ids.astype(int),
            "duration": np.ones(len(candidate_ids), dtype="float32"),
            "category": ["unknown"] * len(candidate_ids),
        }
    ).set_index("video_id")


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/reload")
async def reload() -> dict[str, str]:
    STATE.clear()
    _load_state()
    return {"status": "reloaded"}

