from __future__ import annotations

import pytest
import numpy as np

from src.indexing.faiss_index import build_faiss_index, query_faiss, _safe_index_type
from src.serving.scorer import scalarize, mmr_rerank


def test_build_and_query():
    vectors = np.random.randn(100, 32).astype("float32")
    index = build_faiss_index(vectors, index_type="Flat")
    
    query = np.random.randn(32).astype("float32")
    distances, item_ids = query_faiss(index, query, top_k=5)
    
    assert len(distances) == 5
    assert len(item_ids) == 5


def test_self_query_returns_self():
    vectors = np.random.randn(100, 32).astype("float32")
    index = build_faiss_index(vectors, index_type="Flat")
    
    query = vectors[42]
    distances, item_ids = query_faiss(index, query, top_k=1)
    
    assert item_ids[0] == 42


def test_safe_index_type_small_dataset():
    index_type = _safe_index_type("IVF256,PQ32", 100)
    assert index_type == "IVF10,Flat" # sqrt(100) = 10, max is 32


def test_scalarize_weights():
    p_click = np.array([1.0, 0.5])
    e_value = np.array([0.0, np.exp(1)-1]) # log1p(e-1) = 1
    
    scores = scalarize(p_click, e_value, w_engagement=0.6, w_revenue=0.4)
    
    assert np.isclose(scores[0], 0.6)
    assert np.isclose(scores[1], 0.3 + 0.4) # 0.6*0.5 + 0.4*1 = 0.7


def test_mmr_rerank_diversity():
    item_ids = np.array([0, 1, 2])
    scores = np.array([1.0, 0.9, 0.8])
    # Items 0 and 1 are identical, item 2 is different
    item_embeddings = np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0]
    ])
    
    # With no diversity penalty (lambda=1), it should pick top 2 by score: [0, 1]
    res_no_div = mmr_rerank(item_ids, item_embeddings, scores, top_n=2, lambda_diversity=1.0)
    assert res_no_div == [0, 1]
    
    # With diversity penalty (lambda=0), it should pick [0, 2]
    res_div = mmr_rerank(item_ids, item_embeddings, scores, top_n=2, lambda_diversity=0.0)
    assert set(res_div) == {0, 2}
