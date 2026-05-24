from __future__ import annotations

import numpy as np
import pytest

from src.serving.scorer import mmr_rerank, scalarize

def test_scalarize():
    p_click = np.array([0.8, 0.2, 0.5])
    e_value = np.array([10.0, 0.0, 2.0])
    
    # Check shape validation
    with pytest.raises(ValueError):
        scalarize(p_click, np.array([1.0, 2.0]))
        
    scores = scalarize(p_click, e_value, w_engagement=0.5, w_revenue=0.5)
    
    # 0.5 * 0.8 + 0.5 * log(11) = 0.4 + 0.5 * 2.397 = 1.598
    expected_0 = 0.5 * 0.8 + 0.5 * np.log1p(10.0)
    assert np.isclose(scores[0], expected_0)
    
def test_mmr_rerank():
    item_ids = np.array([10, 20, 30])
    # 10 and 20 are identical, 30 is orthogonal
    item_embeddings = np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0]
    ])
    scores = np.array([0.9, 0.8, 0.5])
    
    # If lambda_diversity is 1.0, we just sort by score
    res_1 = mmr_rerank(item_ids, item_embeddings, scores, top_n=3, lambda_diversity=1.0)
    assert res_1 == [10, 20, 30]
    
    # If lambda_diversity is 0.5, we penalize redundancy.
    # Step 1: 10 has highest score (0.9 * 0.5 - 0 = 0.45), chosen.
    # Step 2: 
    # For 20: similarity to 10 is 1.0. Score = 0.5*0.8 - 0.5*1.0 = 0.4 - 0.5 = -0.1
    # For 30: similarity to 10 is 0.0. Score = 0.5*0.5 - 0.5*0.0 = 0.25 - 0 = 0.25
    # 30 should be chosen before 20 because of diversity penalty.
    res_2 = mmr_rerank(item_ids, item_embeddings, scores, top_n=3, lambda_diversity=0.5)
    assert res_2 == [10, 30, 20]
