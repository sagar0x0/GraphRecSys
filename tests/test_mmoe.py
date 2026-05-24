from __future__ import annotations

import pytest
import torch
import numpy as np

from src.ranking.mmoe import MMoE, SingleTaskBaseline, Expert
from src.ranking.calibration import apply_calibration, expected_calibration_error
from src.ranking.feature_builder import build_ranking_features
import pandas as pd


def test_mmoe_output_shapes():
    model = MMoE(input_dim=1046, expert_dim=256, num_experts=4)
    x = torch.randn(10, 1046)
    p_click, e_value = model(x)
    
    assert p_click.shape == (10, 1)
    assert e_value.shape == (10, 1)


def test_mmoe_p_click_bounded():
    model = MMoE(input_dim=1046)
    x = torch.randn(10, 1046)
    p_click, _ = model(x)
    
    assert torch.all(p_click >= 0.0)
    assert torch.all(p_click <= 1.0)


def test_mmoe_e_value_nonneg():
    model = MMoE(input_dim=1046)
    x = torch.randn(10, 1046)
    _, e_value = model(x)
    
    assert torch.all(e_value >= 0.0)


def test_mmoe_return_logits():
    model = MMoE(input_dim=1046)
    x = torch.randn(10, 1046)
    p_click, e_value, logits = model(x, return_logits=True)
    
    assert logits.shape == (10, 1)
    assert torch.allclose(torch.sigmoid(logits), p_click)


def test_single_task_baseline_click():
    model = SingleTaskBaseline(input_dim=1046, task="click")
    x = torch.randn(10, 1046)
    out = model(x)
    
    assert out.shape == (10, 1)
    assert torch.all(out >= 0.0)
    assert torch.all(out <= 1.0)


def test_single_task_baseline_value():
    model = SingleTaskBaseline(input_dim=1046, task="value")
    x = torch.randn(10, 1046)
    out = model(x)
    
    assert out.shape == (10, 1)
    assert torch.all(out >= 0.0)


def test_expert_output_shape():
    expert = Expert(input_dim=512, expert_dim=256)
    x = torch.randn(10, 512)
    out = expert(x)
    assert out.shape == (10, 256)


def test_platt_calibration_identity():
    logits = torch.tensor([-1.0, 0.0, 1.0])
    calibrated = apply_calibration(logits, a=1.0, b=0.0)
    assert torch.allclose(calibrated, torch.sigmoid(logits))


def test_ece_perfect_calibration():
    labels = np.array([0, 0, 1, 1])
    probs = np.array([0.0, 0.0, 1.0, 1.0])
    ece = expected_calibration_error(labels, probs, n_bins=10)
    assert ece == 0.0


def test_feature_builder_dim():
    df = pd.DataFrame({"user_id": [0], "video_id": [0], "label_click": [1], "label_value": [0.7]})
    user_emb = np.random.randn(1, 512).astype(np.float32)
    item_emb = np.random.randn(1, 512).astype(np.float32)
    items_df = pd.DataFrame({"video_id": [0], "duration": [12], "category": ["demo"]}).set_index("video_id")
    
    X, yc, yv = build_ranking_features(df, user_emb, item_emb, items_df)
    
    assert X.shape[1] == 1046 # 512 + 512 + 22
    assert yc.shape == (1,)
    assert yv.shape == (1,)
