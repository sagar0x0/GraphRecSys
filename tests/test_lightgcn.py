from __future__ import annotations

import pytest
import torch
import numpy as np

from src.retrieval.lightgcn import LightGCN
from src.retrieval.bpr_loss import bpr_loss_with_ips
from src.retrieval.negative_sampler import NegativeSampler
import pandas as pd


def test_forward_shape():
    model = LightGCN(num_users=10, num_items=20, emb_dim=32, num_layers=2)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    user_emb, item_emb = model(edge_index)
    
    assert user_emb.shape == (10, 32)
    assert item_emb.shape == (20, 32)


def test_embeddings_change_after_backward():
    model = LightGCN(num_users=10, num_items=20, emb_dim=32, num_layers=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    
    initial_user_weights = model.user_emb.weight.clone().detach()
    
    user_emb, item_emb = model(edge_index)
    loss = user_emb.sum() + item_emb.sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    assert not torch.allclose(model.user_emb.weight, initial_user_weights)


def test_get_user_item_embedding():
    model = LightGCN(num_users=10, num_items=20, emb_dim=32, num_layers=2)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    
    user_out, item_out = model(edge_index)
    
    user_ids = torch.tensor([0, 1], dtype=torch.long)
    user_sliced = model.get_user_embedding(user_ids)
    assert torch.allclose(user_sliced, user_out[user_ids])
    
    item_ids = torch.tensor([1, 3], dtype=torch.long)
    item_sliced = model.get_item_embedding(item_ids)
    assert torch.allclose(item_sliced, item_out[item_ids])


def test_normalized_adj_symmetry():
    model = LightGCN(num_users=3, num_items=3, emb_dim=8, num_layers=1)
    edge_index = torch.tensor([[0, 1], [0, 2]], dtype=torch.long)
    adj = model._normalized_adj(edge_index, model.user_emb.weight.device).to_dense()
    assert torch.allclose(adj, adj.T)


def test_bpr_loss_positive_for_wrong_scores():
    user_emb = torch.tensor([[1.0, 1.0]])
    pos_item_emb = torch.tensor([[-1.0, -1.0]]) # Very different from user -> score is -2
    neg_item_emb = torch.tensor([[1.0, 1.0]])   # Very similar to user -> score is 2
    ips_weights = torch.tensor([1.0])
    
    loss = bpr_loss_with_ips(user_emb, pos_item_emb, neg_item_emb, ips_weights, l2_reg=0.0)
    assert loss.item() > 0.0


def test_bpr_loss_near_zero_for_correct_scores():
    user_emb = torch.tensor([[1.0, 1.0]])
    pos_item_emb = torch.tensor([[1.0, 1.0]])   # Similar -> score is 2
    neg_item_emb = torch.tensor([[-1.0, -1.0]]) # Different -> score is -2
    ips_weights = torch.tensor([1.0])
    
    loss = bpr_loss_with_ips(user_emb, pos_item_emb, neg_item_emb, ips_weights, l2_reg=0.0)
    # Log sigmoid of (2 - (-2)) = log sigmoid(4) ~ 0.018
    assert loss.item() < 0.1


def test_negative_sampler_excludes_positives():
    train_df = pd.DataFrame({
        "user_id": [0, 0, 1],
        "video_id": [0, 1, 2]
    })
    sampler = NegativeSampler(train_df, num_items=5, strategy="uniform")
    negatives = sampler.sample([0, 0, 1])
    
    negatives = negatives.cpu().numpy()
    assert negatives[0] not in [0, 1]
    assert negatives[1] not in [0, 1]
    assert negatives[2] != 2
