from __future__ import annotations

import torch
import torch.nn.functional as F


def bpr_loss_with_ips(
    user_emb: torch.Tensor,
    pos_item_emb: torch.Tensor,
    neg_item_emb: torch.Tensor,
    ips_weights: torch.Tensor,
    l2_reg: float = 1e-4,
) -> torch.Tensor:
    """
    BPR loss:
      pos_score = sum(user_emb * pos_item_emb, dim=-1)
      neg_score = sum(user_emb * neg_item_emb, dim=-1)
      loss = -mean( ips_weights * log(sigmoid(pos_score - neg_score)) )
           + l2_reg * (||user_emb||^2 + ||pos_item_emb||^2 + ||neg_item_emb||^2)

    Returns scalar loss tensor.
    """
    pos_score = torch.sum(user_emb * pos_item_emb, dim=-1)
    neg_score = torch.sum(user_emb * neg_item_emb, dim=-1)
    ips_weights = ips_weights.to(user_emb.device).float()
    ranking_loss = -(ips_weights * F.logsigmoid(pos_score - neg_score)).mean()
    reg = (user_emb.pow(2).mean() + pos_item_emb.pow(2).mean() + neg_item_emb.pow(2).mean())
    return ranking_loss + l2_reg * reg


if __name__ == "__main__":
    u = torch.randn(4, 8)
    pos = u + 0.1 * torch.randn(4, 8)
    neg = torch.randn(4, 8)
    print(float(bpr_loss_with_ips(u, pos, neg, torch.ones(4))))

