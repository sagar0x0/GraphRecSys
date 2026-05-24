from __future__ import annotations

import torch
from torch import nn


class LightGCN(nn.Module):
    """
    Args:
        num_users:   int
        num_items:   int
        emb_dim:     int = 512
        num_layers:  int = 3

    Architecture:
        - user_emb: nn.Embedding(num_users, emb_dim)  — init N(0, 0.1)
        - item_emb: nn.Embedding(num_items, emb_dim)  — init N(0, 0.1)
    """

    def __init__(self, num_users: int, num_items: int, emb_dim: int = 512, num_layers: int = 3) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.emb_dim = emb_dim
        self.num_layers = num_layers
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        self._user_final: torch.Tensor | None = None
        self._item_final: torch.Tensor | None = None

    def _normalized_adj(self, edge_index: torch.Tensor, device: torch.device) -> torch.Tensor:
        users = edge_index[0]
        items = edge_index[1] + self.num_users
        row = torch.cat([users, items]).to(device)
        col = torch.cat([items, users]).to(device)
        values = torch.ones(row.shape[0], dtype=torch.float32, device=device)
        num_nodes = self.num_users + self.num_items
        degree = torch.zeros(num_nodes, dtype=torch.float32, device=device)
        degree.scatter_add_(0, row, values)
        deg_inv_sqrt = degree.clamp(min=1).pow(-0.5)
        norm_values = deg_inv_sqrt[row] * values * deg_inv_sqrt[col]
        return torch.sparse_coo_tensor(
            torch.stack([row, col], dim=0),
            norm_values,
            size=(num_nodes, num_nodes),
            device=device,
        ).coalesce()

    def forward(self, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run LightGCN propagation and return final user/item embeddings."""
        device = self.user_emb.weight.device
        adj = self._normalized_adj(edge_index, device)
        emb = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        layer_embs = [emb]
        for _ in range(self.num_layers):
            emb = torch.sparse.mm(adj, emb)
            layer_embs.append(emb)
        final = torch.stack(layer_embs, dim=0).mean(dim=0)
        user_final, item_final = final[: self.num_users], final[self.num_users :]
        self._user_final = user_final
        self._item_final = item_final
        return user_final, item_final

    def get_user_embedding(self, user_ids: torch.Tensor) -> torch.Tensor:
        """Return final user embeddings when available, otherwise raw embeddings."""
        table = self._user_final if self._user_final is not None else self.user_emb.weight
        return table[user_ids]

    def get_item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        """Return final item embeddings when available, otherwise raw embeddings."""
        table = self._item_final if self._item_final is not None else self.item_emb.weight
        return table[item_ids]


if __name__ == "__main__":
    model = LightGCN(num_users=3, num_items=4, emb_dim=8, num_layers=2)
    edges = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    users, items = model(edges)
    print(users.shape, items.shape)

