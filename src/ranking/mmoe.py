from __future__ import annotations

import torch
from torch import nn


class Expert(nn.Module):
    """Single expert network."""

    def __init__(self, input_dim: int = 512, expert_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, expert_dim),
            nn.ReLU(),
            nn.Linear(expert_dim, expert_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MMoE(nn.Module):
    """Multi-gate mixture-of-experts ranking model."""

    def __init__(
        self,
        input_dim: int = 1046,
        expert_dim: int = 256,
        num_experts: int = 4,
        bottom_dim: int = 512,
        tower_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        tower_dims = tower_dims or [128]
        self.shared_bottom = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, bottom_dim),
            nn.ReLU(),
        )
        self.experts = nn.ModuleList([Expert(bottom_dim, expert_dim) for _ in range(num_experts)])
        self.click_gate = nn.Linear(bottom_dim, num_experts)
        self.value_gate = nn.Linear(bottom_dim, num_experts)
        hidden = tower_dims[0]
        self.click_hidden = nn.Sequential(nn.Linear(expert_dim, hidden), nn.ReLU())
        self.click_output = nn.Linear(hidden, 1)
        self.value_tower = nn.Sequential(
            nn.Linear(expert_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Softplus(),
        )

    def _mix(self, h: torch.Tensor, gate: nn.Linear) -> torch.Tensor:
        expert_outputs = torch.stack([expert(h) for expert in self.experts], dim=1)
        weights = torch.softmax(gate(h), dim=1).unsqueeze(-1)
        return torch.sum(weights * expert_outputs, dim=1)

    def forward(self, x: torch.Tensor, return_logits: bool = False) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.shared_bottom(x)
        click_mix = self._mix(h, self.click_gate)
        value_mix = self._mix(h, self.value_gate)
        click_logits = self.click_output(self.click_hidden(click_mix))
        p_click = torch.sigmoid(click_logits)
        e_value = self.value_tower(value_mix)
        if return_logits:
            return p_click, e_value, click_logits
        return p_click, e_value


class SingleTaskBaseline(nn.Module):
    """Ablation baseline with comparable depth for one task."""

    def __init__(self, input_dim: int = 1046, expert_dim: int = 256, task: str = "click") -> None:
        super().__init__()
        if task not in {"click", "value"}:
            raise ValueError("task must be 'click' or 'value'")
        self.task = task
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, expert_dim),
            nn.ReLU(),
            nn.Linear(expert_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        self.value_activation = nn.Softplus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(x)
        if self.task == "click":
            return torch.sigmoid(logits)
        return self.value_activation(logits)


if __name__ == "__main__":
    model = MMoE()
    out = model(torch.randn(2, 1046))
    print(out[0].shape, out[1].shape)

