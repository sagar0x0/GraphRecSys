from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.ranking.mmoe import MMoE
from src.utils import ensure_dir, resolve_path


def fit_platt_scaling(
    model: MMoE,
    val_loader: DataLoader,
) -> tuple[float, float]:
    """
    Fit logistic regression: p_cal = sigmoid(a * logit + b).
    """
    from scipy.optimize import minimize

    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        for batch in val_loader:
            x = batch[0].to(device)
            y = batch[1].detach().cpu().numpy()
            _, _, logits = model(x, return_logits=True)
            logits_list.append(logits.detach().cpu().numpy().reshape(-1))
            labels_list.append(y.reshape(-1))
    logits_np = np.concatenate(logits_list)
    labels_np = np.concatenate(labels_list)

    def objective(params: np.ndarray) -> float:
        a, b = params
        z = np.clip(a * logits_np + b, -50, 50)
        probs = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-7
        loss = -(labels_np * np.log(probs + eps) + (1 - labels_np) * np.log(1 - probs + eps)).mean()
        return float(loss)

    result = minimize(objective, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
    a, b = result.x
    output_path = resolve_path("configs/calibration.json")
    output_path.write_text(json.dumps({"a": float(a), "b": float(b)}, indent=2), encoding="utf-8")
    return float(a), float(b)


def expected_calibration_error(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for start, end in zip(bins[:-1], bins[1:], strict=False):
        mask = (y_pred >= start) & (y_pred < end if end < 1 else y_pred <= end)
        if not np.any(mask):
            continue
        ece += np.mean(mask) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_pred[mask])))
    return float(ece)


def reliability_diagram(
    y_true: np.ndarray,
    y_pred_uncal: np.ndarray,
    y_pred_cal: np.ndarray,
    n_bins: int = 10,
    save_path: str = "outputs/calibration_curve.png",
) -> None:
    import matplotlib.pyplot as plt

    output_path = resolve_path(save_path)
    ensure_dir(output_path.parent)
    bins = np.linspace(0, 1, n_bins + 1)
    centers = (bins[:-1] + bins[1:]) / 2

    def frac_pos(pred: np.ndarray) -> list[float]:
        vals = []
        for start, end in zip(bins[:-1], bins[1:], strict=False):
            mask = (pred >= start) & (pred < end if end < 1 else pred <= end)
            vals.append(float(np.mean(y_true[mask])) if np.any(mask) else np.nan)
        return vals

    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], "k--", label="perfect")
    plt.plot(centers, frac_pos(y_pred_uncal), marker="o", label="uncalibrated")
    plt.plot(centers, frac_pos(y_pred_cal), marker="o", label="calibrated")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Actual positive fraction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def apply_calibration(
    raw_logits: torch.Tensor,
    a: float,
    b: float,
) -> torch.Tensor:
    """Apply learned Platt scaling at inference time."""
    return torch.sigmoid(a * raw_logits + b)


def main() -> None:
    from src.ranking.train_ranking import _loader
    
    checkpoint_path = resolve_path("checkpoints/mmoe_best.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_cfg = checkpoint.get("config", {}).get("model", {"input_dim": 1046, "expert_dim": 256, "num_experts": 4})
    
    model = MMoE(
        input_dim=int(model_cfg.get("input_dim", 1046)),
        expert_dim=int(model_cfg.get("expert_dim", 256)),
        num_experts=int(model_cfg.get("num_experts", 4)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    
    val_loader = _loader("data/processed/ranking_val.npz", batch_size=2048, shuffle=False)
    
    a, b = fit_platt_scaling(model, val_loader)
    print(f"Fitted Platt scaling params: a={a:.4f}, b={b:.4f}")
    
    # Generate reliability diagram
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        for batch in val_loader:
            x = batch[0].to(device)
            y = batch[1].detach().cpu().numpy()
            _, _, logits = model(x, return_logits=True)
            logits_list.append(logits.detach().cpu().numpy().reshape(-1))
            labels_list.append(y.reshape(-1))
            
    logits_np = np.concatenate(logits_list)
    labels_np = np.concatenate(labels_list)
    
    z_cal = a * logits_np + b
    probs_cal = 1.0 / (1.0 + np.exp(-z_cal))
    probs_uncal = 1.0 / (1.0 + np.exp(-logits_np))
    
    reliability_diagram(labels_np, probs_uncal, probs_cal)
    print("Saved outputs/calibration_curve.png")

if __name__ == "__main__":
    main()
