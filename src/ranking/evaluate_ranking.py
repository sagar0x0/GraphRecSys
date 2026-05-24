from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.ranking.calibration import apply_calibration, expected_calibration_error
from src.ranking.mmoe import MMoE
from src.utils import ensure_dir


def evaluate_ranking(
    model: MMoE,
    test_loader: DataLoader,
    calibration_params: tuple[float, float],
) -> dict[str, float]:
    """
    Return ranking classification, regression, and calibration metrics.
    """
    from sklearn.metrics import mean_squared_error, roc_auc_score

    y_clicks: list[np.ndarray] = []
    pred_clicks: list[np.ndarray] = []
    pred_clicks_cal: list[np.ndarray] = []
    y_values: list[np.ndarray] = []
    pred_values: list[np.ndarray] = []
    a, b = calibration_params
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            x = batch[0].to(device)
            y_click = batch[1].detach().cpu().numpy().reshape(-1)
            y_value = batch[2].detach().cpu().numpy().reshape(-1)
            p_click, e_value, logits = model(x, return_logits=True)
            p_cal = apply_calibration(logits, a, b)
            y_clicks.append(y_click)
            y_values.append(y_value)
            pred_clicks.append(p_click.detach().cpu().numpy().reshape(-1))
            pred_clicks_cal.append(p_cal.detach().cpu().numpy().reshape(-1))
            pred_values.append(e_value.detach().cpu().numpy().reshape(-1))

    y_click_np = np.concatenate(y_clicks)
    pred_click_np = np.concatenate(pred_clicks)
    pred_click_cal_np = np.concatenate(pred_clicks_cal)
    y_value_np = np.concatenate(y_values)
    pred_value_np = np.concatenate(pred_values)
    mse = float(mean_squared_error(y_value_np, pred_value_np))
    metrics = {
        "auc_click": float(roc_auc_score(y_click_np, pred_click_np)) if len(np.unique(y_click_np)) > 1 else 0.5,
        "auc_click_cal": float(roc_auc_score(y_click_np, pred_click_cal_np)) if len(np.unique(y_click_np)) > 1 else 0.5,
        "ece_before": expected_calibration_error(y_click_np, pred_click_np),
        "ece_after": expected_calibration_error(y_click_np, pred_click_cal_np),
        "mse_value": mse,
        "rmse_value": float(np.sqrt(mse)),
        "ablation_auc_single_click": float("nan"),
        "ablation_mse_single_value": float("nan"),
        "mmoe_vs_single_auc_delta": float("nan"),
    }
    return metrics

def main() -> None:
    from src.ranking.train_ranking import _loader
    from src.ranking.mmoe import SingleTaskBaseline
    from sklearn.metrics import roc_auc_score, mean_squared_error
    from src.utils import resolve_path
    
    # Load MMoE
    checkpoint_path = resolve_path("checkpoints/mmoe_best.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_cfg = checkpoint.get("config", {}).get("model", {"input_dim": 1046, "expert_dim": 256, "num_experts": 4})
    
    model = MMoE(
        input_dim=int(model_cfg.get("input_dim", 1046)),
        expert_dim=int(model_cfg.get("expert_dim", 256)),
        num_experts=int(model_cfg.get("num_experts", 4)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    
    test_loader = _loader("data/processed/ranking_test.npz", batch_size=2048, shuffle=False)
    
    cal_path = resolve_path("configs/calibration.json")
    if cal_path.exists():
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
        calibration_params = (cal_data["a"], cal_data["b"])
    else:
        calibration_params = (1.0, 0.0)
        
    metrics = evaluate_ranking(model, test_loader, calibration_params)
    
    # Single task baselines
    input_dim = int(model_cfg.get("input_dim", 1046))
    single_click_path = resolve_path("checkpoints/single_task_click.pt")
    single_value_path = resolve_path("checkpoints/single_task_value.pt")
    
    device = next(model.parameters()).device
    if single_click_path.exists():
        sc_model = SingleTaskBaseline(input_dim=input_dim, task="click").to(device)
        sc_model.load_state_dict(torch.load(single_click_path, map_location=device)["model_state_dict"])
        sc_model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for batch in test_loader:
                y_true.append(batch[1].cpu().numpy().reshape(-1))
                y_pred.append(sc_model(batch[0].to(device)).cpu().numpy().reshape(-1))
        sc_auc = float(roc_auc_score(np.concatenate(y_true), np.concatenate(y_pred)))
        metrics["ablation_auc_single_click"] = sc_auc
        metrics["mmoe_vs_single_auc_delta"] = metrics["auc_click"] - sc_auc
        
    if single_value_path.exists():
        sv_model = SingleTaskBaseline(input_dim=input_dim, task="value").to(device)
        sv_model.load_state_dict(torch.load(single_value_path, map_location=device)["model_state_dict"])
        sv_model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for batch in test_loader:
                y_true.append(batch[2].cpu().numpy().reshape(-1))
                y_pred.append(sv_model(batch[0].to(device)).cpu().numpy().reshape(-1))
        sv_mse = float(mean_squared_error(np.concatenate(y_true), np.concatenate(y_pred)))
        metrics["ablation_mse_single_value"] = sv_mse
        
    output_dir = ensure_dir("outputs")
    (output_dir / "ranking_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Saved ranking metrics to outputs/ranking_metrics.json:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

if __name__ == "__main__":
    main()
