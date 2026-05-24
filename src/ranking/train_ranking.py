from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import mean_squared_error, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.ranking.mmoe import MMoE, SingleTaskBaseline
from src.utils import ensure_dir, load_yaml, resolve_path


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _loader(path: str, batch_size: int, shuffle: bool) -> DataLoader:
    data = np.load(resolve_path(path))
    dataset = TensorDataset(
        torch.tensor(data["X"], dtype=torch.float32),
        torch.tensor(data["y_click"], dtype=torch.float32).reshape(-1, 1),
        torch.tensor(data["y_value"], dtype=torch.float32).reshape(-1, 1),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _evaluate(model: MMoE, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    y_true: list[np.ndarray] = []
    p_true: list[np.ndarray] = []
    y_val: list[np.ndarray] = []
    p_val: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for x, yc, yv in loader:
            p_click, e_value = model(x.to(device))
            y_true.append(yc.numpy().reshape(-1))
            p_true.append(p_click.cpu().numpy().reshape(-1))
            y_val.append(yv.numpy().reshape(-1))
            p_val.append(e_value.cpu().numpy().reshape(-1))
    y_np = np.concatenate(y_true)
    p_np = np.concatenate(p_true)
    auc = float(roc_auc_score(y_np, p_np)) if len(np.unique(y_np)) > 1 else 0.5
    mse = float(mean_squared_error(np.concatenate(y_val), np.concatenate(p_val)))
    return auc, mse


def train_mmoe(config: dict) -> MMoE:
    """
    Train MMoE ranker and save the best model by validation AUC.
    """
    try:
        import mlflow
    except ImportError:
        mlflow = None

    processed_dir = resolve_path(config.get("paths", {}).get("processed_dir", "data/processed"))
    checkpoint_dir = ensure_dir(config.get("paths", {}).get("checkpoint_dir", "checkpoints"))
    train_cfg = config["training"]
    model_cfg = config["model"]
    device = _device(train_cfg.get("device", "auto"))
    batch_size = int(train_cfg["batch_size"])
    train_loader = _loader(str(processed_dir / "ranking_train.npz"), batch_size, shuffle=True)
    val_loader = _loader(str(processed_dir / "ranking_val.npz"), batch_size, shuffle=False)

    model = MMoE(
        input_dim=int(model_cfg["input_dim"]),
        expert_dim=int(model_cfg["expert_dim"]),
        num_experts=int(model_cfg["num_experts"]),
        bottom_dim=int(model_cfg.get("bottom_hidden", [1024, 512])[-1]),
        tower_dims=list(model_cfg.get("tower_hidden", [128])),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(train_cfg["epochs"]))
    loss_weights = train_cfg.get("loss_weights", {"click": 1.0, "value": 0.5})

    if mlflow is not None:
        mlflow.start_run(run_name="mmoe")
    best_auc = -1.0
    patience = 0
    for epoch in range(int(train_cfg["epochs"])):
        model.train()
        losses: list[float] = []
        for x, y_click, y_value in train_loader:
            x, y_click, y_value = x.to(device), y_click.to(device), y_value.to(device)
            p_click, e_value = model(x)
            loss = float(loss_weights["click"]) * F.binary_cross_entropy(p_click, y_click)
            loss = loss + float(loss_weights["value"]) * F.mse_loss(e_value, y_value)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        auc, mse = _evaluate(model, val_loader, device)
        if mlflow is not None:
            mlflow.log_metric("train_loss", float(np.mean(losses)), step=epoch)
            mlflow.log_metric("val_AUC", auc, step=epoch)
            mlflow.log_metric("val_MSE", mse, step=epoch)
        if auc > best_auc:
            best_auc = auc
            patience = 0
            torch.save({"model_state_dict": model.state_dict(), "config": config}, checkpoint_dir / "mmoe_best.pt")
        else:
            patience += 1
            if patience >= int(train_cfg["early_stop_patience"]):
                break
    if mlflow is not None:
        mlflow.end_run()
    return model


def train_single_task(config: dict, task: str) -> SingleTaskBaseline:
    processed_dir = resolve_path(config.get("paths", {}).get("processed_dir", "data/processed"))
    checkpoint_dir = ensure_dir(config.get("paths", {}).get("checkpoint_dir", "checkpoints"))
    train_cfg = config["training"]
    device = _device(train_cfg.get("device", "auto"))
    loader = _loader(str(processed_dir / "ranking_train.npz"), int(train_cfg["batch_size"]), shuffle=True)
    model = SingleTaskBaseline(input_dim=int(config["model"]["input_dim"]), task=task).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]))
    for _ in range(int(train_cfg["epochs"])):
        for x, y_click, y_value in loader:
            target = y_click if task == "click" else y_value
            pred = model(x.to(device))
            target = target.to(device)
            loss = F.binary_cross_entropy(pred, target) if task == "click" else F.mse_loss(pred, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    torch.save({"model_state_dict": model.state_dict(), "config": config, "task": task}, checkpoint_dir / f"single_task_{task}.pt")
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MMoE ranking model.")
    parser.add_argument("--config", default="configs/ranking.yaml")
    parser.add_argument("--single_task", choices=["click", "value"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    if args.single_task:
        train_single_task(config, args.single_task)
    else:
        train_mmoe(config)


if __name__ == "__main__":
    main()

