from __future__ import annotations

import pandas as pd

from src.utils import ensure_dir


def compute_pareto_frontier(
    results_df: pd.DataFrame,
    x_col: str = "mean_ctr",
    y_col: str = "mean_gmv",
) -> pd.DataFrame:
    """
    Identify Pareto-optimal configs.
    """
    is_pareto = []
    for _, row in results_df.iterrows():
        dominated = (
            (results_df[x_col] >= row[x_col])
            & (results_df[y_col] >= row[y_col])
            & ((results_df[x_col] > row[x_col]) | (results_df[y_col] > row[y_col]))
        ).any()
        is_pareto.append(not bool(dominated))
    out = results_df.copy()
    out["is_pareto"] = is_pareto
    pareto = out[out["is_pareto"]].sort_values([x_col, y_col])
    pareto.to_csv(ensure_dir("outputs") / "pareto_frontier.csv", index=False)
    return pareto


def plot_pareto_curve(
    results_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    save_path: str = "outputs/pareto_curve.png",
) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 5))
    plt.scatter(results_df["mean_ctr"], results_df["mean_gmv"], label="configs")
    for _, row in results_df.iterrows():
        plt.annotate(row["config_name"], (row["mean_ctr"], row["mean_gmv"]), fontsize=8)
    plt.plot(pareto_df["mean_ctr"], pareto_df["mean_gmv"], marker="o", label="Pareto frontier")
    plt.xlabel("Mean CTR")
    plt.ylabel("Mean GMV proxy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def main() -> None:
    from src.utils import resolve_path
    
    ab_sim_path = resolve_path("outputs/ab_simulation.csv")
    if not ab_sim_path.exists():
        print(f"File not found: {ab_sim_path}. Run ab_simulation.py first.")
        return
        
    df = pd.read_csv(ab_sim_path)
    pareto_df = compute_pareto_frontier(df)
    
    plot_pareto_curve(df, pareto_df, save_path=str(resolve_path("outputs/pareto_curve.png")))
    print("Saved Pareto frontier to outputs/pareto_frontier.csv")
    print("Saved Pareto curve plot to outputs/pareto_curve.png")

if __name__ == "__main__":
    main()
