from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from src.utils import ensure_dir, resolve_path


def _load_json(path: str) -> dict:
    resolved = resolve_path(path)
    if not resolved.exists():
        return {}
    return json.loads(resolved.read_text(encoding="utf-8"))


def generate_results_table() -> pd.DataFrame:
    """
    Collect available metrics and produce the master comparison table.
    """
    ranking = _load_json("outputs/ranking_metrics.json")
    retrieval = _load_json("outputs/retrieval_metrics.json")
    
    # Load faiss benchmark
    latency_p50 = ""
    latency_p99 = ""
    faiss_bench_path = resolve_path("outputs/faiss_benchmark.csv")
    if faiss_bench_path.exists():
        try:
            bench_df = pd.read_csv(faiss_bench_path)
            # Pick nprobe=4 (Kaggle ran with nprobe=4)
            row = bench_df[bench_df["nprobe"] == 4]
            if not row.empty:
                latency_p50 = f"{row.iloc[0]['p50_ms']:.2f}"
                latency_p99 = f"{row.iloc[0]['p99_ms']:.2f}"
        except Exception:
            pass

    # Read ranking ablations
    ablation_auc = ranking.get("ablation_auc_single_click", "")
    if isinstance(ablation_auc, float): ablation_auc = f"{ablation_auc:.4f}"
    auc_click = ranking.get("auc_click", "")
    if isinstance(auc_click, float): auc_click = f"{auc_click:.4f}"
    
    ece_after = ranking.get("ece_after", "")
    if isinstance(ece_after, float): ece_after = f"{ece_after:.4f}"
    
    ablation_mse = ranking.get("ablation_mse_single_value", "")
    if isinstance(ablation_mse, float): ablation_mse = f"{ablation_mse:.4f}"
    mse_value = ranking.get("mse_value", "")
    if isinstance(mse_value, float): mse_value = f"{mse_value:.4f}"
    
    recall_500 = retrieval.get("Recall@500", "")
    if isinstance(recall_500, float): recall_500 = f"{recall_500:.4f}"
    ndcg_10 = retrieval.get("NDCG@10", "")
    if isinstance(ndcg_10, float): ndcg_10 = f"{ndcg_10:.4f}"

    rows = [
        {
            "Metric": "Recall@500",
            "LightGCN + IPS": recall_500,
            "MMoE single-task": "-",
            "MMoE multi-task": "-",
        },
        {
            "Metric": "NDCG@10",
            "LightGCN + IPS": ndcg_10,
            "MMoE single-task": "-",
            "MMoE multi-task": "-",
        },
        {
            "Metric": "AUC (pClick)",
            "LightGCN + IPS": "-",
            "MMoE single-task": ablation_auc,
            "MMoE multi-task": auc_click,
        },
        {
            "Metric": "ECE (after cal.)",
            "LightGCN + IPS": "-",
            "MMoE single-task": "-",
            "MMoE multi-task": ece_after,
        },
        {
            "Metric": "MSE (E-value)",
            "LightGCN + IPS": "-",
            "MMoE single-task": ablation_mse,
            "MMoE multi-task": mse_value,
        },
        {
            "Metric": "p50 latency ms",
            "LightGCN + IPS": latency_p50,
            "MMoE single-task": "-",
            "MMoE multi-task": "-",
        },
        {
            "Metric": "p99 latency ms",
            "LightGCN + IPS": latency_p99,
            "MMoE single-task": "-",
            "MMoE multi-task": "-",
        }
    ]
    table = pd.DataFrame(rows)
    output_dir = ensure_dir("outputs")
    table.to_csv(output_dir / "results_table.csv", index=False)
    (output_dir / "results_table.md").write_text(table.to_markdown(index=False), encoding="utf-8")
    return table

def update_readme() -> None:
    readme_path = resolve_path("README.md")
    if not readme_path.exists():
        return
        
    content = readme_path.read_text(encoding="utf-8")
    
    # Generate the table
    table_md = generate_results_table().to_markdown(index=False)
    
    # Regex to find the Results section and replace the table
    # We look for "## Results\n" followed by some text, and then the table, up to the next "## " header
    pattern = re.compile(r'(## Results\n.*?)(?=\n## |$)', re.DOTALL)
    
    match = pattern.search(content)
    if match:
        section = match.group(1)
        # Find where the table starts (the first line starting with | Metric)
        table_start_idx = section.find("| Metric")
        if table_start_idx != -1:
            new_section = section[:table_start_idx] + table_md + "\n"
            content = content[:match.start()] + new_section + content[match.end():]
            readme_path.write_text(content, encoding="utf-8")
            print("Updated README.md with latest results.")
        else:
            print("Could not find table in Results section.")
    else:
        print("Could not find Results section in README.md.")


if __name__ == "__main__":
    df = generate_results_table()
    print(df.to_markdown(index=False))
    update_readme()
