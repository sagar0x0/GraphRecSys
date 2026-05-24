import os
import subprocess
import sys
from pathlib import Path

def run_step(name, command, expected_output=None):
    print(f"\n=== {name} ===")
    if expected_output and Path(expected_output).exists():
        print(f"Skipping: {expected_output} already exists.")
        return
    
    print(f"Running: {command}")
    result = subprocess.run(command, shell=True)
    if result.returncode != 0:
        print(f"\nError in {name}. Exiting.")
        sys.exit(result.returncode)
    else:
        print(f"Successfully completed {name}.")

def main():
    # Set environment variables
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["PYTHONPATH"] = "."
    
    # 1. Data Download
    run_step(
        "Step 1: Download KuaiRec",
        "python data/download.py --output_dir data/raw/",
        "data/raw/small_matrix.csv"
    )
    
    # 2. Preprocess + split
    run_step(
        "Step 2: Preprocess + split",
        "python -m src.data.splits --allow_no_timestamp && python -m src.data.graph_builder && python -m src.data.propensity",
        "data/processed/train_interactions.parquet"
    )
    
    # 3. Train LightGCN (with IPS)
    run_step(
        "Step 3: Train LightGCN (with IPS)",
        "python -m src.retrieval.train_retrieval --config configs/retrieval.yaml",
        "checkpoints/lightgcn_best.pt"
    )
    
    # 4. Train LightGCN baseline (no IPS)
    run_step(
        "Step 4: Train LightGCN baseline (no IPS)",
        "python -m src.retrieval.train_retrieval --config configs/retrieval.yaml --no_ips",
        "checkpoints/lightgcn_best_no_ips.pt"
    )
    
    # 5. Build FAISS index
    run_step(
        "Step 5: Build FAISS index",
        "python -m src.indexing.faiss_index"
    )
    
    # 6. Latency benchmark
    run_step(
        "Step 6: Latency benchmark",
        "python -m src.indexing.benchmark",
        "outputs/faiss_benchmark.csv"
    )
    
    # 7. Build ranking features
    run_step(
        "Step 7: Build ranking features",
        "python -m src.ranking.feature_builder",
        "data/processed/ranking_train.npz"
    )
    
    # 8. Train MMoE
    run_step(
        "Step 8: Train MMoE",
        "python -m src.ranking.train_ranking --config configs/ranking.yaml",
        "checkpoints/mmoe_best.pt"
    )
    
    # 9. Train single-task baselines (ablation)
    run_step(
        "Step 9a: Train single-task baselines (click)",
        "python -m src.ranking.train_ranking --config configs/ranking.yaml --single_task click",
        "checkpoints/single_task_click.pt"
    )
    run_step(
        "Step 9b: Train single-task baselines (value)",
        "python -m src.ranking.train_ranking --config configs/ranking.yaml --single_task value",
        "checkpoints/single_task_value.pt"
    )
    
    # 10. Calibration
    run_step(
        "Step 10: Calibration",
        "python -m src.ranking.calibration",
        "outputs/calibration_curve.png"
    )
    
    # 11. Evaluate retrieval
    run_step(
        "Step 11: Evaluate retrieval",
        "python -m src.retrieval.evaluate_retrieval",
        "outputs/retrieval_metrics.json"
    )
    
    # 12. Evaluate ranking
    run_step(
        "Step 12: Evaluate ranking",
        "python -m src.ranking.evaluate_ranking",
        "outputs/ranking_metrics.json"
    )
    
    # 13. Run mock A/B simulation
    run_step(
        "Step 13: Run mock A/B simulation",
        "python -m src.evaluation.ab_simulation",
        "outputs/ab_simulation.csv"
    )
    
    # 14. Generate Pareto curve
    run_step(
        "Step 14: Generate Pareto curve",
        "python -m src.evaluation.pareto",
        "outputs/pareto_frontier.csv"
    )
    
    # 15. Generate final results table
    run_step(
        "Step 15: Generate final results table",
        "python -m src.evaluation.report",
        "outputs/results_table.csv"
    )
    
    print("\n=== Pipeline complete ===")

if __name__ == "__main__":
    main()
