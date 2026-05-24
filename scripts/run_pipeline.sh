#!/bin/bash
set -e

export KMP_DUPLICATE_LIB_OK=TRUE

echo "=== Step 1: Download KuaiRec ==="
python data/download.py --output_dir data/raw/

echo "=== Step 2: Preprocess + split ==="
python -m src.data.splits --allow_no_timestamp
python -m src.data.graph_builder
python -m src.data.propensity

echo "=== Step 3: Train LightGCN (with IPS) ==="
python -m src.retrieval.train_retrieval --config configs/retrieval.yaml

echo "=== Step 4: Train LightGCN baseline (no IPS) ==="
python -m src.retrieval.train_retrieval --config configs/retrieval.yaml --no_ips

echo "=== Step 5: Build FAISS index ==="
python -m src.indexing.faiss_index

echo "=== Step 6: Latency benchmark ==="
python -m src.indexing.benchmark

echo "=== Step 7: Build ranking features ==="
python -m src.ranking.feature_builder

echo "=== Step 8: Train MMoE ==="
python -m src.ranking.train_ranking --config configs/ranking.yaml

echo "=== Step 9: Train single-task baselines (ablation) ==="
python -m src.ranking.train_ranking --config configs/ranking.yaml --single_task click
python -m src.ranking.train_ranking --config configs/ranking.yaml --single_task value

echo "=== Step 10: Calibration ==="
python -m src.ranking.calibration

echo "=== Step 11: Evaluate retrieval ==="
python -m src.retrieval.evaluate_retrieval

echo "=== Step 12: Evaluate ranking ==="
python -m src.ranking.evaluate_ranking

echo "=== Step 13: Run mock A/B simulation ==="
python -m src.evaluation.ab_simulation

echo "=== Step 14: Generate Pareto curve ==="
python -m src.evaluation.pareto

echo "=== Step 15: Generate final results table ==="
python -m src.evaluation.report

echo "=== Pipeline complete ==="
