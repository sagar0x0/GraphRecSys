from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.indexing.faiss_index import build_faiss_index, query_faiss
from src.utils import ensure_dir


def run_latency_benchmark(
    index_sizes: list[int] = [10_000, 100_000, 1_000_000],
    emb_dim: int = 512,
    top_k: int = 500,
    nprobe_values: list[int] = [8, 16, 32, 64],
    num_queries: int = 1000,
) -> pd.DataFrame:
    """
    Benchmark p50/p95/p99 query latency over synthetic vectors.
    """
    rows: list[dict[str, float | int]] = []
    rng = np.random.default_rng(42)
    for index_size in index_sizes:
        vectors = rng.normal(size=(index_size, emb_dim)).astype("float32")
        index = build_faiss_index(vectors, save_path=None)
        queries = rng.normal(size=(num_queries, emb_dim)).astype("float32")
        for nprobe in nprobe_values:
            latencies = []
            for query in queries:
                start = time.perf_counter()
                query_faiss(index, query, top_k=top_k, nprobe=nprobe)
                latencies.append((time.perf_counter() - start) * 1000)
            rows.append(
                {
                    "index_size": index_size,
                    "nprobe": nprobe,
                    "p50_ms": float(np.percentile(latencies, 50)),
                    "p95_ms": float(np.percentile(latencies, 95)),
                    "p99_ms": float(np.percentile(latencies, 99)),
                    "recall_at_10": np.nan,
                }
            )
    result = pd.DataFrame(rows)
    output_dir = ensure_dir("outputs")
    result.to_csv(output_dir / "faiss_benchmark.csv", index=False)
    return result


if __name__ == "__main__":
    print(run_latency_benchmark(index_sizes=[1_000], emb_dim=64, top_k=20, nprobe_values=[4], num_queries=10))

