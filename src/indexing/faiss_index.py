from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.utils import ensure_dir, resolve_path


def _safe_index_type(index_type: str, num_vectors: int) -> str:
    if num_vectors < 10_000 and index_type.startswith("IVF"):
        nlist = max(1, min(32, int(np.sqrt(num_vectors))))
        return f"IVF{nlist},Flat"
    return index_type


def build_faiss_index(
    item_embeddings: np.ndarray,
    index_type: str = "IVF256,PQ32",
    save_path: str | None = "data/processed/faiss_index.bin",
) -> object:
    """
    Build, train, populate, and optionally save a FAISS index.

    Args:
        item_embeddings: 2-D array of item vectors.
        index_type: FAISS index factory string.
        save_path: Where to persist the index. Pass ``None`` to skip saving
            (useful for benchmarks that should not overwrite the production index).
    """
    import faiss

    vectors = np.asarray(item_embeddings, dtype="float32").copy()
    if vectors.ndim != 2:
        raise ValueError("item_embeddings must be a 2D array")
    faiss.normalize_L2(vectors)
    dim = vectors.shape[1]
    effective_index_type = _safe_index_type(index_type, len(vectors))
    index = faiss.index_factory(dim, effective_index_type, faiss.METRIC_INNER_PRODUCT)
    if not index.is_trained:
        index.train(vectors)
    index.add(vectors)
    if save_path is not None:
        output_path = resolve_path(save_path)
        ensure_dir(str(output_path.parent))
        faiss.write_index(index, str(output_path))
    return index


def query_faiss(
    index: object,
    user_embedding: np.ndarray,
    top_k: int = 500,
    nprobe: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (distances, item_ids) arrays of shape [top_k]."""
    import faiss

    query = np.asarray(user_embedding, dtype="float32").reshape(1, -1).copy()
    faiss.normalize_L2(query)
    if hasattr(index, "nprobe"):
        index.nprobe = nprobe
    distances, item_ids = index.search(query, top_k)
    return distances[0], item_ids[0]


def load_faiss_index(path: str) -> object:
    """Load saved index from disk."""
    import faiss

    return faiss.read_index(str(resolve_path(path)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FAISS index from item embeddings.")
    parser.add_argument("--embeddings", default="data/processed/item_embeddings.npy")
    parser.add_argument("--index_type", default="IVF256,PQ32")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    embeddings = np.load(resolve_path(args.embeddings))
    index = build_faiss_index(embeddings, index_type=args.index_type)
    print(f"built FAISS index with ntotal={index.ntotal}")


if __name__ == "__main__":
    main()

