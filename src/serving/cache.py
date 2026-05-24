from __future__ import annotations

import numpy as np


class EmbeddingCache:
    """Redis-backed cache for user embeddings."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        embedding_dim: int = 512,
        dtype: str = "float32",
    ) -> None:
        import redis

        self.client = redis.Redis(host=host, port=port, decode_responses=False)
        self.embedding_dim = embedding_dim
        self.dtype = np.dtype(dtype)

    def _key(self, user_id: int) -> str:
        return f"user_emb:{user_id}"

    def get(self, user_id: int) -> np.ndarray | None:
        payload = self.client.get(self._key(user_id))
        if payload is None:
            return None
        return np.frombuffer(payload, dtype=self.dtype).reshape(self.embedding_dim)

    def set(self, user_id: int, embedding: np.ndarray, ttl: int = 3600) -> None:
        array = np.asarray(embedding, dtype=self.dtype).reshape(self.embedding_dim)
        self.client.setex(self._key(user_id), ttl, array.tobytes())

    def exists(self, user_id: int) -> bool:
        return bool(self.client.exists(self._key(user_id)))

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:
            return False

