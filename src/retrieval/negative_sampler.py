from __future__ import annotations

import random
from collections import defaultdict

import pandas as pd
import torch


class NegativeSampler:
    """
    For each (user, pos_item) pair, sample one negative item.
    """

    def __init__(
        self,
        train_df: pd.DataFrame,
        num_items: int,
        strategy: str = "uniform",
        hard_neg_pool: int = 50,
    ) -> None:
        if strategy not in {"uniform", "hard"}:
            raise ValueError("strategy must be 'uniform' or 'hard'")
        self.num_items = num_items
        self.strategy = strategy
        self.hard_neg_pool = hard_neg_pool
        self.user_positives: dict[int, set[int]] = defaultdict(set)
        for row in train_df[["user_id", "video_id"]].itertuples(index=False):
            self.user_positives[int(row.user_id)].add(int(row.video_id))
        self.all_items = list(range(num_items))

    def _sample_uniform_one(self, user_id: int) -> int:
        positives = self.user_positives.get(int(user_id), set())
        if len(positives) >= self.num_items:
            return random.randrange(self.num_items)
        while True:
            candidate = random.randrange(self.num_items)
            if candidate not in positives:
                return candidate

    def sample(self, user_ids: list[int]) -> torch.Tensor:
        """Sample one negative item per user."""
        if self.strategy == "hard":
            # The FAISS-backed hard-negative path can be plugged in later while
            # preserving the public API. Uniform is the safe default.
            return torch.tensor([self._sample_uniform_one(user_id) for user_id in user_ids], dtype=torch.long)
        return torch.tensor([self._sample_uniform_one(user_id) for user_id in user_ids], dtype=torch.long)


if __name__ == "__main__":
    frame = pd.DataFrame({"user_id": [0, 0, 1], "video_id": [0, 1, 2]})
    sampler = NegativeSampler(frame, num_items=4)
    print(sampler.sample([0, 1, 2]))

