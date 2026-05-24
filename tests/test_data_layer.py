from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.loader import load_item_features, load_kuairec
from src.data.propensity import estimate_propensity, get_ips_weight
from src.data.splits import deterministic_split, temporal_split


def _interaction_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [0, 0, 1, 1, 2],
            "video_id": [0, 1, 0, 2, 2],
            "watch_ratio": [0.2, 0.5, 1.25, 0.0, 2.0],
            "like": [0, 1, 1, 0, 1],
            "follow": [0, 0, 1, 0, 1],
            "comment": [0, 0, 0, 1, 1],
            "forward": [0, 1, 0, 0, 1],
            "timestamp": pd.date_range("2024-01-01", periods=5, freq="h"),
        }
    )


def test_load_kuairec_adds_labels(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _interaction_frame().to_csv(raw_dir / "small_matrix.csv", index=False)

    loaded = load_kuairec(str(raw_dir))

    assert loaded["label_click"].tolist() == [0, 1, 1, 0, 1]
    np.testing.assert_allclose(loaded["label_value"], np.log1p(loaded["watch_ratio"]))
    assert pd.api.types.is_datetime64_any_dtype(loaded["timestamp"])


def test_load_kuairec_rejects_missing_columns(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _interaction_frame().drop(columns=["user_id"]).to_csv(raw_dir / "small_matrix.csv", index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_kuairec(str(raw_dir))


def test_load_item_features_normalizes_columns(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pd.DataFrame(
        {
            "item_id": [2, 1],
            "category_id": ["sports", "music"],
            "video_duration": [12.5, None],
            "upload_time": ["2024-01-02", "2024-01-01"],
        }
    ).to_csv(raw_dir / "video_features.csv", index=False)

    features = load_item_features(str(raw_dir))

    assert list(features.index) == [1, 2]
    assert set(["category", "duration", "upload_time"]).issubset(features.columns)
    assert features.loc[1, "duration"] == 0


def test_temporal_split_preserves_order() -> None:
    df = _interaction_frame()
    train, val, test = temporal_split(df, train_frac=0.6, val_frac=0.2)

    assert len(train) == 3
    assert len(val) == 1
    assert len(test) == 1
    assert train["timestamp"].max() <= val["timestamp"].min()
    assert val["timestamp"].max() <= test["timestamp"].min()


def test_temporal_split_requires_timestamp() -> None:
    with pytest.raises(ValueError, match="timestamp"):
        temporal_split(_interaction_frame().drop(columns=["timestamp"]))


def test_deterministic_split_is_stable() -> None:
    df = _interaction_frame().sample(frac=1.0, random_state=7)
    first = deterministic_split(df, train_frac=0.6, val_frac=0.2)
    second = deterministic_split(df, train_frac=0.6, val_frac=0.2)

    assert [part[["user_id", "video_id"]].values.tolist() for part in first] == [
        part[["user_id", "video_id"]].values.tolist() for part in second
    ]


def test_estimate_propensity_and_ips_weights() -> None:
    propensity = estimate_propensity(_interaction_frame())

    assert propensity.loc[0] == 1.0
    assert propensity.min() >= 0.01
    assert propensity.max() <= 1.0

    weights = get_ips_weight(torch.tensor([0, 1, 99]), propensity.to_dict(), clip_max=3.0)
    assert weights.dtype == torch.float32
    assert weights.device.type == "cpu"
    assert weights.tolist() == [1.0, 2.0, 1.0]


def test_build_graph_shapes() -> None:
    pytest.importorskip("torch_geometric")
    from src.data.graph_builder import build_graph

    graph = build_graph(_interaction_frame())

    assert graph["user"].num_nodes == 3
    assert graph["item"].num_nodes == 3
    assert graph["user", "interacts", "item"].edge_index.shape == (2, 5)
    assert graph["item", "interacts_rev", "user"].edge_index.shape == (2, 5)
    assert float(graph["user", "interacts", "item"].edge_weight.max()) == 1.0

