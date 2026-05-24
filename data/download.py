from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_DATASET = "hiiamkik/kuai-rec-data"


def _write_dataset_tables(dataset_name: str, output_dir: Path, force: bool) -> list[Path]:
    try:
        from huggingface_hub import hf_hub_download
        import shutil
        import gzip
    except ImportError as exc:
        raise RuntimeError(
            "The huggingface_hub package is required to download KuaiRec. "
            "Install dependencies with `pip install huggingface_hub`."
        ) from exc

    written: list[Path] = []
    
    # Download small matrix
    try:
        small_matrix_path = hf_hub_download(repo_id=dataset_name, repo_type="dataset", filename="small_matrix.csv.gz")
        out_small = output_dir / "small_matrix.csv"
        if not out_small.exists() or force:
            with gzip.open(small_matrix_path, 'rb') as f_in:
                with open(out_small, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
        written.append(out_small)
    except Exception as e:
        print(f"Failed to download small_matrix: {e}")
        
    # Download item features
    try:
        item_feat_path = hf_hub_download(repo_id=dataset_name, repo_type="dataset", filename="item_daily_features.csv.gz")
        out_item = output_dir / "video_features.csv"
        if not out_item.exists() or force:
            with gzip.open(item_feat_path, 'rb') as f_in:
                with open(out_item, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
        written.append(out_item)
    except Exception as e:
        print(f"Failed to download item_features: {e}")
        
    return written


def _manifest(paths: Iterable[Path]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for path in paths:
        try:
            row_count = sum(1 for _ in path.open("r", encoding="utf-8")) - 1
        except UnicodeDecodeError:
            row_count = None
        rows.append({"file": str(path), "rows": row_count, "bytes": path.stat().st_size})
    return pd.DataFrame(rows)


def download_kuairec(output_dir: str | Path, dataset_name: str = DEFAULT_DATASET, force: bool = False) -> pd.DataFrame:
    """Download KuaiRec-style CSV files into the raw data directory."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    written = _write_dataset_tables(dataset_name=dataset_name, output_dir=output_path, force=force)
    manifest = _manifest(written)
    manifest_path = output_path / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download KuaiRec data files.")
    parser.add_argument("--output_dir", default="data/raw", help="Directory where raw CSV files will be stored.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="HuggingFace dataset name.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = download_kuairec(args.output_dir, dataset_name=args.dataset, force=args.force)
    print(manifest.to_string(index=False))


if __name__ == "__main__":
    main()

