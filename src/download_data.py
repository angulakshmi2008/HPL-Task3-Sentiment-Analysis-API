"""CLI entry point to download and inspect the IMDb sentiment dataset."""

from __future__ import annotations

import json
from pathlib import Path

from data_loader import download_imdb_dataset, load_imdb_reviews, prepare_and_inspect_reviews


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    print(f"Downloading/verifying IMDb dataset in {data_dir}...")
    csv_path = download_imdb_dataset(data_dir)
    df = load_imdb_reviews(csv_path)
    _, summary = prepare_and_inspect_reviews(df)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
