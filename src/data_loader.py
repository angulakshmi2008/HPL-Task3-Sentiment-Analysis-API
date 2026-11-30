"""Dataset download, loading, deduplication, and inspection for Task 3."""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple, Union

import pandas as pd

from preprocessing import clean_text

IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def download_imdb_dataset(data_dir: Union[str, Path] = "data", force: bool = False) -> Path:
    """Download the Stanford IMDb dataset and cache labelled reviews as CSV."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "imdb_reviews.csv"
    archive_path = root / "aclImdb_v1.tar.gz"

    if csv_path.exists() and not force:
        return csv_path

    if not archive_path.exists() or force:
        req = urllib.request.Request(IMDB_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, archive_path.open("wb") as out:
            while chunk := resp.read(1024 * 256):
                out.write(chunk)

    records: List[Dict[str, object]] = []
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".txt"):
                continue
            parts = member.name.split("/")
            # Expected archive paths: aclImdb/{train,test}/{pos,neg}/<id>_<rating>.txt
            if len(parts) == 4 and parts[1] in {"train", "test"} and parts[2] in {"pos", "neg"}:
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                text = extracted.read().decode("utf-8", errors="replace")
                records.append(
                    {
                        "review": text,
                        "sentiment": parts[2],
                        "label": 1 if parts[2] == "pos" else 0,
                        "source_split": parts[1],
                    }
                )

    if not records:
        raise ValueError("Failed to extract labelled IMDb reviews from archive.")

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    return csv_path


def load_imdb_reviews(source_path: Union[str, Path]) -> pd.DataFrame:
    """Load labelled positive/negative IMDb reviews from CSV or extracted folder."""
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run 'python src/download_data.py' first."
        )

    if path.is_file():
        df = pd.read_csv(path)
        if df.empty or not {"review", "label"}.issubset(df.columns):
            raise ValueError(f"Invalid review dataset CSV at {path}.")
        return df

    records: List[Dict[str, object]] = []
    for split in ("train", "test"):
        for sentiment_name, label in (("neg", 0), ("pos", 1)):
            folder = path / split / sentiment_name
            if not folder.exists():
                raise FileNotFoundError(f"Expected folder not found: {folder}")
            for txt_file in folder.glob("*.txt"):
                text = txt_file.read_text(encoding="utf-8", errors="replace")
                records.append(
                    {
                        "review": text,
                        "sentiment": sentiment_name,
                        "label": label,
                        "source_split": split,
                    }
                )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No review files loaded from IMDb directory.")
    return df


def prepare_and_inspect_reviews(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Clean text, drop missing/empty rows, remove duplicates, and return summary."""
    raw_count = int(len(df))
    missing_count = int(df["review"].isna().sum())

    cleaned_df = df.dropna(subset=["review", "label"]).copy()
    cleaned_df["cleaned_review"] = cleaned_df["review"].astype(str).map(clean_text)

    empty_after_clean = int((cleaned_df["cleaned_review"].str.len() == 0).sum())
    cleaned_df = cleaned_df[cleaned_df["cleaned_review"].str.len() > 0].copy()

    before_dedup = int(len(cleaned_df))
    # Deduplicate on cleaned text to prevent leakage between train and test splits
    cleaned_df = cleaned_df.drop_duplicates(subset=["cleaned_review"]).reset_index(drop=True)
    duplicates_removed = before_dedup - int(len(cleaned_df))

    label_counts = cleaned_df["label"].value_counts().sort_index().to_dict()
    lengths = cleaned_df["cleaned_review"].str.split().str.len()

    summary: Dict[str, object] = {
        "dataset": "Stanford Large Movie Review Dataset (IMDb aclImdb_v1)",
        "raw_records": raw_count,
        "missing_records": missing_count,
        "empty_after_cleaning": empty_after_clean,
        "duplicates_removed": duplicates_removed,
        "clean_records": int(len(cleaned_df)),
        "class_distribution": {
            "0_negative": int(label_counts.get(0, 0)),
            "1_positive": int(label_counts.get(1, 0)),
        },
        "word_count_stats": {
            "min": int(lengths.min()),
            "median": float(lengths.median()),
            "mean": round(float(lengths.mean()), 2),
            "max": int(lengths.max()),
        },
    }
    return cleaned_df, summary
