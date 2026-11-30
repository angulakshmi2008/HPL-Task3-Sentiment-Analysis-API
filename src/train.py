"""Training and evaluation pipeline for Task 3: NLP Sentiment Analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from data_loader import (
    download_imdb_dataset,
    load_imdb_reviews,
    prepare_and_inspect_reviews,
)

RANDOM_STATE = 42


def plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> Path:
    """Plot confusion matrix heatmap for sentiment classification."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted Negative", "Predicted Positive"],
        yticklabels=["Actual Negative", "Actual Positive"],
        ax=ax,
    )
    ax.set_title("Sentiment Classification Confusion Matrix (Test Set)")
    ax.set_ylabel("True Sentiment")
    ax.set_xlabel("Predicted Sentiment")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_top_features(
    vectorizer: TfidfVectorizer,
    model: LogisticRegression,
    output_path: Path,
    top_n: int = 12,
) -> Path:
    """Plot strongest positive and negative TF-IDF feature weights."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]

    top_neg_idx = np.argsort(coefs)[:top_n]
    top_pos_idx = np.argsort(coefs)[-top_n:]
    selected_idx = np.concatenate([top_neg_idx, top_pos_idx])

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#d62728" if c < 0 else "#2ca02c" for c in coefs[selected_idx]]
    ax.barh(feature_names[selected_idx], coefs[selected_idx], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_title(f"Top {top_n} Negative & Positive TF-IDF Features (Logistic Regression)")
    ax.set_xlabel("Model Coefficient Weight")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_training_pipeline(
    project_root: Path | None = None,
    data_path: Path | None = None,
    max_features: int = 50000,
    min_df: int = 2,
) -> Dict[str, object]:
    """Train TF-IDF + Logistic Regression sentiment model, evaluate, and save artifacts."""
    root = project_root or Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    models_dir = root / "models"
    results_dir = root / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=== Task 3: NLP Sentiment Analysis Training Pipeline ===")
    csv_path = data_path or (data_dir / "imdb_reviews.csv")
    if not csv_path.exists():
        print("Downloading Stanford IMDb dataset...")
        csv_path = download_imdb_dataset(data_dir)

    raw_df = load_imdb_reviews(csv_path)
    clean_df, inspection = prepare_and_inspect_reviews(raw_df)
    (results_dir / "dataset_inspection.json").write_text(
        json.dumps(inspection, indent=2), encoding="utf-8"
    )
    print(
        f"Records -> raw: {inspection['raw_records']:,}, "
        f"duplicates removed: {inspection['duplicates_removed']:,}, "
        f"clean: {inspection['clean_records']:,}"
    )

    X = clean_df["cleaned_review"]
    y = clean_df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"Stratified split -> Train: {len(X_train):,}, Test: {len(X_test):,}")

    # Fit TF-IDF strictly on training texts
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_):,}")

    # Select regularization strength C using an internal validation split of X_train
    X_subtrain, X_val, y_subtrain, y_val = train_test_split(
        X_train_tfidf,
        y_train,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )
    best_c = 1.0
    best_val_f1 = -1.0
    tuning_results = []
    for c_val in (0.5, 1.0, 2.0, 4.0):
        candidate = LogisticRegression(C=c_val, max_iter=1000, random_state=RANDOM_STATE)
        candidate.fit(X_subtrain, y_subtrain)
        val_preds = candidate.predict(X_val)
        val_f1 = float(f1_score(y_val, val_preds))
        val_acc = float(accuracy_score(y_val, val_preds))
        tuning_results.append({"C": c_val, "val_f1": round(val_f1, 6), "val_accuracy": round(val_acc, 6)})
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_val

    print(f"Selected LogisticRegression C={best_c} (val F1={best_val_f1:.4f})")

    # Fit final model on full training split
    model = LogisticRegression(C=best_c, max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train_tfidf, y_train)

    # Evaluate on untouched test set
    y_pred = model.predict(X_test_tfidf)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "confusion_matrix": {
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
            "matrix": cm.tolist(),
        },
        "best_C": best_c,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "tuning_results": tuning_results,
    }

    print("\n=== Test Set Evaluation ===")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print(f"Confusion Matrix [TN={tn}, FP={fp}, FN={fn}, TP={tp}]")
    print("\nClassification Report:\n" + classification_report(y_test, y_pred, target_names=["negative", "positive"]))

    plot_confusion_matrix(cm, results_dir / "confusion_matrix.png")
    if len(vectorizer.vocabulary_) >= 24:
        plot_top_features(vectorizer, model, results_dir / "top_features.png")

    # Save trained model and TF-IDF vectorizer separately
    model_path = models_dir / "sentiment_model.joblib"
    vec_path = models_dir / "tfidf_vectorizer.joblib"
    joblib.dump(model, model_path, compress=3)
    joblib.dump(vectorizer, vec_path, compress=3)

    (results_dir / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"Saved model to {model_path.relative_to(root)} and vectorizer to {vec_path.relative_to(root)}")
    return metrics


if __name__ == "__main__":
    run_training_pipeline()
