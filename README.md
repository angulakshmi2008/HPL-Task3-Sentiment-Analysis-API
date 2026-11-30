# Task 3 — NLP Sentiment Analysis REST API

## 1. Internship Task Objective
Build an end-to-end NLP binary sentiment classification pipeline (positive vs. negative reviews) using TF-IDF vectorization and Logistic Regression, persist the trained model and vectorizer, and expose real-time inference via a validated FastAPI REST service with Swagger UI documentation.

## 2. Problem Statement
Given raw user review text (potentially containing HTML markup, URLs, mixed casing, or punctuation noise), clean and vectorize the text into TF-IDF features and predict whether the sentiment is `positive` or `negative`, along with a clearly labelled probability confidence score.

## 3. Technologies Used
- **Python 3.13**
- **Pandas & NumPy** — dataset loading, deduplication, and inspection
- **Scikit-learn** — `TfidfVectorizer` and `LogisticRegression`, stratified splitting, and evaluation metrics
- **FastAPI & Uvicorn** — REST API with lifespan artifact loading and automatic Swagger UI (`/docs`)
- **Pydantic** — request/response schema validation
- **Joblib** — saving and loading the trained classifier and TF-IDF vectorizer
- **Matplotlib & Seaborn** — confusion matrix and top TF-IDF feature weight plots
- **Pytest & HTTPX** — automated unit and API endpoint tests

## 4. Dataset Information and Source
- **Dataset:** Stanford Large Movie Review Dataset (`aclImdb_v1`), downloaded reproducibly via `src/download_data.py`
- **Source URL:** `https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz`
- **Raw labelled records:** `50,000` (`25,000` positive, `25,000` negative)
- **Missing records:** `0`
- **Empty after cleaning:** `0`
- **Exact duplicate cleaned texts removed before splitting:** `423` (prevents train/test leakage)
- **Clean unique records:** `49,577` (`24,696` negative, `24,881` positive)
- **Word count stats (cleaned):** min `6`, median `173.0`, mean `231.21`, max `2,473`

> Raw archives and extracted CSVs (`data/aclImdb_v1.tar.gz`, `data/imdb_reviews.csv`) are excluded via `.gitignore`; run `python src\download_data.py` to fetch them locally.

## 5. Project Structure
```text
Task3_Sentiment_Analysis_API/
├── data/                             # Local dataset cache (ignored by Git)
├── models/
│   ├── sentiment_model.joblib        # Trained LogisticRegression model (377 KB)
│   └── tfidf_vectorizer.joblib       # Fitted TfidfVectorizer (604 KB)
├── results/
│   ├── confusion_matrix.png          # Test set confusion matrix heatmap
│   ├── dataset_inspection.json       # Dataset & deduplication summary
│   ├── evaluation_metrics.json       # Tuning & untouched test metrics
│   └── top_features.png              # Top negative & positive TF-IDF n-grams
├── src/
│   ├── api.py                        # FastAPI service (/health, /predict, /docs)
│   ├── data_loader.py                # Download, text cleaning integration, deduplication
│   ├── download_data.py              # CLI dataset downloader
│   ├── preprocessing.py              # Shared HTML/URL/whitespace text cleaner
│   └── train.py                      # TF-IDF + LogisticRegression training & evaluation
├── tests/
│   └── test_api.py                   # Automated preprocessing, training & API tests (2 tests)
├── .gitignore
├── requirements.txt
└── README.md
```

## 6. Installation Instructions
From the `Task3_Sentiment_Analysis_API` project root:

```powershell
# Create and activate virtual environment (Windows PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## 7. Execution Instructions

### Train and Evaluate the Model
```powershell
# 1. Download and inspect dataset (optional; train.py downloads automatically if missing)
python src\download_data.py

# 2. Train TF-IDF + Logistic Regression, evaluate, and save artifacts
python src\train.py
```

### Run the REST API Locally
```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000
```
Once running, open interactive Swagger UI at: `http://127.0.0.1:8000/docs`

### Run Automated Tests
```powershell
pytest -v
```

## 8. Methodology & ML Concepts
1. **Text Cleaning (`src/preprocessing.py`):** Unescapes HTML entities, strips HTML tags (e.g. `<br />`), lowercases text, removes URLs, strips punctuation while preserving apostrophes (`isn't`, `don't`) so negations stay intact, and collapses whitespace.
2. **Leakage Prevention:** Missing/empty checks and duplicate removal happen **before** splitting (`80/20` stratified split: `39,661` train, `9,916` test). `TfidfVectorizer` is fit strictly on `X_train`.
3. **TF-IDF Representation:** Unigrams + bigrams (`ngram_range=(1, 2)`), `max_features=50000`, `min_df=2`, `sublinear_tf=True`.
4. **Hyperparameter Selection:** Regularization strength `C ∈ {0.5, 1.0, 2.0, 4.0}` is evaluated on a `15%` validation split of `X_train` only. `C=4.0` achieved the highest validation F1 (`0.9121`) and was refit on full `X_train`.
5. **Production Serving (`src/api.py`):** Loads `models/sentiment_model.joblib` and `models/tfidf_vectorizer.joblib` once at startup via FastAPI `lifespan` (never retrains on API startup, never exposes local file paths in responses).

## 9. Actual Results and Metrics

### Validation Tuning (`X_train` Validation Split Only)
| `C` | Val F1 | Val Accuracy |
|---:|---:|---:|
| 0.5 | 0.8990 | 0.8973 |
| 1.0 | 0.9079 | 0.9066 |
| 2.0 | 0.9110 | 0.9099 |
| **4.0 (Selected)** | **0.9121** | **0.9111** |

### Untouched Test Set Evaluation (`9,916` Reviews)
| Metric | Value |
|---|---:|
| Accuracy | `0.9117` |
| Precision | `0.9072` |
| Recall | `0.9178` |
| F1-Score | `0.9125` |

Confusion Matrix:
- **True Negatives (TN):** `4,472`
- **False Positives (FP):** `467`
- **False Negatives (FN):** `409`
- **True Positives (TP):** `4,568`

## 10. API Endpoints & Verified Example Requests/Responses

### `GET /health`
Response (`200 OK`):
```json
{
  "status": "ok",
  "model_loaded": true,
  "vectorizer_loaded": true,
  "model_type": "LogisticRegression + TfidfVectorizer"
}
```

### `POST /predict` — Positive Review Example
Request (PowerShell):
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body '{"text":"An extraordinary film with brilliant acting and a deeply moving story."}'
```
Response (`200 OK`):
```json
{
  "sentiment": "positive",
  "confidence": 0.978676,
  "confidence_metric": "predicted_class_probability",
  "scores": {
    "negative": 0.021324,
    "positive": 0.978676
  }
}
```

### `POST /predict` — Negative Review Example
Request:
```json
{"text": "Boring, predictable plot and awful acting. A total waste of time."}
```
Response (`200 OK`):
```json
{
  "sentiment": "negative",
  "confidence": 0.999973,
  "confidence_metric": "predicted_class_probability",
  "scores": {
    "negative": 0.999973,
    "positive": 0.000027
  }
}
```

### `POST /predict` — Invalid / Empty Input Handling
- Empty or whitespace-only string (`{"text": "   "}`) → `422 Unprocessable Content` (`"Review text must not be empty or whitespace only."`)
- Symbols/HTML only (`{"text": "<br /> !!!"}`) → `422 Unprocessable Content` (`"Review text contains no valid alphanumeric tokens after preprocessing."`)

## 11. Visual Results
Generated in `results/`:
- `results/confusion_matrix.png`
- `results/top_features.png`

## 12. Limitations
1. Trained exclusively on IMDb movie reviews; domain shift may reduce accuracy on short product tweets or domain-specific slang.
2. Bag-of-n-grams TF-IDF cannot capture long-range discourse sarcasm without transformer/contextual embeddings.

## 13. Future Improvements
- Add a neutral/uncertain band when `confidence < 0.60`.
- Evaluate lightweight pretrained transformer embeddings (e.g., DistilBERT) for domain transfer.

## 14. Troubleshooting
- **`FileNotFoundError: Pre-trained model artifacts are missing`**: Run `python src\train.py` before starting `uvicorn src.api:app`.
- **Port 8000 already in use**: Start on another port, e.g., `uvicorn src.api:app --host 127.0.0.1 --port 8010`.
