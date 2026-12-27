"""Train, evaluate, compare, and persist spam classification models.

Models trained & compared (advancing the original AI-project repository):
1. Multinomial Naive Bayes (MNB)
2. Complement Naive Bayes (CNB)
3. Support Vector Classifier (Calibrated LinearSVC)
4. Random Forest Classifier (RF)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from backend.dataset import BUILTIN_SAMPLES
from backend.text_utils import clean_text

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

MODEL_DISPLAY_NAMES = {
    "svc": "Support Vector Classifier (SVC)",
    "complement_nb": "Complement Naive Bayes",
    "multinomial_nb": "Multinomial Naive Bayes",
    "random_forest": "Random Forest Classifier",
}


def load_dataset(csv_path: str | None = None) -> tuple[list[str], list[int], str]:
    """Load dataset from a Kaggle CSV or fall back to built-in starter samples."""
    if csv_path:
        path = Path(csv_path)
        df = pd.read_csv(path, encoding="latin-1")
        cols_lower = {c.lower().strip(): c for c in df.columns}
        if "message" in cols_lower and "category" in cols_lower:
            msg_col, lbl_col = cols_lower["message"], cols_lower["category"]
        elif "v2" in cols_lower and "v1" in cols_lower:
            msg_col, lbl_col = cols_lower["v2"], cols_lower["v1"]
        elif "text" in cols_lower and "label" in cols_lower:
            msg_col, lbl_col = cols_lower["text"], cols_lower["label"]
        else:
            raise ValueError(
                f"CSV columns {list(df.columns)} not recognized. "
                "Expected (Message, Category), (v1, v2), or (text, label)."
            )
        df = df[[msg_col, lbl_col]].dropna().drop_duplicates()
        messages = [str(m) for m in df[msg_col].tolist()]
        labels = [
            1 if str(lbl).strip().lower() in {"spam", "1", "true", "junk"} else 0
            for lbl in df[lbl_col].tolist()
        ]
        source_name = f"csv:{path.name}"
    else:
        messages = [m for m, _ in BUILTIN_SAMPLES]
        labels = [1 if lbl == "spam" else 0 for _, lbl in BUILTIN_SAMPLES]
        source_name = "builtin_starter_dataset"

    return messages, labels, source_name


def build_pipelines() -> dict[str, Pipeline]:
    """Create scikit-learn pipelines for all four classifiers."""
    def make_vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            max_features=12000,
        )

    return {
        "multinomial_nb": Pipeline([
            ("tfidf", make_vectorizer()),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
        "complement_nb": Pipeline([
            ("tfidf", make_vectorizer()),
            ("clf", ComplementNB(alpha=0.5)),
        ]),
        "svc": Pipeline([
            ("tfidf", make_vectorizer()),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42), cv=3)),
        ]),
        "random_forest": Pipeline([
            ("tfidf", make_vectorizer()),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                random_state=42,
                class_weight="balanced",
            )),
        ]),
    }


def extract_top_spam_features(
    fitted_pipeline: Pipeline,
    limit: int = 20,
) -> list[dict[str, float | str]]:
    """Extract top informative tokens learned by the Complement NB / MNB model."""
    vec: TfidfVectorizer = fitted_pipeline.named_steps["tfidf"]
    clf = fitted_pipeline.named_steps["clf"]
    feature_names = np.array(vec.get_feature_names_out())
    if hasattr(clf, "feature_log_prob_"):
        log_odds = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
        top_idx = np.argsort(log_odds)[-limit:][::-1]
        return [
            {"token": str(feature_names[i]), "weight": round(float(log_odds[i]), 3)}
            for i in top_idx
        ]
    return []


def train_and_save(csv_path: str | None = None, test_size: float = 0.2) -> dict[str, Any]:
    """Train all models, compute evaluation metrics, and persist artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_messages, labels, source_name = load_dataset(csv_path)
    cleaned_messages = [clean_text(m) for m in raw_messages]

    X_train, X_test, y_train, y_test = train_test_split(
        cleaned_messages,
        labels,
        test_size=test_size,
        random_state=42,
        stratify=labels,
    )

    pipelines = build_pipelines()
    results: dict[str, dict[str, Any]] = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for key, pipe in pipelines.items():
        cv_scores = cross_val_score(pipe, cleaned_messages, labels, cv=cv, scoring="f1")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, zero_division=0))
        rec = float(recall_score(y_test, preds, zero_division=0))
        f1 = float(f1_score(y_test, preds, zero_division=0))
        cm = confusion_matrix(y_test, preds, labels=[0, 1]).tolist()

        results[key] = {
            "id": key,
            "name": MODEL_DISPLAY_NAMES[key],
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_std": round(float(cv_scores.std()), 4),
            "confusion_matrix": {
                "tn": int(cm[0][0]),
                "fp": int(cm[0][1]),
                "fn": int(cm[1][0]),
                "tp": int(cm[1][1]),
            },
        }

        # Refit on full dataset for strongest production inference after scoring
        pipe.fit(cleaned_messages, labels)
        joblib.dump(pipe, ARTIFACTS_DIR / f"{key}.joblib")

    best_model_key = max(
        results.keys(),
        key=lambda k: (results[k]["cv_f1_mean"], results[k]["f1_score"], results[k]["accuracy"]),
    )

    mnb_pipe = joblib.load(ARTIFACTS_DIR / "multinomial_nb.joblib")
    top_tokens = extract_top_spam_features(mnb_pipe, limit=24)

    metadata: dict[str, Any] = {
        "project": "SpamGuard AI",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_source": source_name,
        "total_samples": len(labels),
        "spam_samples": int(sum(labels)),
        "ham_samples": int(len(labels) - sum(labels)),
        "test_split_ratio": test_size,
        "best_model": best_model_key,
        "best_model_name": MODEL_DISPLAY_NAMES[best_model_key],
        "models": results,
        "top_spam_tokens": top_tokens,
    }

    (ARTIFACTS_DIR / "model_metrics.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SpamGuard AI classifiers.")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Optional path to Kaggle SMS Spam CSV (Message/Category or v1/v2).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of dataset reserved for evaluation split (default: 0.2).",
    )
    args = parser.parse_args()
    meta = train_and_save(csv_path=args.data, test_size=args.test_size)
    print(f"Training complete ({meta['total_samples']} samples from {meta['dataset_source']})")
    print(f"Best model: {meta['best_model_name']}")
    for k, m in meta["models"].items():
        print(
            f"  - {m['name']:32s} | Acc: {m['accuracy']*100:5.1f}% | "
            f"F1: {m['f1_score']*100:5.1f}% | CV-F1: {m['cv_f1_mean']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
