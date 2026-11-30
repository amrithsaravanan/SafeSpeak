"""Train a lower-variance text classifier and persist its artifacts."""
from pathlib import Path
import json
import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from app.model_utils import normalize_text


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "preprocessed_data.csv"
MODELS = ROOT / "models"


def main():
    df = pd.read_csv(DATA)
    df["clean_text"] = df["tweet_text"].map(normalize_text)
    df["label"] = (df["cyberbullying_type"] != "not_cyberbullying").astype(int)
    df = df[df["clean_text"].str.len() > 0].drop_duplicates("clean_text")

    x_train, x_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )
    vectorizer = TfidfVectorizer(
        max_features=15000, ngram_range=(1, 2), min_df=3, max_df=0.98,
        sublinear_tf=True, strip_accents="unicode",
    )
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    # Smaller C shrinks rare-word coefficients; balanced weights reduce class bias.
    model = LogisticRegression(
        C=0.5, class_weight="balanced", max_iter=1500,
        solver="liblinear", random_state=42,
    )
    model.fit(x_train_vec, y_train)
    predictions = model.predict(x_test_vec)
    metrics = {
        "rows_after_deduplication": int(len(df)),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions)), 4),
        "recall": round(float(recall_score(y_test, predictions)), 4),
        "f1": round(float(f1_score(y_test, predictions)), 4),
        "features": int(len(vectorizer.vocabulary_)),
        "regularization": "LogisticRegression(C=0.5, class_weight='balanced')",
    }
    MODELS.mkdir(exist_ok=True)
    with open(MODELS / "best_model.pkl", "wb") as file:
        pickle.dump(model, file)
    with open(MODELS / "tfidf_vectorizer.pkl", "wb") as file:
        pickle.dump(vectorizer, file)
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
