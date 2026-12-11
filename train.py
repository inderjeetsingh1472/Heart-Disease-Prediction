"""Train and compare models on the UCI Cleveland heart disease data."""
import json
import sys
import urllib.request
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL, COLUMNS, FEATURES, NUMERIC

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed.cleveland.data"
URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
       "heart-disease/processed.cleveland.data")


def load_data(path=DATA):
    if not path.exists():
        print(f"Downloading dataset from {URL}")
        path.parent.mkdir(exist_ok=True)
        try:
            urllib.request.urlretrieve(URL, path)
        except OSError as error:
            sys.exit(f"Download failed: {error}\n"
                     f"Download the file in your browser and save it as {path}")
    df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
    X = df[FEATURES].astype(float)
    y = (df["num"] > 0).astype(int)  # 0 = no disease, 1-4 = disease
    return X, y


def build_pipeline(model):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore"))])
    prepare = ColumnTransformer([("num", numeric, list(NUMERIC)),
                                 ("cat", categorical, list(CATEGORICAL))])
    return Pipeline([("prepare", prepare), ("model", model)])


def train(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    candidates = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, random_state=42),
        "K-nearest neighbours": KNeighborsClassifier(n_neighbors=11),
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Choose the model using the training rows only, so the test score is fair.
    cv_scores = {}
    for name, model in candidates.items():
        scores = cross_val_score(build_pipeline(model), X_train, y_train,
                                 cv=folds, scoring="roc_auc")
        cv_scores[name] = float(scores.mean())
        print(f"{name:22} cross-validation ROC AUC "
              f"{scores.mean():.3f} (+/- {scores.std():.3f})")

    best = max(cv_scores, key=cv_scores.get)
    pipeline = build_pipeline(candidates[best]).fit(X_train, y_train)
    predicted = pipeline.predict(X_test)
    probability = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "model": best,
        "cv_roc_auc": cv_scores,
        "test_rows": len(y_test),
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted),
        "recall": recall_score(y_test, predicted),
        "f1": f1_score(y_test, predicted),
        "roc_auc": roc_auc_score(y_test, probability),
        "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
    }
    return pipeline, metrics


def main():
    pipeline, metrics = train(*load_data())
    joblib.dump(pipeline, ROOT / "model.joblib")
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\nBest model: {metrics['model']}")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"  test {key:10} {metrics[key]:.3f}")
    print("Saved model.joblib and metrics.json")


if __name__ == "__main__":
    main()
