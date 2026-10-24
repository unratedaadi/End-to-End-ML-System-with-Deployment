"""Train, compare, track, and persist Adult Income classifiers."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_system.data import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, load_adult_data


def build_pipeline(model: object) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC_FEATURES),
            ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def train_and_select(artifact_path: Path, tracking_uri: str = "file:./mlruns") -> dict[str, float]:
    data = load_adult_data()
    features, target = data[FEATURE_COLUMNS], data["income"]
    x_train, x_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42, stratify=target)
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=3, n_jobs=-1, random_state=42),
    }
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("adult-income-classification")
    best_pipeline, best_metrics = None, {"f1": -1.0}
    for name, estimator in candidates.items():
        pipeline = build_pipeline(estimator)
        with mlflow.start_run(run_name=name):
            pipeline.fit(x_train, y_train)
            probabilities = pipeline.predict_proba(x_test)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)
            metrics = {
                "accuracy": accuracy_score(y_test, predictions),
                "f1": f1_score(y_test, predictions),
                "roc_auc": roc_auc_score(y_test, probabilities),
            }
            mlflow.log_params({"model": name, "train_rows": len(x_train), "random_state": 42})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipeline, name="model")
            if metrics["f1"] > best_metrics["f1"]:
                best_pipeline, best_metrics = pipeline, metrics
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, artifact_path)
    return best_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and track Adult Income models.")
    parser.add_argument("--artifact-path", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--tracking-uri", default="file:./mlruns")
    args = parser.parse_args()
    print(train_and_select(args.artifact_path, args.tracking_uri))
