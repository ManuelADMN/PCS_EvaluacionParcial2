
"""Evaluación comparativa de modelos supervisados y no supervisados."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
)
from sklearn.model_selection import cross_validate


def evaluate_classification(models, X_train, y_train, X_test, y_test, cv: int = 3) -> pd.DataFrame:
    rows = []
    scoring = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1": "f1", "precision": "precision", "recall": "recall", "roc_auc": "roc_auc"}
    for name, model in models.items():
        cv_scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=None, error_score="raise")
        pred = model.predict(X_test)
        try:
            proba = model.predict_proba(X_test)[:, 1]
            roc = roc_auc_score(y_test, proba)
        except Exception:
            roc = np.nan
        rows.append({
            "modelo": name,
            "cv_accuracy_mean": cv_scores["test_accuracy"].mean(),
            "cv_f1_mean": cv_scores["test_f1"].mean(),
            "test_accuracy": accuracy_score(y_test, pred),
            "test_balanced_accuracy": balanced_accuracy_score(y_test, pred),
            "test_precision": precision_score(y_test, pred, zero_division=0),
            "test_recall": recall_score(y_test, pred, zero_division=0),
            "test_f1": f1_score(y_test, pred, zero_division=0),
            "test_roc_auc": roc,
        })
    return pd.DataFrame(rows).sort_values("test_f1", ascending=False)


def evaluate_regression(models, X_train, y_train, X_test, y_test, cv: int = 3) -> pd.DataFrame:
    rows = []
    scoring = {"r2": "r2", "neg_mae": "neg_mean_absolute_error", "neg_rmse": "neg_root_mean_squared_error"}
    for name, model in models.items():
        cv_scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=None, error_score="raise")
        pred = model.predict(X_test)
        rows.append({
            "modelo": name,
            "cv_r2_mean": cv_scores["test_r2"].mean(),
            "cv_mae_mean": -cv_scores["test_neg_mae"].mean(),
            "cv_rmse_mean": -cv_scores["test_neg_rmse"].mean(),
            "test_r2": r2_score(y_test, pred),
            "test_mae": mean_absolute_error(y_test, pred),
            "test_rmse": float(mean_squared_error(y_test, pred) ** 0.5),
        })
    return pd.DataFrame(rows).sort_values("test_rmse")


def save_metrics(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def plot_metric_bar(df: pd.DataFrame, metric: str, title: str, output_path: str | Path) -> None:
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.bar(df["modelo"].astype(str), df[metric].astype(float))
    plt.title(title)
    plt.ylabel(metric)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_confusion(best_model, X_test, y_test, output_path: str | Path) -> None:
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, best_model.predict(X_test))
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("Matriz de confusión - mejor modelo")
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def evaluate_clusters(X_embedded, labels) -> dict[str, float]:
    return {
        "silhouette": float(silhouette_score(X_embedded, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X_embedded, labels)),
        "davies_bouldin": float(davies_bouldin_score(X_embedded, labels)),
    }


def save_json(obj: dict, path: str | Path) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
