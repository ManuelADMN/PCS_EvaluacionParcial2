
"""Aprendizaje no supervisado: PCA y clustering para exploración."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from .model_training import build_preprocessor

RANDOM_STATE = 42

UNSUPERVISED_NUMERIC_FEATURES = [
    "nota_eval_1",
    "nota_eval_2",
    "promedio_evaluaciones_tempranas",
    "brecha_eval_1_2",
    "tendencia_notas",
    "ponderacion_temprana",
    "evaluaciones_tempranas",
    "proporcion_evaluaciones_tempranas",
    "total_clases",
    "tasa_asistencia",
    "tasa_presencia_estricta",
    "tasa_inasistencia_no_justificada",
    "tasa_tardanza",
    "asistencia_no_justificada",
    "carga_asignaturas",
    "antiguedad_ingreso",
]
UNSUPERVISED_CATEGORICAL_FEATURES = [
    "carrera",
    "sede",
    "estado_matricula",
    "nombre_asignatura",
    "seccion",
]


def select_unsupervised_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Selecciona variables reales para perfilar inscripciones sin usar targets."""
    cols = UNSUPERVISED_NUMERIC_FEATURES + UNSUPERVISED_CATEGORICAL_FEATURES
    available_cols = [col for col in cols if col in df.columns]
    data = df[available_cols].copy()
    num_cols = [col for col in UNSUPERVISED_NUMERIC_FEATURES if col in data.columns]
    cat_cols = [col for col in UNSUPERVISED_CATEGORICAL_FEATURES if col in data.columns]
    return data, num_cols, cat_cols


def _to_dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else matrix


def _safe_cluster_metrics(X_embedded: np.ndarray, labels: np.ndarray) -> dict[str, float | int]:
    labels = np.asarray(labels)
    unique_labels = set(labels.tolist())
    non_noise_labels = unique_labels - {-1}
    if len(unique_labels) <= 1 or not non_noise_labels:
        return {
            "n_clusters": int(len(non_noise_labels)),
            "noise_points": int((labels == -1).sum()),
            "silhouette": np.nan,
            "calinski_harabasz": np.nan,
            "davies_bouldin": np.nan,
        }

    return {
        "n_clusters": int(len(non_noise_labels) if -1 in unique_labels else len(unique_labels)),
        "noise_points": int((labels == -1).sum()),
        "silhouette": float(silhouette_score(X_embedded, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X_embedded, labels)),
        "davies_bouldin": float(davies_bouldin_score(X_embedded, labels)),
    }


def compare_unsupervised_methods(
    X: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    n_clusters: int = 3,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    """Compara KMeans, DBSCAN y clustering jerárquico sobre una proyección PCA común."""
    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_processed = _to_dense(preprocessor.fit_transform(X))
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_processed)

    methods = {
        "KMeans": KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=20),
        "DBSCAN": DBSCAN(eps=0.85, min_samples=8),
        "Agglomerative": AgglomerativeClustering(n_clusters=n_clusters, linkage="ward"),
    }

    labels_by_method: dict[str, np.ndarray] = {}
    rows = []
    for name, model in methods.items():
        labels = model.fit_predict(coords)
        labels_by_method[name] = labels
        rows.append({
            "metodo": name,
            "espacio_evaluado": "PCA_2D",
            **_safe_cluster_metrics(coords, labels),
        })

    metrics = pd.DataFrame(rows).sort_values(
        by=["silhouette", "davies_bouldin"],
        ascending=[False, True],
        na_position="last",
    )
    coords_df = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1]})
    return metrics, labels_by_method, coords_df


def run_pca_kmeans(X: pd.DataFrame, num_cols: list[str], cat_cols: list[str], n_clusters: int = 3):
    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_processed = _to_dense(preprocessor.fit_transform(X))
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_processed)
    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=20)
    labels = kmeans.fit_predict(coords)
    result = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "cluster": labels})
    enriched = X.reset_index(drop=True).copy()
    enriched["PC1"] = result["PC1"]
    enriched["PC2"] = result["PC2"]
    enriched["cluster"] = result["cluster"]
    numeric_profile_cols = [col for col in num_cols if col in enriched.columns]
    cluster_profile = (
        enriched.groupby("cluster")[numeric_profile_cols]
        .agg(["mean", "median"])
        .round(3)
    )
    cluster_profile.columns = [
        f"{column}_{stat}" for column, stat in cluster_profile.columns.to_flat_index()
    ]
    cluster_profile = cluster_profile.reset_index()
    cluster_sizes = enriched["cluster"].value_counts().sort_index().rename_axis("cluster")
    cluster_profile = cluster_profile.merge(
        cluster_sizes.rename("registros").reset_index(),
        on="cluster",
        how="left",
    )
    top_categories = []
    for cluster_id, group in enriched.groupby("cluster"):
        row = {"cluster": cluster_id}
        for col in cat_cols:
            if col in group.columns and group[col].notna().any():
                row[f"{col}_principal"] = group[col].mode(dropna=True).iloc[0]
        top_categories.append(row)
    cluster_profile = cluster_profile.merge(
        pd.DataFrame(top_categories),
        on="cluster",
        how="left",
    )

    loadings = pd.DataFrame()
    feature_names = []
    try:
        feature_names = list(preprocessor.get_feature_names_out())
        loadings = pd.DataFrame(
            pca.components_.T,
            columns=["PC1_loading", "PC2_loading"],
        )
        loadings["feature"] = feature_names
        loadings["importance_2d"] = np.sqrt(
            loadings["PC1_loading"] ** 2 + loadings["PC2_loading"] ** 2
        )
        loadings = loadings.sort_values("importance_2d", ascending=False)
    except Exception:
        loadings = pd.DataFrame()

    metrics = {
        "n_clusters": n_clusters,
        "explained_variance_pc1": float(pca.explained_variance_ratio_[0]),
        "explained_variance_pc2": float(pca.explained_variance_ratio_[1]),
        "explained_variance_total": float(pca.explained_variance_ratio_.sum()),
        "silhouette": float(silhouette_score(coords, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(coords, labels)),
        "davies_bouldin": float(davies_bouldin_score(coords, labels)),
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "top_pca_features": loadings.head(12)["feature"].tolist() if not loadings.empty else [],
    }
    return result, metrics, cluster_profile, loadings


def plot_clusters(cluster_df: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=cluster_df, x="PC1", y="PC2", hue="cluster", palette="viridis", s=45)
    plt.title("Clustering KMeans sobre componentes PCA")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
