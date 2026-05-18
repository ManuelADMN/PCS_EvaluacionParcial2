
"""Ejecuta la Evaluación Parcial 2 completa desde consola.

Uso:
    python -m evparcial.ml.run_full_modeling
"""
from __future__ import annotations

from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import (
    classification_report,
    f1_score,
    log_loss,
    mean_squared_error,
    precision_recall_curve,
    roc_curve,
)

from .data_preprocessing import (
    balance_classification_training_data,
    load_dataset,
    make_train_test_split,
    select_features,
)
from .model_training import build_preprocessor, get_supervised_models, train_models
from .model_evaluation import evaluate_classification, evaluate_regression, save_metrics, plot_metric_bar, plot_confusion, save_json
from .hyperparameter_tuning import grid_search_random_forest_classifier, randomized_search_random_forest_regressor
from .unsupervised_analysis import (
    compare_unsupervised_methods,
    plot_clusters,
    run_pca_kmeans,
    select_unsupervised_features,
)

BASE = Path(__file__).resolve().parents[3]
DATA_PATH = BASE / "data" / "03_primary" / "dataset_universitario.csv"
RESULTS = BASE / "results"
MODELS = BASE / "models" / "trained_models"
PLOTS = BASE / "plots"
TEST_OUTPUTS = RESULTS / "test_outputs"

METADATA_COLUMNS = [
    "id_inscripcion",
    "id_estudiante",
    "nombre",
    "rut",
    "carrera",
    "sede",
    "nombre_asignatura",
    "semestre",
    "anio",
]


def main() -> None:
    RESULTS.mkdir(exist_ok=True); MODELS.mkdir(parents=True, exist_ok=True); PLOTS.mkdir(exist_ok=True)
    TEST_OUTPUTS.mkdir(parents=True, exist_ok=True)
    df = load_dataset(DATA_PATH)

    # Clasificación: predecir aprobación académica.
    split_cls = make_train_test_split(df, task="classification")
    X_cls, y_cls, num_cls, cat_cls = select_features(df, task="classification")
    pre_cls = build_preprocessor(num_cls, cat_cls)
    cls_models = get_supervised_models("classification", pre_cls)
    trained_cls = train_models(cls_models, split_cls.X_train, split_cls.y_train)
    cls_metrics = evaluate_classification(trained_cls, split_cls.X_train, split_cls.y_train, split_cls.X_test, split_cls.y_test)
    save_metrics(cls_metrics, RESULTS / "metrics" / "classification_metrics.csv")
    plot_metric_bar(cls_metrics, "test_f1", "Comparación modelos de clasificación por F1", PLOTS / "classification_f1.png")
    best_cls_name = cls_metrics.iloc[0]["modelo"]

    X_cls_balanced, y_cls_balanced = balance_classification_training_data(
        split_cls.X_train, split_cls.y_train
    )
    balanced_cls_models = get_supervised_models("classification", pre_cls)
    trained_cls_balanced = train_models(
        balanced_cls_models, X_cls_balanced, y_cls_balanced
    )
    cls_balanced_metrics = evaluate_classification(
        trained_cls_balanced,
        X_cls_balanced,
        y_cls_balanced,
        split_cls.X_test,
        split_cls.y_test,
    )
    save_metrics(
        cls_balanced_metrics,
        RESULTS / "metrics" / "classification_metrics_balanced.csv",
    )

    best_cls_model = trained_cls[best_cls_name]
    best_cls_label = str(best_cls_name)
    if cls_balanced_metrics.iloc[0]["test_f1"] > cls_metrics.iloc[0]["test_f1"]:
        best_cls_name = cls_balanced_metrics.iloc[0]["modelo"]
        best_cls_model = trained_cls_balanced[best_cls_name]
        best_cls_label = f"balanced_{best_cls_name}"

    # Streamlit debe usar solo test: guardamos X_test, y_test y predicciones del mejor modelo.
    cls_test_pred = best_cls_model.predict(split_cls.X_test)
    if hasattr(best_cls_model, "predict_proba"):
        cls_test_score = best_cls_model.predict_proba(split_cls.X_test)[:, 1]
    else:
        cls_test_score = cls_test_pred
    cls_test_output = split_cls.X_test.copy()
    cls_metadata = df.loc[split_cls.X_test.index, METADATA_COLUMNS].reset_index(drop=True)
    cls_test_output = cls_test_output.reset_index(drop=True)
    cls_test_output = pd.concat([cls_metadata, cls_test_output], axis=1)
    cls_test_output["y_real_aprobado"] = split_cls.y_test.to_numpy()
    cls_test_output["y_pred_aprobado"] = cls_test_pred
    cls_test_output["probabilidad_aprobacion"] = cls_test_score
    cls_test_output["resultado_predicho"] = cls_test_output["y_pred_aprobado"].map(
        {1: "Aprobaria", 0: "Riesgo de reprobar"}
    )
    cls_test_output.to_csv(
        TEST_OUTPUTS / "classification_test_predictions.csv",
        index=False,
    )

    # Métricas extra para visualizaciones: reporte, curva PR y curva ROC.
    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(
        split_cls.y_test,
        cls_test_score,
    )
    fpr_curve, tpr_curve, roc_thresholds = roc_curve(split_cls.y_test, cls_test_score)
    save_json(
        {
            "classification_report": classification_report(
                split_cls.y_test,
                cls_test_pred,
                output_dict=True,
                zero_division=0,
            ),
            "log_loss": float(log_loss(split_cls.y_test, cls_test_score)),
            "precision_recall_curve": {
                "precision": precision_curve.tolist(),
                "recall": recall_curve.tolist(),
                "thresholds": pr_thresholds.tolist(),
            },
            "roc_curve": {
                "fpr": fpr_curve.tolist(),
                "tpr": tpr_curve.tolist(),
                "thresholds": roc_thresholds.tolist(),
            },
        },
        RESULTS / "metrics" / "classification_extra_metrics.json",
    )

    plot_confusion(best_cls_model, split_cls.X_test, split_cls.y_test, PLOTS / "classification_confusion_matrix.png")
    joblib.dump(best_cls_model, MODELS / "best_classification_model.joblib")

    # Regresión: estimar nota final ponderada.
    split_reg = make_train_test_split(df, task="regression")
    X_reg, y_reg, num_reg, cat_reg = select_features(df, task="regression")
    pre_reg = build_preprocessor(num_reg, cat_reg)
    reg_models = get_supervised_models("regression", pre_reg)
    trained_reg = train_models(reg_models, split_reg.X_train, split_reg.y_train)
    reg_metrics = evaluate_regression(trained_reg, split_reg.X_train, split_reg.y_train, split_reg.X_test, split_reg.y_test)
    save_metrics(reg_metrics, RESULTS / "metrics" / "regression_metrics.csv")
    plot_metric_bar(reg_metrics, "test_rmse", "Comparación modelos de regresión por RMSE", PLOTS / "regression_rmse.png")
    best_reg_name = reg_metrics.iloc[0]["modelo"]
    joblib.dump(trained_reg[best_reg_name], MODELS / "best_regression_model.joblib")

    # Guardamos predicciones de regresión solo con datos de test para la interfaz.
    reg_test_pred = trained_reg[best_reg_name].predict(split_reg.X_test)
    reg_test_output = split_reg.X_test.copy()
    reg_metadata = df.loc[split_reg.X_test.index, METADATA_COLUMNS].reset_index(drop=True)
    reg_test_output = reg_test_output.reset_index(drop=True)
    reg_test_output = pd.concat([reg_metadata, reg_test_output], axis=1)
    reg_test_output["y_real_nota_final"] = split_reg.y_test.to_numpy()
    reg_test_output["y_pred_nota_final"] = reg_test_pred
    reg_test_output["error_absoluto"] = (
        reg_test_output["y_real_nota_final"] - reg_test_output["y_pred_nota_final"]
    ).abs()
    reg_test_output.to_csv(
        TEST_OUTPUTS / "regression_test_predictions.csv",
        index=False,
    )

    # Optimización.
    rf_cls = trained_cls["random_forest"]
    grid = grid_search_random_forest_classifier(rf_cls, split_cls.X_train, split_cls.y_train)
    optimized_cls_pred = grid.best_estimator_.predict(split_cls.X_test)
    baseline_cls_f1 = float(cls_metrics.loc[cls_metrics["modelo"] == "random_forest", "test_f1"].iloc[0])
    optimized_cls_f1 = float(f1_score(split_cls.y_test, optimized_cls_pred, zero_division=0))
    save_json(
        {
            "best_params": grid.best_params_,
            "best_score_f1_cv": float(grid.best_score_),
            "baseline_random_forest_test_f1": baseline_cls_f1,
            "optimized_random_forest_test_f1": optimized_cls_f1,
            "test_f1_delta": optimized_cls_f1 - baseline_cls_f1,
        },
        RESULTS / "metrics" / "gridsearch_classifier.json",
    )
    joblib.dump(grid.best_estimator_, MODELS / "optimized_classification_model.joblib")

    rf_reg = trained_reg["random_forest_regressor"]
    rnd = randomized_search_random_forest_regressor(rf_reg, split_reg.X_train, split_reg.y_train)
    optimized_reg_pred = rnd.best_estimator_.predict(split_reg.X_test)
    baseline_reg_rmse = float(reg_metrics.loc[reg_metrics["modelo"] == "random_forest_regressor", "test_rmse"].iloc[0])
    optimized_reg_rmse = float(mean_squared_error(split_reg.y_test, optimized_reg_pred) ** 0.5)
    save_json(
        {
            "best_params": rnd.best_params_,
            "best_score_neg_rmse_cv": float(rnd.best_score_),
            "baseline_random_forest_test_rmse": baseline_reg_rmse,
            "optimized_random_forest_test_rmse": optimized_reg_rmse,
            "test_rmse_delta": optimized_reg_rmse - baseline_reg_rmse,
        },
        RESULTS / "metrics" / "randomsearch_regressor.json",
    )
    joblib.dump(rnd.best_estimator_, MODELS / "optimized_regression_model.joblib")

    # No supervisado: comparamos KMeans, DBSCAN y jerárquico sin usar etiquetas ni targets.
    X_unsup, num_unsup, cat_unsup = select_unsupervised_features(df)
    unsup_comparison, labels_by_method, coords_df = compare_unsupervised_methods(
        X_unsup,
        num_unsup,
        cat_unsup,
        n_clusters=3,
    )
    unsup_comparison.to_csv(
        RESULTS / "metrics" / "unsupervised_model_comparison.csv",
        index=False,
    )
    comparison_payload = {
        "criterio": "Se compara silhouette alto, Davies-Bouldin bajo y cantidad de ruido en DBSCAN.",
        "mejor_metodo_por_silhouette": str(unsup_comparison.iloc[0]["metodo"]),
        "metodo_final_seleccionado": "KMeans",
        "justificacion_metodo_final": (
            "DBSCAN obtiene el mayor silhouette, pero KMeans se selecciona para la "
            "segmentación final porque mantiene 3 perfiles accionables, sin puntos "
            "ruido y con el menor Davies-Bouldin."
        ),
        "modelos_evaluados": unsup_comparison.to_dict(orient="records"),
    }
    save_json(comparison_payload, RESULTS / "metrics" / "unsupervised_model_comparison.json")
    for method, labels in labels_by_method.items():
        coords_df[f"cluster_{method.lower()}"] = labels
    coords_df.to_csv(RESULTS / "metrics" / "unsupervised_method_assignments.csv", index=False)

    # KMeans queda como segmentación final porque entrega grupos accionables y sin puntos ruido.
    cluster_df, cluster_metrics, cluster_profile, pca_loadings = run_pca_kmeans(
        X_unsup,
        num_unsup,
        cat_unsup,
        n_clusters=3,
    )
    cluster_df.to_csv(RESULTS / "metrics" / "cluster_assignments.csv", index=False)
    cluster_profile.to_csv(RESULTS / "metrics" / "cluster_profile.csv", index=False)
    pca_loadings.to_csv(RESULTS / "metrics" / "pca_feature_loadings.csv", index=False)
    save_json(cluster_metrics, RESULTS / "metrics" / "unsupervised_pca_kmeans.json")
    plot_clusters(cluster_df, PLOTS / "pca_kmeans_clusters.png")

    summary = {
        "best_classification_model": best_cls_label,
        "best_regression_model": str(best_reg_name),
        "rows": int(len(df)),
        "supervised_rows_with_real_target": int(len(X_cls)),
        "classification_target": "aprobado",
        "regression_target": "nota_final_ponderada",
        "outputs": ["results/metrics", "models/trained_models", "plots"],
    }
    save_json(summary, RESULTS / "modeling_summary.json")
    print("Modelado completado. Resumen:", summary)

if __name__ == "__main__":
    main()
