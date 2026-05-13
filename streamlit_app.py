from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


BASE = Path(__file__).resolve().parent
METRICS = BASE / "results" / "metrics"
TEST_OUTPUTS = BASE / "results" / "test_outputs"
PLOTS = BASE / "plots"


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    # Cargamos archivos ya generados por el pipeline; la app no entrena modelos.
    return pd.read_csv(path)


@st.cache_data
def load_json(path: Path) -> dict:
    # Las métricas se leen desde artefactos persistidos para asegurar reproducibilidad.
    return json.loads(path.read_text(encoding="utf-8"))


def require_outputs() -> None:
    # Validación simple para evitar mostrar una app vacía si falta ejecutar el modelado.
    required = [
        TEST_OUTPUTS / "classification_test_predictions.csv",
        TEST_OUTPUTS / "regression_test_predictions.csv",
        METRICS / "classification_metrics_balanced.csv",
        METRICS / "regression_metrics.csv",
        METRICS / "unsupervised_pca_kmeans.json",
    ]
    missing = [str(path.relative_to(BASE)) for path in required if not path.exists()]
    if missing:
        st.error("Faltan artefactos. Ejecuta primero `python -m evparcial.ml.run_full_modeling`.")
        st.code("\n".join(missing))
        st.stop()


def metric_card(label: str, value: float | str, help_text: str | None = None) -> None:
    # Pequeño wrapper para que las métricas principales se lean como panel ejecutivo.
    st.metric(label, value if isinstance(value, str) else f"{value:.3f}", help=help_text)


def seaborn_barplot(df: pd.DataFrame, x: str, y: str, title: str):
    # Usamos Seaborn para dejar gráficos más claros y consistentes visualmente.
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=df, x=x, y=y, ax=ax, color="#2f80ed")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return fig


def seaborn_heatmap(corr: pd.DataFrame, title: str):
    # Heatmap de correlaciones para explorar relaciones entre variables numéricas.
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(corr, cmap="vlag", center=0, ax=ax, linewidths=0.3)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def numeric_test_frame(df: pd.DataFrame) -> pd.DataFrame:
    # Se excluyen identificadores y textos; KNN/correlación usan solo variables numéricas de test.
    numeric = df.select_dtypes(include=[np.number]).copy()
    drop_cols = [
        "id_inscripcion",
        "id_estudiante",
        "y_real_aprobado",
        "y_pred_aprobado",
        "y_real_nota_final",
        "y_pred_nota_final",
        "error_absoluto",
    ]
    return numeric.drop(columns=[c for c in drop_cols if c in numeric.columns], errors="ignore")


st.set_page_config(
    page_title="Alerta académica EV2",
    layout="wide",
    initial_sidebar_state="expanded",
)

require_outputs()

summary = load_json(METRICS.parent / "modeling_summary.json")
cls_metrics = load_csv(METRICS / "classification_metrics_balanced.csv")
reg_metrics = load_csv(METRICS / "regression_metrics.csv")
cluster_profile = load_csv(METRICS / "cluster_profile.csv") if (METRICS / "cluster_profile.csv").exists() else pd.DataFrame()
pca_loadings = load_csv(METRICS / "pca_feature_loadings.csv") if (METRICS / "pca_feature_loadings.csv").exists() else pd.DataFrame()
cls_test = load_csv(TEST_OUTPUTS / "classification_test_predictions.csv")
reg_test = load_csv(TEST_OUTPUTS / "regression_test_predictions.csv")
unsupervised = load_json(METRICS / "unsupervised_pca_kmeans.json")
extra_cls = load_json(METRICS / "classification_extra_metrics.json")

st.title("Alerta temprana académica")
st.caption(
    "Dashboard basado solo en predicciones del conjunto de test. "
    "No se mezclan datos de entrenamiento con evaluación."
)

with st.sidebar:
    st.header("Contexto")
    st.write("Problema: priorizar apoyo estudiantil durante el semestre.")
    st.write("Target principal: aprobación de una inscripción/asignatura.")
    st.write("Datos usados por la app: solo artefactos de test.")
    st.divider()
    st.write("Modelo clasificación:", summary["best_classification_model"])
    st.write("Modelo regresión:", summary["best_regression_model"])
    st.write("Registros supervisados reales:", summary["supervised_rows_with_real_target"])

tab_overview, tab_classification, tab_regression, tab_unsupervised, tab_exploration, tab_data = st.tabs(
    ["Resumen", "Clasificación", "Regresión", "No supervisado", "Exploración", "Datos test"]
)

with tab_overview:
    best_cls = cls_metrics.iloc[0]
    best_reg = reg_metrics.iloc[0]
    cls_log_loss = extra_cls.get("log_loss")

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        metric_card("F1 clasificación", best_cls["test_f1"], "Balance entre precisión y recall.")
    with c2:
        metric_card("Recall clasificación", best_cls["test_recall"], "Capacidad de detectar casos positivos.")
    with c3:
        metric_card("Accuracy", best_cls["test_accuracy"], "Aciertos globales sobre test.")
    with c4:
        metric_card("Log loss", cls_log_loss, "Pérdida probabilística: menor es mejor.")
    with c5:
        metric_card("RMSE regresión", best_reg["test_rmse"], "Error típico en escala de nota.")

    st.subheader("Lectura ejecutiva")
    st.write(
        "El clasificador prioriza detectar estudiantes/asignaturas con señales de aprobación o riesgo "
        "a partir de evidencia temprana real. La regresión entrega una estimación aproximada de nota, "
        "útil como apoyo analítico, no como decisión automática."
    )

    st.subheader("Comparación de modelos")
    st.dataframe(cls_metrics, use_container_width=True)
    st.dataframe(reg_metrics, use_container_width=True)

    st.subheader("Accuracy y loss por modelo")
    cls_loss_plot = cls_metrics[["modelo", "test_accuracy", "test_f1"]].melt(
        id_vars="modelo",
        var_name="metrica",
        value_name="valor",
    )
    st.pyplot(seaborn_barplot(cls_loss_plot, "modelo", "valor", "Accuracy/F1 en test"))

    reg_loss_plot = reg_metrics[["modelo", "test_rmse", "test_mae"]].melt(
        id_vars="modelo",
        var_name="metrica",
        value_name="valor",
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=reg_loss_plot, x="modelo", y="valor", hue="metrica", ax=ax)
    ax.set_title("Loss de regresión en test")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    st.pyplot(fig)

with tab_classification:
    st.subheader("Métricas sobre test")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        metric_card("Accuracy", best_cls["test_accuracy"])
    with c2:
        metric_card("Balanced accuracy", best_cls["test_balanced_accuracy"])
    with c3:
        metric_card("Precision", best_cls["test_precision"])
    with c4:
        metric_card("ROC-AUC", best_cls["test_roc_auc"])
    with c5:
        metric_card("Log loss", extra_cls.get("log_loss"))

    # Matriz de confusión ya renderizada durante el modelado.
    confusion_path = PLOTS / "classification_confusion_matrix.png"
    if confusion_path.exists():
        st.image(str(confusion_path), caption="Matriz de confusión del mejor modelo")

    st.subheader("Distribución de probabilidades en test")
    threshold = st.slider("Umbral visual de aprobación", 0.0, 1.0, 0.5, 0.05)
    cls_view = cls_test.copy()
    cls_view["pred_umbral_usuario"] = (
        cls_view["probabilidad_aprobacion"] >= threshold
    ).astype(int)
    st.bar_chart(cls_view["probabilidad_aprobacion"].round(1).value_counts().sort_index())

    st.subheader("Curva ROC y Precision-Recall")
    roc_df = pd.DataFrame(extra_cls["roc_curve"])[["fpr", "tpr"]]
    pr_curve = extra_cls["precision_recall_curve"]
    pr_df = pd.DataFrame(
        {
            "recall": pr_curve["recall"],
            "precision": pr_curve["precision"],
        }
    )
    col_roc, col_pr = st.columns(2)
    with col_roc:
        st.line_chart(roc_df, x="fpr", y="tpr")
    with col_pr:
        st.line_chart(pr_df, x="recall", y="precision")

    st.subheader("Predicciones individuales de alumnos/inscripciones en test")
    risk_filter = st.selectbox(
        "Filtrar por resultado predicho",
        ["Todos", "Riesgo de reprobar", "Aprobaria"],
    )
    if risk_filter != "Todos" and "resultado_predicho" in cls_view.columns:
        cls_view = cls_view[cls_view["resultado_predicho"] == risk_filter]

    display_cols = [
        "id_estudiante",
        "nombre",
        "rut",
        "carrera",
        "sede",
        "nombre_asignatura",
        "tasa_asistencia",
        "tasa_inasistencia_no_justificada",
        "nota_eval_1",
        "nota_eval_2",
        "promedio_evaluaciones_tempranas",
        "y_real_aprobado",
        "y_pred_aprobado",
        "resultado_predicho",
        "probabilidad_aprobacion",
    ]
    st.dataframe(cls_view[[c for c in display_cols if c in cls_view.columns]], use_container_width=True)

    st.subheader("Evidencia de una predicción")
    if not cls_view.empty:
        selected_id = st.selectbox(
            "Selecciona una inscripción",
            cls_view["id_inscripcion"].astype(str).tolist(),
        )
        selected = cls_view[cls_view["id_inscripcion"].astype(str) == selected_id].iloc[0]
        c_a, c_b, c_c, c_d = st.columns(4)
        with c_a:
            st.metric("Alumno", selected.get("nombre", "Sin nombre"))
        with c_b:
            metric_card("Prob. aprobación", selected["probabilidad_aprobacion"])
        with c_c:
            metric_card("Asistencia", selected.get("tasa_asistencia", np.nan))
        with c_d:
            metric_card("Prom. eval. tempranas", selected.get("promedio_evaluaciones_tempranas", np.nan))
        st.write(
            "La predicción se respalda principalmente en primeras evaluaciones registradas, "
            "tasa de asistencia, inasistencia no justificada, carrera/sede/asignatura y carga académica."
        )

with tab_regression:
    best_reg = reg_metrics.iloc[0]
    st.subheader("Métricas sobre test")
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("RMSE", best_reg["test_rmse"])
    with c2:
        metric_card("MAE", best_reg["test_mae"])
    with c3:
        metric_card("R2", best_reg["test_r2"])

    st.subheader("Real vs predicho")
    scatter_df = reg_test[["y_real_nota_final", "y_pred_nota_final"]].copy()
    st.scatter_chart(scatter_df, x="y_real_nota_final", y="y_pred_nota_final")

    st.subheader("Errores absolutos")
    error_df = (
        reg_test["error_absoluto"]
        .round(1)
        .value_counts()
        .sort_index()
        .rename_axis("error_absoluto")
        .reset_index(name="frecuencia")
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=error_df, x="error_absoluto", y="frecuencia", ax=ax, color="#27ae60")
    ax.set_title("Distribución de error absoluto en test")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("Predicciones de nota por alumno/inscripción")
    reg_display_cols = [
        "id_estudiante",
        "nombre",
        "rut",
        "carrera",
        "sede",
        "nombre_asignatura",
        "nota_eval_1",
        "nota_eval_2",
        "tasa_asistencia",
        "y_real_nota_final",
        "y_pred_nota_final",
        "error_absoluto",
    ]
    st.dataframe(
        reg_test[[c for c in reg_display_cols if c in reg_test.columns]].sort_values(
            "error_absoluto",
            ascending=False,
        ),
        use_container_width=True,
    )

    st.subheader("Mayores errores para análisis")
    st.dataframe(
        reg_test.sort_values("error_absoluto", ascending=False).head(25),
        use_container_width=True,
    )

with tab_unsupervised:
    st.subheader("Métricas de clustering")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Clusters", str(unsupervised["n_clusters"]))
    with c2:
        metric_card("Varianza PCA total", unsupervised["explained_variance_total"])
    with c3:
        metric_card("Calinski-Harabasz", unsupervised["calinski_harabasz"])
    with c4:
        metric_card("Davies-Bouldin", unsupervised["davies_bouldin"])

    cluster_plot = PLOTS / "pca_kmeans_clusters.png"
    if cluster_plot.exists():
        st.image(str(cluster_plot), caption="Clusters KMeans proyectados en PCA")

    st.subheader("Qué variables ve el clustering")
    st.write("Numéricas:", ", ".join(unsupervised.get("numeric_features", [])))
    st.write("Categóricas:", ", ".join(unsupervised.get("categorical_features", [])))

    if not cluster_profile.empty:
        st.subheader("Perfil de clusters")
        st.dataframe(cluster_profile, use_container_width=True)

    if not pca_loadings.empty:
        st.subheader("Variables más influyentes en PCA")
        top_loadings = pca_loadings.head(15)
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=top_loadings, x="importance_2d", y="feature", ax=ax, color="#8e44ad")
        ax.set_title("Importancia de variables en las dos primeras componentes")
        fig.tight_layout()
        st.pyplot(fig)
        st.dataframe(top_loadings, use_container_width=True)

with tab_exploration:
    st.subheader("Correlaciones en datos de test")
    numeric_cls = numeric_test_frame(cls_test)
    candidates = [
        "probabilidad_aprobacion",
        "nota_eval_1",
        "nota_eval_2",
        "promedio_evaluaciones_tempranas",
        "tasa_asistencia",
        "tasa_inasistencia_no_justificada",
        "tasa_tardanza",
        "carga_asignaturas",
        "antiguedad_ingreso",
    ]
    corr_cols = [c for c in candidates if c in numeric_cls.columns]
    if len(corr_cols) >= 2:
        corr = numeric_cls[corr_cols].corr()
        st.pyplot(seaborn_heatmap(corr, "Heatmap de correlaciones en test"))
    else:
        st.info("No hay suficientes columnas numéricas para correlación.")

    st.subheader("KNN: inscripciones similares dentro del test")
    knn_cols = [
        c
        for c in [
            "nota_eval_1",
            "nota_eval_2",
            "promedio_evaluaciones_tempranas",
            "tasa_asistencia",
            "tasa_inasistencia_no_justificada",
            "tasa_tardanza",
            "carga_asignaturas",
            "antiguedad_ingreso",
        ]
        if c in cls_test.columns
    ]
    if len(knn_cols) >= 2 and len(cls_test) >= 4:
        knn_base = cls_test[knn_cols].fillna(cls_test[knn_cols].median(numeric_only=True))
        scaled = StandardScaler().fit_transform(knn_base)
        neighbors = NearestNeighbors(n_neighbors=min(6, len(cls_test)), metric="euclidean")
        neighbors.fit(scaled)

        selected_knn_id = st.selectbox(
            "Selecciona inscripción para buscar casos similares",
            cls_test["id_inscripcion"].astype(str).tolist(),
            key="knn_selector",
        )
        row_pos = cls_test.index[cls_test["id_inscripcion"].astype(str) == selected_knn_id][0]
        distances, indices = neighbors.kneighbors(scaled[[row_pos]])
        similar = cls_test.iloc[indices[0]].copy()
        similar["distancia_knn"] = distances[0]
        similar_cols = [
            "distancia_knn",
            "id_estudiante",
            "nombre",
            "carrera",
            "nombre_asignatura",
            "nota_eval_1",
            "nota_eval_2",
            "tasa_asistencia",
            "resultado_predicho",
            "probabilidad_aprobacion",
        ]
        st.dataframe(similar[[c for c in similar_cols if c in similar.columns]], use_container_width=True)
        st.write(
            "KNN aquí no entrena un modelo productivo: se usa como herramienta exploratoria "
            "para encontrar estudiantes/inscripciones parecidas dentro del test."
        )
    else:
        st.info("No hay suficientes columnas o filas para ejecutar KNN exploratorio.")

with tab_data:
    st.subheader("Control de separación train/test")
    st.write(
        "Esta vista usa únicamente archivos exportados desde `split.X_test` y `split.y_test`: "
        "`results/test_outputs/classification_test_predictions.csv` y "
        "`results/test_outputs/regression_test_predictions.csv`."
    )
    st.write("Filas test clasificación:", len(cls_test))
    st.write("Filas test regresión:", len(reg_test))
    st.dataframe(cls_test.head(50), use_container_width=True)
    st.dataframe(reg_test.head(50), use_container_width=True)
