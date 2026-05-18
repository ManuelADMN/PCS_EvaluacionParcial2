from __future__ import annotations

import json
from datetime import datetime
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
REPORTING = BASE / "data" / "08_reporting"


st.set_page_config(
    page_title="Dashboard alerta academica",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require_outputs() -> None:
    required = [
        TEST_OUTPUTS / "classification_test_predictions.csv",
        TEST_OUTPUTS / "regression_test_predictions.csv",
        METRICS / "classification_metrics.csv",
        METRICS / "classification_metrics_balanced.csv",
        METRICS / "regression_metrics.csv",
        METRICS / "classification_extra_metrics.json",
        METRICS / "unsupervised_pca_kmeans.json",
        METRICS / "unsupervised_model_comparison.csv",
        METRICS.parent / "modeling_summary.json",
    ]
    missing = [path.relative_to(BASE).as_posix() for path in required if not path.exists()]
    if missing:
        st.error("Faltan artefactos para levantar el dashboard.")
        st.write("Ejecuta primero:")
        st.code("$env:PYTHONPATH='src'\nkedro run\npython -m evparcial.ml.run_full_modeling")
        st.code("\n".join(missing))
        st.stop()


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --panel: #ffffff;
            --page: #f4f7fb;
            --line: #e6eaf0;
            --ink: #17202a;
            --muted: #637083;
            --blue: #1f77b4;
            --green: #1f9d55;
            --amber: #d97706;
            --red: #c2410c;
        }
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1500px;
        }
        .stApp {
            background: var(--page);
            color: var(--ink);
        }
        h1, h2, h3, h4, h5, h6,
        p, label, span, div[data-testid="stMarkdownContainer"] {
            color: var(--ink);
        }
        section[data-testid="stSidebar"] {
            background: #111827 !important;
            border-right: 1px solid #263244;
        }
        section[data-testid="stSidebar"] * {
            color: #f9fafb !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stMetric"] {
            background: #182235;
            border-color: #2f3b52;
        }
        div[data-testid="stTabs"] {
            background: transparent;
        }
        div[data-testid="stTabs"] button {
            color: #334155;
            font-weight: 650;
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            color: #e11d48;
        }
        div[data-testid="stMetric"] {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
            min-height: 112px;
        }
        div[data-testid="stMetric"] * {
            color: var(--ink) !important;
        }
        div[data-testid="stMetricLabel"] p {
            color: var(--muted) !important;
            font-weight: 650;
        }
        div[data-testid="stMetricValue"] {
            color: var(--ink) !important;
            font-weight: 760;
        }
        .dashboard-title {
            font-size: 2rem;
            font-weight: 760;
            color: var(--ink);
            margin-bottom: 0.2rem;
        }
        .dashboard-subtitle {
            color: var(--muted);
            font-size: 1rem;
            margin-bottom: 1rem;
        }
        .panel {
            background: #ffffff;
            border: 1px solid #e6eaf0;
            border-radius: 8px;
            padding: 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            color: var(--ink);
            min-height: 150px;
            line-height: 1.65;
        }
        .panel * {
            color: var(--ink) !important;
        }
        .alert-high {
            border-left: 6px solid #c2410c;
            background: #fff7ed;
            padding: 12px 14px;
            border-radius: 8px;
            color: #7c2d12;
        }
        .alert-mid {
            border-left: 6px solid #d97706;
            background: #fffbeb;
            padding: 12px 14px;
            border-radius: 8px;
            color: #78350f;
        }
        .alert-ok {
            border-left: 6px solid #1f9d55;
            background: #ecfdf5;
            padding: 12px 14px;
            border-radius: 8px;
            color: #064e3b;
        }
        .alert-high *, .alert-mid *, .alert-ok * {
            color: inherit !important;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 8px;
            overflow: hidden;
        }
        div.stDownloadButton > button,
        div.stButton > button {
            background: #ffffff !important;
            color: #0f172a !important;
            border: 1px solid #c7d2fe !important;
            border-radius: 8px !important;
            padding: 0.62rem 1rem !important;
            font-weight: 700 !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08) !important;
            transition: all 0.15s ease-in-out !important;
        }
        div.stDownloadButton > button:hover,
        div.stButton > button:hover {
            background: #eef2ff !important;
            color: #1e3a8a !important;
            border-color: #6366f1 !important;
            transform: translateY(-1px);
            box-shadow: 0 8px 18px rgba(79, 70, 229, 0.16) !important;
        }
        div.stDownloadButton > button:active,
        div.stButton > button:active {
            transform: translateY(0);
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08) !important;
        }
        div.stDownloadButton > button * ,
        div.stButton > button * {
            color: inherit !important;
        }
        .report-actions {
            display: grid;
            grid-template-columns: repeat(2, minmax(220px, 1fr));
            gap: 14px;
            margin: 10px 0 24px;
        }
        .report-card {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 16px;
            min-height: 118px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
        }
        .report-card b {
            color: var(--ink) !important;
        }
        .report-card span {
            color: var(--muted) !important;
            font-size: 0.92rem;
        }
        div[data-testid="stExpander"] {
            background: #ffffff;
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric(label: str, value, help_text: str | None = None, delta=None) -> None:
    if isinstance(value, (float, np.floating)):
        shown = f"{value:.3f}"
    else:
        shown = str(value)
    st.metric(label, shown, delta=delta, help=help_text)


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def normalize_name(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    if "Aprobaria" in data.get("resultado_predicho", pd.Series(dtype=str)).unique():
        data["resultado_predicho"] = data["resultado_predicho"].replace({"Aprobaria": "Aprobaría"})
    return data


def add_alert_fields(cls_test: pd.DataFrame, reg_test: pd.DataFrame) -> pd.DataFrame:
    reg_cols = ["id_inscripcion", "y_pred_nota_final", "y_real_nota_final", "error_absoluto"]
    merged = cls_test.merge(
        reg_test[[c for c in reg_cols if c in reg_test.columns]],
        on="id_inscripcion",
        how="left",
        suffixes=("", "_reg"),
    )
    merged["riesgo_score"] = 1 - merged["probabilidad_aprobacion"]
    asistencia = merged.get("tasa_asistencia", pd.Series(1, index=merged.index)).fillna(1)
    nota_pred = merged.get("y_pred_nota_final", pd.Series(np.nan, index=merged.index))
    conditions = [
        (merged["riesgo_score"] >= 0.60) | (asistencia < 0.55) | (nota_pred < 4.0),
        (merged["riesgo_score"] >= 0.35) | (asistencia < 0.75) | (nota_pred < 4.5),
    ]
    merged["nivel_alerta"] = np.select(conditions, ["Alta", "Media"], default="Baja")
    merged["accion_sugerida"] = np.select(
        [
            merged["nivel_alerta"].eq("Alta"),
            merged["nivel_alerta"].eq("Media"),
        ],
        [
            "Contactar en 48h, revisar asistencia y derivar a apoyo academico.",
            "Monitorear semanalmente y reforzar evaluaciones tempranas.",
        ],
        default="Seguimiento regular.",
    )
    return merged


def fig_bar(df: pd.DataFrame, x: str, y: str, title: str, hue: str | None = None):
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=df, x=x, y=y, hue=hue, ax=ax)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return fig


def report_markdown(alert_df: pd.DataFrame, summary: dict, cls_best: pd.Series, reg_best: pd.Series) -> str:
    high = int((alert_df["nivel_alerta"] == "Alta").sum())
    mid = int((alert_df["nivel_alerta"] == "Media").sum())
    low = int((alert_df["nivel_alerta"] == "Baja").sum())
    top = alert_df.sort_values("riesgo_score", ascending=False).head(10)
    lines = [
        "# Reporte ejecutivo de alerta academica",
        "",
        f"Generado: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Alcance",
        "El reporte usa exclusivamente registros de test exportados por el flujo de modelado.",
        "",
        "## Modelos principales",
        f"- Clasificacion: {summary.get('best_classification_model')}",
        f"- Regresion: {summary.get('best_regression_model')}",
        f"- F1 test clasificacion: {cls_best['test_f1']:.3f}",
        f"- Recall test clasificacion: {cls_best['test_recall']:.3f}",
        f"- RMSE test regresion: {reg_best['test_rmse']:.3f}",
        "",
        "## Alertas en test",
        f"- Alta: {high}",
        f"- Media: {mid}",
        f"- Baja: {low}",
        "",
        "## Top 10 casos priorizados",
    ]
    show_cols = [
        "id_estudiante",
        "nombre",
        "carrera",
        "nombre_asignatura",
        "probabilidad_aprobacion",
        "riesgo_score",
        "nivel_alerta",
        "accion_sugerida",
    ]
    report_table = top[[c for c in show_cols if c in top.columns]].to_csv(index=False)
    lines.extend(["```csv", report_table.strip(), "```"])
    lines.extend(
        [
            "",
            "## Recomendacion",
            "Usar estas alertas como semaforo de priorizacion y confirmar cada caso con criterio docente.",
        ]
    )
    return "\n".join(lines)


def safe_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


require_outputs()
inject_css()

summary = load_json(METRICS.parent / "modeling_summary.json")
cls_metrics = load_csv(METRICS / "classification_metrics.csv")
cls_balanced = load_csv(METRICS / "classification_metrics_balanced.csv")
reg_metrics = load_csv(METRICS / "regression_metrics.csv")
extra_cls = load_json(METRICS / "classification_extra_metrics.json")
unsup = load_json(METRICS / "unsupervised_pca_kmeans.json")
unsup_compare = load_csv(METRICS / "unsupervised_model_comparison.csv")
cluster_profile = load_csv(METRICS / "cluster_profile.csv") if (METRICS / "cluster_profile.csv").exists() else pd.DataFrame()
pca_loadings = load_csv(METRICS / "pca_feature_loadings.csv") if (METRICS / "pca_feature_loadings.csv").exists() else pd.DataFrame()

cls_test = normalize_name(load_csv(TEST_OUTPUTS / "classification_test_predictions.csv"))
reg_test = load_csv(TEST_OUTPUTS / "regression_test_predictions.csv")
alert_df = add_alert_fields(cls_test, reg_test)

best_cls = cls_balanced.iloc[0]
best_reg = reg_metrics.iloc[0]

with st.sidebar:
    st.markdown("## Alerta academica")
    st.caption("Dashboard de evaluacion sobre datos de test")
    st.divider()
    min_risk = st.slider("Riesgo minimo para alertas", 0.0, 1.0, 0.35, 0.05)
    selected_career = st.selectbox(
        "Carrera",
        ["Todas"] + sorted(alert_df["carrera"].dropna().astype(str).unique().tolist()),
    )
    selected_site = st.selectbox(
        "Sede",
        ["Todas"] + sorted(alert_df["sede"].dropna().astype(str).unique().tolist()),
    )
    st.divider()
    st.write("Modelo clasificacion")
    st.code(str(summary.get("best_classification_model")))
    st.write("Modelo regresion")
    st.code(str(summary.get("best_regression_model")))
    st.write("Registros test")
    st.code(f"Clasificacion: {len(cls_test)} | Regresion: {len(reg_test)}")

filtered = alert_df.copy()
if selected_career != "Todas":
    filtered = filtered[filtered["carrera"].astype(str) == selected_career]
if selected_site != "Todas":
    filtered = filtered[filtered["sede"].astype(str) == selected_site]
filtered_alerts = filtered[filtered["riesgo_score"] >= min_risk].copy()

st.markdown('<div class="dashboard-title">Dashboard de alerta temprana academica</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="dashboard-subtitle">Evaluacion, reportes y alertas usando solo registros de test. La app no reentrena modelos.</div>',
    unsafe_allow_html=True,
)

tab_inicio, tab_alertas, tab_estudiante, tab_modelos, tab_segmentacion, tab_reportes, tab_datos = st.tabs(
    [
        "Inicio",
        "Alertas",
        "Prediccion estudiante",
        "Modelos",
        "Segmentacion",
        "Reportes",
        "Datos test",
    ]
)

with tab_inicio:
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        metric("F1 test", best_cls["test_f1"])
    with k2:
        metric("Recall test", best_cls["test_recall"])
    with k3:
        metric("ROC-AUC", best_cls["test_roc_auc"])
    with k4:
        metric("Log loss", extra_cls.get("log_loss"))
    with k5:
        metric("RMSE nota", best_reg["test_rmse"])
    with k6:
        metric("Alertas altas", int((filtered["nivel_alerta"] == "Alta").sum()))

    left, center, right = st.columns([1.1, 2.0, 1.1])
    with left:
        st.markdown("### Panel de control")
        st.markdown(
            """
            <div class="panel">
            <b>Problema:</b> priorizar apoyo estudiantil durante el semestre.<br>
            <b>Uso:</b> semaforo de atencion, no decision automatica.<br>
            <b>Datos:</b> predicciones exportadas sobre test.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        alert_counts = filtered["nivel_alerta"].value_counts().reindex(["Alta", "Media", "Baja"], fill_value=0)
        st.pyplot(
            fig_bar(
                alert_counts.rename_axis("nivel").reset_index(name="casos"),
                "nivel",
                "casos",
                "Distribucion de alertas",
            )
        )

    with center:
        st.markdown("### Riesgo academico por estudiante")
        top_risk = filtered.sort_values("riesgo_score", ascending=False).head(15)
        chart_cols = safe_cols(top_risk, ["nombre", "riesgo_score", "probabilidad_aprobacion"])
        if {"nombre", "riesgo_score"}.issubset(chart_cols):
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(data=top_risk, y="nombre", x="riesgo_score", hue="nivel_alerta", dodge=False, ax=ax)
            ax.set_xlim(0, 1)
            ax.set_title("Top casos priorizados en test")
            fig.tight_layout()
            st.pyplot(fig)
        else:
            st.dataframe(top_risk, use_container_width=True)

    with right:
        st.markdown("### Top asignaturas")
        subject_alerts = (
            filtered.groupby("nombre_asignatura", dropna=False)
            .agg(casos=("id_inscripcion", "count"), riesgo_promedio=("riesgo_score", "mean"))
            .sort_values(["riesgo_promedio", "casos"], ascending=False)
            .head(10)
            .reset_index()
        )
        st.dataframe(subject_alerts, use_container_width=True, hide_index=True)
        st.markdown("### Lectura ejecutiva")
        st.write(
            "El tablero combina clasificacion, regresion y segmentacion para detectar riesgo, "
            "estimar nota y entender perfiles. Las acciones sugeridas deben confirmarse con revision humana."
        )

with tab_alertas:
    st.subheader("Alertas sobre alumnos e inscripciones de test")
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        metric("Casos filtrados", len(filtered))
    with a2:
        metric("Alertas >= umbral", len(filtered_alerts))
    with a3:
        metric("Riesgo promedio", filtered["riesgo_score"].mean() if len(filtered) else 0)
    with a4:
        metric("Asistencia promedio", filtered["tasa_asistencia"].mean() if "tasa_asistencia" in filtered else 0)

    st.markdown("#### Casos priorizados")
    alert_cols = [
        "nivel_alerta",
        "id_estudiante",
        "nombre",
        "rut",
        "carrera",
        "sede",
        "nombre_asignatura",
        "tasa_asistencia",
        "promedio_evaluaciones_tempranas",
        "probabilidad_aprobacion",
        "riesgo_score",
        "y_pred_nota_final",
        "accion_sugerida",
    ]
    st.dataframe(
        filtered_alerts.sort_values(["nivel_alerta", "riesgo_score"], ascending=[True, False])[
            safe_cols(filtered_alerts, alert_cols)
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Descargar alertas filtradas CSV",
        data=filtered_alerts.to_csv(index=False).encode("utf-8"),
        file_name="alertas_academicas_test.csv",
        mime="text/csv",
    )

with tab_estudiante:
    st.subheader("Prediccion y ficha individual")
    st.caption("La seleccion se realiza solo sobre registros del conjunto de test.")
    options = (
        filtered.assign(
            selector=lambda d: d["id_inscripcion"].astype(str)
            + " | "
            + d["nombre"].astype(str)
            + " | "
            + d["nombre_asignatura"].astype(str)
        )
        .sort_values("riesgo_score", ascending=False)
    )
    selected = st.selectbox("Selecciona estudiante / inscripcion", options["selector"].tolist())
    row = options[options["selector"] == selected].iloc[0]

    if row["nivel_alerta"] == "Alta":
        st.markdown(
            f'<div class="alert-high"><b>Alerta alta:</b> {row["accion_sugerida"]}</div>',
            unsafe_allow_html=True,
        )
    elif row["nivel_alerta"] == "Media":
        st.markdown(
            f'<div class="alert-mid"><b>Alerta media:</b> {row["accion_sugerida"]}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="alert-ok"><b>Riesgo bajo:</b> {row["accion_sugerida"]}</div>',
            unsafe_allow_html=True,
        )

    nota_estimada = row.get("y_pred_nota_final", np.nan)
    metric_specs = [
        ("Alumno", str(row.get("nombre", "Sin dato"))),
        ("Prob. aprobacion", row["probabilidad_aprobacion"]),
        ("Riesgo", row["riesgo_score"]),
        ("Asistencia", row.get("tasa_asistencia", np.nan)),
    ]
    if pd.notna(nota_estimada):
        metric_specs.insert(3, ("Nota estimada", nota_estimada))

    columns = st.columns(len(metric_specs))
    with columns[0]:
        st.metric("Alumno", str(row.get("nombre", "Sin dato")))
    with columns[1]:
        metric("Prob. aprobacion", row["probabilidad_aprobacion"])
    with columns[2]:
        metric("Riesgo", row["riesgo_score"])
    if pd.notna(nota_estimada):
        with columns[3]:
            metric("Nota estimada", nota_estimada)
        asistencia_col = columns[4]
    else:
        asistencia_col = columns[3]
    with asistencia_col:
        metric("Asistencia", row.get("tasa_asistencia", np.nan))

    st.markdown("#### Evidencia usada por la alerta")
    evidence_cols = [
        "id_inscripcion",
        "id_estudiante",
        "rut",
        "carrera",
        "sede",
        "nombre_asignatura",
        "estado_matricula",
        "nota_eval_1",
        "nota_eval_2",
        "promedio_evaluaciones_tempranas",
        "brecha_eval_1_2",
        "tasa_asistencia",
        "tasa_inasistencia_no_justificada",
        "tasa_tardanza",
        "carga_asignaturas",
        "y_real_aprobado",
        "y_pred_aprobado",
        "y_real_nota_final",
        "y_pred_nota_final",
        "error_absoluto",
    ]
    st.dataframe(pd.DataFrame([row[safe_cols(pd.DataFrame([row]), evidence_cols)].to_dict()]), use_container_width=True)

    st.markdown("#### Casos similares dentro del test")
    knn_cols = safe_cols(
        filtered,
        [
            "nota_eval_1",
            "nota_eval_2",
            "promedio_evaluaciones_tempranas",
            "tasa_asistencia",
            "tasa_inasistencia_no_justificada",
            "tasa_tardanza",
            "carga_asignaturas",
            "antiguedad_ingreso",
        ],
    )
    if len(knn_cols) >= 2 and len(filtered) >= 4:
        knn_base = filtered[knn_cols].fillna(filtered[knn_cols].median(numeric_only=True))
        scaled = StandardScaler().fit_transform(knn_base)
        nn = NearestNeighbors(n_neighbors=min(6, len(filtered)))
        nn.fit(scaled)
        row_pos = filtered.index.get_indexer([row.name])[0]
        distances, indices = nn.kneighbors(scaled[[row_pos]])
        similar = filtered.iloc[indices[0]].copy()
        similar["distancia_knn"] = distances[0]
        similar_cols = [
            "distancia_knn",
            "nombre",
            "carrera",
            "nombre_asignatura",
            "tasa_asistencia",
            "promedio_evaluaciones_tempranas",
            "probabilidad_aprobacion",
            "nivel_alerta",
            "accion_sugerida",
        ]
        st.dataframe(similar[safe_cols(similar, similar_cols)], use_container_width=True, hide_index=True)
    else:
        st.info("No hay suficientes columnas numericas para casos similares.")

with tab_modelos:
    st.subheader("Comparacion de todos los modelos supervisados")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Clasificacion balanceada")
        st.dataframe(cls_balanced, use_container_width=True, hide_index=True)
        plot_df = cls_balanced[["modelo", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]].melt(
            id_vars="modelo", var_name="metrica", value_name="valor"
        )
        st.pyplot(fig_bar(plot_df, "modelo", "valor", "Metricas de clasificacion", hue="metrica"))
    with c2:
        st.markdown("#### Regresion")
        st.dataframe(reg_metrics, use_container_width=True, hide_index=True)
        reg_plot = reg_metrics[["modelo", "test_mae", "test_rmse"]].melt(
            id_vars="modelo", var_name="metrica", value_name="valor"
        )
        st.pyplot(fig_bar(reg_plot, "modelo", "valor", "Errores de regresion", hue="metrica"))

    st.markdown("#### Curvas de clasificacion")
    roc = pd.DataFrame(extra_cls["roc_curve"])[["fpr", "tpr"]]
    pr = pd.DataFrame(
        {
            "recall": extra_cls["precision_recall_curve"]["recall"],
            "precision": extra_cls["precision_recall_curve"]["precision"],
        }
    )
    c3, c4, c5 = st.columns([1, 1, 1])
    with c3:
        st.line_chart(roc, x="fpr", y="tpr")
    with c4:
        st.line_chart(pr, x="recall", y="precision")
    with c5:
        if (PLOTS / "classification_confusion_matrix.png").exists():
            st.image(str(PLOTS / "classification_confusion_matrix.png"), caption="Matriz de confusion")

with tab_segmentacion:
    st.subheader("Aprendizaje no supervisado")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        metric("Clusters KMeans", unsup["n_clusters"])
    with s2:
        metric("Silhouette KMeans", unsup["silhouette"])
    with s3:
        metric("Davies-Bouldin", unsup["davies_bouldin"])
    with s4:
        metric("Varianza PCA total", unsup["explained_variance_total"])

    c1, c2 = st.columns([1.5, 1])
    with c1:
        if (PLOTS / "pca_kmeans_clusters.png").exists():
            st.image(str(PLOTS / "pca_kmeans_clusters.png"), caption="Segmentacion PCA + KMeans")
    with c2:
        st.markdown("#### Comparacion de metodos")
        st.dataframe(unsup_compare, use_container_width=True, hide_index=True)
        st.write(
            "DBSCAN logra mayor silhouette, pero KMeans queda como segmentacion final "
            "por entregar tres perfiles accionables sin puntos ruido y con menor Davies-Bouldin."
        )

    if not cluster_profile.empty:
        st.markdown("#### Perfil de clusters")
        st.dataframe(cluster_profile, use_container_width=True, hide_index=True)

    if not pca_loadings.empty:
        st.markdown("#### Variables mas influyentes en PCA")
        top = pca_loadings.head(15)
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=top, x="importance_2d", y="feature", ax=ax, color="#4f46e5")
        ax.set_title("Importancia en componentes principales")
        fig.tight_layout()
        st.pyplot(fig)

with tab_reportes:
    st.subheader("Generacion de reportes")
    st.write(
        "Los reportes se generan desde predicciones y metricas ya persistidas. "
        "No se recalculan modelos ni se usa entrenamiento para evaluar alumnos."
    )
    report = report_markdown(filtered_alerts if len(filtered_alerts) else filtered, summary, best_cls, best_reg)
    r1, r2, r3 = st.columns(3)
    with r1:
        st.metric("Casos en reporte", len(filtered))
    with r2:
        st.metric("Alertas priorizadas", len(filtered_alerts))
    with r3:
        st.metric("Riesgo promedio", f"{filtered['riesgo_score'].mean():.3f}" if len(filtered) else "0.000")

    st.markdown(
        """
        <div class="report-actions">
            <div class="report-card">
                <b>Reporte ejecutivo</b><br>
                <span>Resumen narrativo con modelos, metricas, alertas y top casos priorizados.</span>
            </div>
            <div class="report-card">
                <b>Dataset de alertas</b><br>
                <span>Archivo CSV filtrado para seguimiento academico y trazabilidad operacional.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    b1, b2 = st.columns([1, 1])
    with b1:
        st.download_button(
            "Descargar reporte ejecutivo Markdown",
            report.encode("utf-8"),
            file_name="reporte_alerta_academica.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with b2:
        st.download_button(
            "Descargar dataset de alertas CSV",
            filtered.to_csv(index=False).encode("utf-8"),
            file_name="reporte_alertas_test.csv",
            mime="text/csv",
            use_container_width=True,
        )
    st.markdown(report)

with tab_datos:
    st.subheader("Datos usados por el dashboard")
    st.info(
        "Para evaluar estudiantes se usan solamente los archivos de test exportados por el flujo de modelado."
    )
    d1, d2, d3 = st.columns(3)
    with d1:
        metric("Filas test clasificacion", len(cls_test))
    with d2:
        metric("Filas test regresion", len(reg_test))
    with d3:
        metric("Filas alertas filtradas", len(filtered_alerts))

    st.markdown("#### Predicciones de clasificacion en test")
    st.dataframe(cls_test, use_container_width=True)
    st.markdown("#### Predicciones de regresion en test")
    st.dataframe(reg_test, use_container_width=True)
    if (REPORTING / "reporte_validacion.json").exists():
        st.markdown("#### Reporte de validacion Kedro")
        st.json(load_json(REPORTING / "reporte_validacion.json"))
