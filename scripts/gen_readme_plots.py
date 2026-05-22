"""Genera los 4 plots para el README respondiendo las preguntas de negocio."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

PLOTS = Path("plots")
PLOTS.mkdir(exist_ok=True)

PALETTE = ["#2563EB", "#16A34A", "#DC2626", "#D97706"]
GRAY    = "#6B7280"
BG      = "#F9FAFB"

cls      = pd.read_csv("results/metrics/classification_metrics_balanced.csv")
reg      = pd.read_csv("results/metrics/regression_metrics.csv")
gs       = json.load(open("results/metrics/gridsearch_classifier.json"))
rs       = json.load(open("results/metrics/randomsearch_regressor.json"))
cp       = pd.read_csv("results/metrics/cluster_profile.csv")
uc       = pd.read_csv("results/metrics/unsupervised_model_comparison.csv")
ca       = pd.read_csv("results/metrics/cluster_assignments.csv")
reg_pred = pd.read_csv("results/test_outputs/regression_test_predictions.csv")
cls_pred = pd.read_csv("results/test_outputs/classification_test_predictions.csv")

CLS_LABELS = {
    "logistic_regression": "Logistic\nRegression",
    "decision_tree":       "Decision\nTree",
    "random_forest":       "Random\nForest",
    "knn":                 "KNN",
}
REG_LABELS = {
    "random_forest_regressor": "Random\nForest",
    "decision_tree_regressor": "Decision\nTree",
    "linear_regression":       "Linear\nRegression",
}
CLUSTER_COLORS = ["#6366F1", "#F59E0B", "#10B981"]
CLUSTER_NAMES  = [
    "Cluster 0 — Sin datos aún (n=466)",
    "Cluster 1 — Riesgo inasistencia (n=86)",
    "Cluster 2 — Seguimiento regular (n=243)",
]


# ── FIGURA 1  Clasificación ───────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 6), facecolor=BG)
fig.suptitle(
    "Pregunta 1 — ¿Esta inscripción terminará aprobada o en riesgo?",
    fontsize=14, fontweight="bold", color="#111827", y=1.02,
)
gs1 = GridSpec(1, 3, figure=fig, wspace=0.40)

# Panel A — métricas por modelo
ax1 = fig.add_subplot(gs1[0])
models = [CLS_LABELS[m] for m in cls["modelo"]]
metrics = {
    "F1":        cls["test_f1"].values,
    "ROC-AUC":   cls["test_roc_auc"].values,
    "Recall":    cls["test_recall"].values,
    "Precision": cls["test_precision"].values,
}
x = np.arange(len(models))
w = 0.18
for (label, vals), off, col in zip(metrics.items(), [-1.5, -0.5, 0.5, 1.5], PALETTE):
    bars = ax1.bar(x + off * w, vals, w, label=label, color=col, alpha=0.88, zorder=3)
    for bar, v in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                 f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color="#374151")
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=8)
ax1.set_ylim(0.60, 1.05)
ax1.set_ylabel("Score", fontsize=9)
ax1.set_title("A  Comparación de métricas (test, con balanceo)", fontsize=9, fontweight="bold")
ax1.legend(fontsize=7, loc="lower right")
ax1.set_facecolor(BG)
ax1.grid(axis="y", alpha=0.4, zorder=0)
ax1.spines[["top", "right"]].set_visible(False)
ax1.axvspan(-0.38, 0.38, color=PALETTE[0], alpha=0.06, zorder=0)
ax1.text(0, 0.62, "★ seleccionado", ha="center", fontsize=6.5, color=PALETTE[0])

# Panel B — matriz de confusión coloreada
ax2 = fig.add_subplot(gs1[1])
cm_vals   = [[35, 16], [4, 52]]
cm_labels = [["VP\n35", "FN\n16"], ["FP\n4", "VN\n52"]]
cm_colors = [["#16A34A", "#DC2626"], ["#F59E0B", "#2563EB"]]
for i in range(2):
    for j in range(2):
        ax2.add_patch(plt.Rectangle((j, 1 - i), 1, 1,
                                    color=cm_colors[i][j], alpha=0.18, zorder=1))
        ax2.text(j + 0.5, 1 - i + 0.5, cm_labels[i][j],
                 ha="center", va="center", fontsize=18, fontweight="bold",
                 color=cm_colors[i][j], zorder=2)
ax2.set_xlim(0, 2)
ax2.set_ylim(0, 2)
ax2.set_xticks([0.5, 1.5])
ax2.set_xticklabels(["Pred: Riesgo", "Pred: Aprobado"], fontsize=8)
ax2.set_yticks([0.5, 1.5])
ax2.set_yticklabels(["Real: Aprobado (56)", "Real: Riesgo (51)"], fontsize=8)
ax2.set_title("B  Matriz de confusión (test, n=107)", fontsize=9, fontweight="bold")
ax2.set_facecolor(BG)
ax2.spines[["top", "right", "bottom", "left"]].set_visible(False)
legend_els = [
    mpatches.Patch(color="#16A34A", alpha=0.6, label="VP — riesgo detectado"),
    mpatches.Patch(color="#DC2626", alpha=0.6, label="FN — riesgo no detectado"),
    mpatches.Patch(color="#F59E0B", alpha=0.6, label="FP — falsa alarma"),
    mpatches.Patch(color="#2563EB", alpha=0.6, label="VN — aprobado correcto"),
]
ax2.legend(handles=legend_els, fontsize=6.5, loc="lower center",
           bbox_to_anchor=(0.5, -0.24), ncol=2)

# Panel C — distribución de probabilidades
ax3 = fig.add_subplot(gs1[2])
prob_ok   = cls_pred.loc[cls_pred["y_real_aprobado"] == 1, "probabilidad_aprobacion"]
prob_risk = cls_pred.loc[cls_pred["y_real_aprobado"] == 0, "probabilidad_aprobacion"]
ax3.hist(prob_ok,   bins=16, color=PALETTE[1], alpha=0.72,
         label=f"Aprobados (n={len(prob_ok)})", zorder=3)
ax3.hist(prob_risk, bins=16, color=PALETTE[2], alpha=0.72,
         label=f"En riesgo (n={len(prob_risk)})", zorder=3)
ax3.axvline(0.5, color="#111827", lw=1.4, ls="--", label="Umbral 0.50")
ax3.set_xlabel("Probabilidad predicha de aprobar", fontsize=9)
ax3.set_ylabel("Frecuencia", fontsize=9)
ax3.set_title("C  Distribución de probabilidades (test)", fontsize=9, fontweight="bold")
ax3.legend(fontsize=7)
ax3.set_facecolor(BG)
ax3.grid(axis="y", alpha=0.4, zorder=0)
ax3.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
fig.savefig(PLOTS / "q1_clasificacion.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("q1_clasificacion.png  OK")


# ── FIGURA 2  Regresión ───────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 6), facecolor=BG)
fig.suptitle(
    "Pregunta 2 — ¿Qué nota final aproximada obtendrá esta inscripción?",
    fontsize=14, fontweight="bold", color="#111827", y=1.02,
)
gs2 = GridSpec(1, 3, figure=fig, wspace=0.40)

# Panel A — métricas por modelo
ax1 = fig.add_subplot(gs2[0])
reg_models = [REG_LABELS[m] for m in reg["modelo"]]
x = np.arange(len(reg_models))
w = 0.24
ax1b = ax1.twinx()
b1 = ax1.bar(x - w, reg["test_r2"].values,   w, label="R² (test)",   color=PALETTE[1], alpha=0.88, zorder=3)
b2 = ax1b.bar(x,    reg["test_rmse"].values,  w, label="RMSE (test)", color=PALETTE[2], alpha=0.88, zorder=3)
b3 = ax1b.bar(x + w, reg["test_mae"].values,  w, label="MAE (test)",  color=PALETTE[3], alpha=0.88, zorder=3)
for bar, v in zip(b1, reg["test_r2"].values):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f"{v:.3f}", ha="center", va="bottom", fontsize=7)
for bar, v in list(zip(b2, reg["test_rmse"].values)) + list(zip(b3, reg["test_mae"].values)):
    ax1b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
              f"{v:.3f}", ha="center", va="bottom", fontsize=7)
ax1.set_xticks(x)
ax1.set_xticklabels(reg_models, fontsize=8)
ax1.set_ylabel("R²", fontsize=9, color=PALETTE[1])
ax1b.set_ylabel("RMSE / MAE (pts)", fontsize=9, color=PALETTE[2])
ax1.set_ylim(0, 0.60)
ax1b.set_ylim(0, 2.0)
ax1.set_title("A  Comparación de modelos (test)", fontsize=9, fontweight="bold")
ax1.legend([b1, b2, b3], ["R²", "RMSE", "MAE"], fontsize=7, loc="upper right")
ax1.set_facecolor(BG)
ax1.grid(axis="y", alpha=0.3, zorder=0)
ax1.spines[["top", "right"]].set_visible(False)
ax1b.spines[["top"]].set_visible(False)

# Panel B — real vs predicho
ax2 = fig.add_subplot(gs2[1])
y_real = reg_pred["y_real_nota_final"]
y_pred = reg_pred["y_pred_nota_final"]
sc = ax2.scatter(y_real, y_pred, c=reg_pred["error_absoluto"],
                 cmap="RdYlGn_r", alpha=0.75, s=40, zorder=3)
plt.colorbar(sc, ax=ax2, label="Error absoluto (pts)", shrink=0.85)
lo = min(y_real.min(), y_pred.min()) - 0.2
hi = max(y_real.max(), y_pred.max()) + 0.2
ax2.plot([lo, hi], [lo, hi], "--", color="#374151", lw=1.2, label="Prediccion perfecta")
ax2.axhline(4.0, color=PALETTE[2], lw=0.8, ls=":", alpha=0.8, label="Minimo aprobacion")
ax2.set_xlabel("Nota real", fontsize=9)
ax2.set_ylabel("Nota predicha", fontsize=9)
ax2.set_title("B  Real vs Predicho — Random Forest (test)", fontsize=9, fontweight="bold")
ax2.legend(fontsize=7)
ax2.set_facecolor(BG)
ax2.grid(alpha=0.3, zorder=0)
ax2.spines[["top", "right"]].set_visible(False)

# Panel C — distribución de errores
ax3 = fig.add_subplot(gs2[2])
errores = reg_pred["error_absoluto"]
ax3.hist(errores, bins=22, color=PALETTE[0], alpha=0.82, zorder=3, edgecolor="white")
ax3.axvline(errores.mean(),   color=PALETTE[2], lw=1.8, ls="--",
            label=f"Media {errores.mean():.2f} pts")
ax3.axvline(errores.median(), color=PALETTE[3], lw=1.8, ls="-.",
            label=f"Mediana {errores.median():.2f} pts")
ax3.set_xlabel("Error absoluto (puntos de nota)", fontsize=9)
ax3.set_ylabel("Frecuencia", fontsize=9)
ax3.set_title("C  Distribucion del error (test)", fontsize=9, fontweight="bold")
ax3.legend(fontsize=8)
ax3.set_facecolor(BG)
ax3.grid(axis="y", alpha=0.4, zorder=0)
ax3.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
fig.savefig(PLOTS / "q2_regresion.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("q2_regresion.png     OK")


# ── FIGURA 3  Clustering ──────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 6), facecolor=BG)
fig.suptitle(
    "Pregunta 3 — ¿Que grupos de inscripciones se parecen entre si?",
    fontsize=14, fontweight="bold", color="#111827", y=1.02,
)
gs3 = GridSpec(1, 3, figure=fig, wspace=0.42)

# Panel A — PCA scatter
ax1 = fig.add_subplot(gs3[0])
for cid, (col, name) in enumerate(zip(CLUSTER_COLORS, CLUSTER_NAMES)):
    mask = ca["cluster"] == cid
    ax1.scatter(ca.loc[mask, "PC1"], ca.loc[mask, "PC2"],
                c=col, alpha=0.55, s=18, label=name, zorder=3)
ax1.set_xlabel("PC1 — Comportamiento de asistencia", fontsize=8)
ax1.set_ylabel("PC2 — Cobertura evaluativa temprana", fontsize=8)
ax1.set_title("A  Espacio PCA — KMeans k=3", fontsize=9, fontweight="bold")
ax1.legend(fontsize=6, loc="upper left")
ax1.set_facecolor(BG)
ax1.grid(alpha=0.3, zorder=0)
ax1.spines[["top", "right"]].set_visible(False)

# Panel B — perfil de clusters
ax2 = fig.add_subplot(gs3[1])
key_col_map = {
    "Tasa\nasistencia":        "tasa_asistencia_mean",
    "Tasa\ninasist.":          "tasa_inasistencia_no_justificada_mean",
    "Nota\neval 1":            "nota_eval_1_mean",
    "Nota\neval 2":            "nota_eval_2_mean",
    "Ponderacion\ntemprana":   "ponderacion_temprana_mean",
}
x = np.arange(len(key_col_map))
w = 0.25
for cid, (col, name) in enumerate(zip(CLUSTER_COLORS, CLUSTER_NAMES)):
    row = cp[cp["cluster"] == cid].iloc[0]
    vals = []
    for _, col_name in key_col_map.items():
        v = float(row[col_name]) if not pd.isna(row[col_name]) else 0.0
        if col_name == "ponderacion_temprana_mean":
            v = v / 30.0
        vals.append(v)
    ax2.bar(x + (cid - 1) * w, vals, w,
            color=col, alpha=0.85, label=name.split(" — ")[0], zorder=3)
ax2.set_xticks(x)
ax2.set_xticklabels(key_col_map.keys(), fontsize=7.5)
ax2.set_ylim(0, 1.15)
ax2.set_ylabel("Valor (asistencia/nota normalizado 0-1)", fontsize=8)
ax2.set_title("B  Perfil de variables clave por cluster", fontsize=9, fontweight="bold")
ax2.legend(fontsize=7)
ax2.set_facecolor(BG)
ax2.grid(axis="y", alpha=0.4, zorder=0)
ax2.spines[["top", "right"]].set_visible(False)

# Panel C — comparacion de metodos
ax3 = fig.add_subplot(gs3[2])
metodos = uc["metodo"].tolist()
sil = uc["silhouette"].tolist()
db  = uc["davies_bouldin"].tolist()
x3  = np.arange(len(metodos))
ax3b = ax3.twinx()
b1 = ax3.bar(x3 - 0.2, sil, 0.35, color=PALETTE[1], alpha=0.85, label="Silhouette", zorder=3)
b2 = ax3b.bar(x3 + 0.2, db,  0.35, color=PALETTE[2], alpha=0.85, label="Davies-Bouldin", zorder=3)
for bar, v in zip(b1, sil):
    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
             f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
for bar, v in zip(b2, db):
    ax3b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
              f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax3.set_xticks(x3)
ax3.set_xticklabels(metodos, fontsize=9)
ax3.set_ylabel("Silhouette (mayor es mejor)", fontsize=8, color=PALETTE[1])
ax3b.set_ylabel("Davies-Bouldin (menor es mejor)", fontsize=8, color=PALETTE[2])
ax3.set_ylim(0, 1.1)
ax3b.set_ylim(0, 1.5)
ax3.set_title("C  Comparacion de metodos de clustering", fontsize=9, fontweight="bold")
ax3.legend(loc="upper left", fontsize=8)
ax3b.legend(loc="upper right", fontsize=8)
ax3.set_facecolor(BG)
ax3.grid(axis="y", alpha=0.3, zorder=0)
ax3.spines[["top"]].set_visible(False)
ax3b.spines[["top"]].set_visible(False)

plt.tight_layout()
fig.savefig(PLOTS / "q3_clustering.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("q3_clustering.png    OK")


# ── FIGURA 4  Optimizacion de hiperparametros ─────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG)
fig.suptitle(
    "Optimizacion de Hiperparametros — Impacto en rendimiento final",
    fontsize=13, fontweight="bold", color="#111827",
)

def _annotate_improvement(ax, x0, x1, y0, y1, label, color):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color=color, lw=2.2,
                                connectionstyle="arc3,rad=0.0"))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, label,
            ha="center", va="center", fontsize=11, color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor=color, alpha=0.92))

cats_cls = ["Baseline\nRandom Forest", "Optimizado\n(GridSearch)"]
vals_cls = [gs["baseline_random_forest_test_f1"], gs["optimized_random_forest_test_f1"]]
colors_bar = [PALETTE[3], PALETTE[1]]
bars1 = ax1.bar(cats_cls, vals_cls, width=0.45, color=colors_bar, alpha=0.88, zorder=3)
for bar, v in zip(bars1, vals_cls):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
             f"{v:.3f}", ha="center", va="bottom", fontsize=13, fontweight="bold")
_annotate_improvement(ax1, 0, 1, vals_cls[0], vals_cls[1],
                      f"+{gs['test_f1_delta']:.3f} F1", PALETTE[1])
ax1.set_ylim(0.70, 0.88)
ax1.set_ylabel("F1 Score (test)", fontsize=10)
p = gs["best_params"]
ax1.set_title(
    f"A  Clasificacion — GridSearchCV\n"
    f"Mejores hiperparametros: n_estimators={p['model__n_estimators']},"
    f" max_depth={p['model__max_depth']},"
    f" min_samples_split={p['model__min_samples_split']}",
    fontsize=8.5, fontweight="bold",
)
ax1.set_facecolor(BG)
ax1.grid(axis="y", alpha=0.4, zorder=0)
ax1.spines[["top", "right"]].set_visible(False)

cats_reg = ["Baseline\nRandom Forest\nRegressor", "Optimizado\n(RandomSearch)"]
vals_reg = [rs["baseline_random_forest_test_rmse"], rs["optimized_random_forest_test_rmse"]]
bars2 = ax2.bar(cats_reg, vals_reg, width=0.45, color=colors_bar, alpha=0.88, zorder=3)
for bar, v in zip(bars2, vals_reg):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
             f"{v:.3f}", ha="center", va="bottom", fontsize=13, fontweight="bold")
_annotate_improvement(ax2, 0, 1, vals_reg[0], vals_reg[1],
                      f"{rs['test_rmse_delta']:.3f} RMSE", PALETTE[1])
ax2.set_ylim(1.05, 1.30)
ax2.set_ylabel("RMSE (test, escala 1-7)", fontsize=10)
p2 = rs["best_params"]
ax2.set_title(
    f"B  Regresion — RandomizedSearchCV\n"
    f"Mejores hiperparametros: n_estimators={p2['model__n_estimators']},"
    f" max_depth={p2['model__max_depth']},"
    f" min_samples_leaf={p2['model__min_samples_leaf']}",
    fontsize=8.5, fontweight="bold",
)
ax2.set_facecolor(BG)
ax2.grid(axis="y", alpha=0.4, zorder=0)
ax2.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
fig.savefig(PLOTS / "q4_optimizacion.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("q4_optimizacion.png  OK")
print("\nTodos los plots generados correctamente.")
