from pathlib import Path

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def write_notebook(name: str, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    path = NOTEBOOKS_DIR / name
    nbf.write(nb, path)
    print(f"Notebook actualizado: {path}")


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


SETUP = r"""
from pathlib import Path
import sys
import warnings

warnings.filterwarnings("ignore")

# Detectamos la raíz del proyecto tanto si el notebook se abre desde /notebooks
# como si se ejecuta desde la carpeta principal del proyecto.
PROJECT_ROOT = Path.cwd()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent

SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

# Kedro construye este dataset real desde los archivos raw de estudiantes,
# inscripciones, asistencia y calificaciones.
DATA_RAW = PROJECT_ROOT / "data" / "03_primary" / "dataset_universitario.csv"
DATA_MODEL = PROJECT_ROOT / "data" / "04_feature" / "dataset_universitario_modelo.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

print(f"Proyecto: {PROJECT_ROOT}")
print(f"Dataset raw existe: {DATA_RAW.exists()}")
print(f"Dataset model input existe: {DATA_MODEL.exists()}")
"""


def notebook_01():
    cells = [
        md(
            """
            # 01 - Análisis exploratorio del dataset universitario

            Este notebook revisa el dataset real entregado, ejecuta el pipeline de Kedro
            hasta `model_input` y documenta qué información útil existe para resolver el
            problema: anticipar estudiantes con riesgo académico usando datos tempranos
            de evaluaciones, asistencia y contexto académico.
            """
        ),
        code(SETUP),
        code(
            r"""
import subprocess

# Ejecutamos Kedro para asegurar que los nodos de data cleaning, features y model input
# funcionan desde la fuente real hasta el dataset final de modelamiento.
run = subprocess.run(
    ["kedro", "run"],
    cwd=PROJECT_ROOT,
    capture_output=True,
    text=True,
)

print(run.stdout[-3000:])
if run.returncode != 0:
    print(run.stderr[-3000:])
assert run.returncode == 0, "El pipeline de Kedro falló; revisar el error anterior."
"""
        ),
        code(
            r"""
import pandas as pd
import numpy as np

# Cargamos el dataset original y el dataset procesado por Kedro.
raw_df = pd.read_csv(DATA_RAW, encoding="latin1")
model_df = pd.read_csv(DATA_MODEL)

display(raw_df.head())
display(model_df.head())
print("Forma raw:", raw_df.shape)
print("Forma model input:", model_df.shape)
"""
        ),
        code(
            r"""
# Revisamos tipos de datos, nulos y columnas disponibles para entender la calidad base.
resumen_columnas = pd.DataFrame({
    "tipo_raw": raw_df.dtypes.astype(str),
    "nulos_raw": raw_df.isna().sum(),
    "porcentaje_nulos_raw": (raw_df.isna().mean() * 100).round(2),
})

display(resumen_columnas.sort_values("porcentaje_nulos_raw", ascending=False).head(20))
display(model_df.dtypes.astype(str).to_frame("tipo_model_input"))
"""
        ),
        code(
            r"""
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="Set2")

# Observamos si la variable objetivo de clasificación está balanceada.
fig, ax = plt.subplots(figsize=(7, 4))
sns.countplot(data=model_df, x="aprobado", ax=ax)
ax.set_title("Distribución de aprobación")
ax.set_xlabel("Aprobado")
ax.set_ylabel("Cantidad de registros")
plt.show()

display(model_df["aprobado"].value_counts(dropna=False).rename("registros").to_frame())
"""
        ),
        code(
            r"""
            # La nota final ponderada es el objetivo de regresión. Su distribución ayuda a evaluar
# si el modelo tendrá suficiente variabilidad para aprender.
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(data=model_df, x="nota_final_ponderada", bins=20, kde=True, ax=ax)
ax.set_title("Distribución de calificación final")
ax.set_xlabel("Calificación final")
plt.show()

display(model_df["nota_final_ponderada"].describe().to_frame("nota_final_ponderada"))
"""
        ),
        code(
            r"""
# Comparamos asistencia y rendimiento, porque tiene sentido académico:
# la asistencia temprana puede anticipar riesgo antes del cierre del curso.
fig, ax = plt.subplots(figsize=(8, 4))
sns.scatterplot(
    data=model_df,
    x="tasa_asistencia",
    y="nota_final_ponderada",
    hue="aprobado",
    alpha=0.75,
    ax=ax,
)
ax.set_title("Asistencia versus calificación final")
ax.set_xlabel("Tasa de asistencia")
ax.set_ylabel("Calificación final")
plt.show()
"""
        ),
        code(
            r"""
# Exploramos variables académicas reales del dataset primario: carrera, sede y asignatura.
# El model input ya trae varias categóricas codificadas, por eso aquí usamos raw_df.
for col in ["carrera", "sede", "nombre_asignatura"]:
    conteo = raw_df[col].value_counts().head(12).rename_axis(col).reset_index(name="registros")
    display(conteo)
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=conteo, y=col, x="registros", ax=ax)
    ax.set_title(f"Top categorías en {col}")
    ax.set_xlabel("Registros")
    ax.set_ylabel(col)
    plt.show()
"""
        ),
        code(
            r"""
# El heatmap permite ver relaciones lineales entre variables numéricas.
numeric_df = model_df.select_dtypes(include=["number"])
corr = numeric_df.corr(numeric_only=True)

fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(corr, cmap="vlag", center=0, linewidths=0.3, ax=ax)
ax.set_title("Correlaciones del dataset procesado")
plt.show()

display(corr["nota_final_ponderada"].sort_values(ascending=False).to_frame("corr_nota_final_ponderada"))
"""
        ),
        md(
            """
            ## Lectura del EDA

            El EDA confirma que este no es un problema de predicción aislada, sino un
            problema de gestión académica. La información de asistencia, evaluaciones
            tempranas y contexto de inscripción permite observar señales antes del cierre
            del semestre, que es justamente cuando una intervención todavía puede cambiar
            el resultado.

            La lectura importante es que el modelo debe apoyar decisiones humanas: priorizar
            tutorías, contacto docente, seguimiento de asistencia y revisión de casos. No se
            busca etiquetar estudiantes, sino ordenar la atención institucional con datos.
            Por eso se evita crear notas ficticias o usar variables finales que revelarían el
            resultado. Trabajar con menos registros, pero con targets reales, es una decisión
            metodológica más honesta y defendible.

            En términos de ciencia de datos, el EDA también deja claro qué debe cuidarse:
            separación train/test, control de fuga de información, manejo de desbalance y
            explicación de métricas en lenguaje del problema. Una buena predicción no basta;
            el resultado debe ser accionable para coordinación académica.
            """
        ),
    ]
    write_notebook("01_exploratory_analysis.ipynb", cells)


def notebook_02():
    cells = [
        md(
            """
            # 02 - Entrenamiento de modelos supervisados

            Entrenamos modelos de clasificación y regresión con separación train/test.
            La clasificación predice si el estudiante aprobará; la regresión estima la
            calificación final. El entrenamiento se hace solo con train y el test queda
            reservado para evaluación.
            """
        ),
        code(SETUP),
        code(
            r"""
import pandas as pd
from sklearn.model_selection import train_test_split

from evparcial.ml.data_preprocessing import (
    balance_classification_training_data,
    select_features,
)
from evparcial.ml.model_training import (
    build_preprocessor,
    get_supervised_models,
    train_models,
)

df = pd.read_csv(DATA_MODEL)
print("Dataset para modelamiento:", df.shape)
display(df.head())
"""
        ),
        code(
            r"""
# Armamos matrices supervisadas sin columnas de fuga de información.
# Clasificación: aprobado. Regresión: calificación final.
X_cls, y_cls, cls_num, cls_cat = select_features(df, task="classification")
X_reg, y_reg, reg_num, reg_cat = select_features(df, task="regression")

X_cls_train, X_cls_test, y_cls_train, y_cls_test = train_test_split(
    X_cls,
    y_cls,
    test_size=0.25,
    random_state=42,
    stratify=y_cls,
)

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.25,
    random_state=42,
)

print("Clasificación train/test:", X_cls_train.shape, X_cls_test.shape)
print("Regresión train/test:", X_reg_train.shape, X_reg_test.shape)
display(y_cls_train.value_counts(normalize=True).rename("proporción_train").to_frame())
display(y_cls_test.value_counts(normalize=True).rename("proporción_test").to_frame())
"""
        ),
        code(
            r"""
# Entrenamos clasificadores base sobre train.
classification_models = get_supervised_models(
    preprocessor=build_preprocessor(cls_num, cls_cat),
    task="classification",
)

trained_classification = train_models(classification_models, X_cls_train, y_cls_train)
print("Modelos de clasificación entrenados:")
for name in trained_classification:
    print("-", name)
"""
        ),
        code(
            r"""
# Balanceamos solo el conjunto de entrenamiento para evitar mezclar información del test.
X_cls_train_bal, y_cls_train_bal = balance_classification_training_data(
    X_cls_train,
    y_cls_train,
)

balanced_models = get_supervised_models(
    preprocessor=build_preprocessor(cls_num, cls_cat),
    task="classification",
)

trained_balanced_classification = train_models(
    balanced_models,
    X_cls_train_bal,
    y_cls_train_bal,
)

print("Distribución original train:")
display(y_cls_train.value_counts().rename("registros").to_frame())
print("Distribución balanceada train:")
display(y_cls_train_bal.value_counts().rename("registros").to_frame())
"""
        ),
        code(
            r"""
# Entrenamos regresores para estimar la calificación final.
regression_models = get_supervised_models(
    preprocessor=build_preprocessor(reg_num, reg_cat),
    task="regression",
)

trained_regression = train_models(regression_models, X_reg_train, y_reg_train)
print("Modelos de regresión entrenados:")
for name in trained_regression:
    print("-", name)
"""
        ),
        md(
            """
            ## Decisión técnica

            La estrategia de modelado compara familias distintas para no depender de una sola
            hipótesis. La regresión logística funciona como línea base interpretable: permite
            comprobar si señales simples como asistencia y evaluaciones tempranas ya contienen
            información útil. Los árboles y Random Forest agregan capacidad para capturar
            interacciones no lineales, por ejemplo estudiantes con buena asistencia pero bajo
            rendimiento temprano, o asignaturas donde la carga evaluativa cambia el riesgo.
            KNN se mantiene como contraste basado en similitud.

            El balanceo se aplica únicamente al conjunto de entrenamiento. Esta decisión es
            clave: el test debe representar la realidad, no una distribución corregida
            artificialmente. En una alerta temprana, mejorar la sensibilidad ante casos de
            riesgo tiene sentido porque el costo de no detectar a un estudiante vulnerable es
            mayor que revisar algunos casos que finalmente sí aprobarán.

            La regresión se interpreta como apoyo aproximado, no como decisión automática.
            Una nota estimada ayuda a dimensionar riesgo, pero debe complementarse con criterio
            docente, asistencia reciente y conversación con el estudiante.
            """
        ),
    ]
    write_notebook("02_supervised_modeling.ipynb", cells)


def notebook_03():
    cells = [
        md(
            """
            # 03 - Testing y métricas de modelos supervisados

            Este notebook entrena nuevamente los modelos de forma reproducible y evalúa
            solamente sobre test. Así evitamos que las métricas estén contaminadas por datos
            usados durante el ajuste.
            """
        ),
        code(SETUP),
        code(
            r"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    log_loss,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from evparcial.ml.data_preprocessing import balance_classification_training_data, select_features
from evparcial.ml.model_evaluation import evaluate_classification, evaluate_regression
from evparcial.ml.model_training import build_preprocessor, get_supervised_models, train_models

sns.set_theme(style="whitegrid", palette="Set2")

# Para no supervisado usamos el dataset primario, porque conserva categorías reales
# como carrera, sede, asignatura y sección antes de la codificación.
df = pd.read_csv(DATA_RAW)
"""
        ),
        code(
            r"""
# Repetimos el split para que la evaluación sea trazable y comparable.
X_cls, y_cls, cls_num, cls_cat = select_features(df, task="classification")
X_reg, y_reg, reg_num, reg_cat = select_features(df, task="regression")

X_cls_train, X_cls_test, y_cls_train, y_cls_test = train_test_split(
    X_cls,
    y_cls,
    test_size=0.25,
    random_state=42,
    stratify=y_cls,
)
X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.25,
    random_state=42,
)

print("Test clasificación:", X_cls_test.shape)
print("Test regresión:", X_reg_test.shape)
"""
        ),
        code(
            r"""
# Clasificadores sin balanceo y con balanceo de train.
cls_models = train_models(
    get_supervised_models(task="classification", preprocessor=build_preprocessor(cls_num, cls_cat)),
    X_cls_train,
    y_cls_train,
)

X_bal, y_bal = balance_classification_training_data(X_cls_train, y_cls_train)
balanced_cls_models = train_models(
    get_supervised_models(task="classification", preprocessor=build_preprocessor(cls_num, cls_cat)),
    X_bal,
    y_bal,
)

cls_metrics = evaluate_classification(cls_models, X_cls_train, y_cls_train, X_cls_test, y_cls_test)
balanced_metrics = evaluate_classification(balanced_cls_models, X_bal, y_bal, X_cls_test, y_cls_test)

display(cls_metrics)
display(balanced_metrics)
"""
        ),
        code(
            r"""
# Regresores evaluados con MAE, RMSE y R2.
reg_models = train_models(
    get_supervised_models(task="regression", preprocessor=build_preprocessor(reg_num, reg_cat)),
    X_reg_train,
    y_reg_train,
)
reg_metrics = evaluate_regression(reg_models, X_reg_train, y_reg_train, X_reg_test, y_reg_test)
display(reg_metrics)
"""
        ),
        code(
            r"""
# Seleccionamos el mejor clasificador balanceado por F1 para revisar sus errores.
metrics_df = balanced_metrics
best_cls_name = metrics_df.sort_values("test_f1", ascending=False).iloc[0]["modelo"]
best_cls_model = balanced_cls_models[best_cls_name]
y_pred = best_cls_model.predict(X_cls_test)

print("Mejor clasificador balanceado:", best_cls_name)
print(classification_report(y_cls_test, y_pred, target_names=["Reprueba", "Aprueba"]))

ConfusionMatrixDisplay.from_predictions(y_cls_test, y_pred, display_labels=["Reprueba", "Aprueba"])
plt.title("Matriz de confusión en test")
plt.show()
"""
        ),
        code(
            r"""
# Accuracy y loss se muestran con test. La loss requiere probabilidades.
if hasattr(best_cls_model, "predict_proba"):
    y_proba = best_cls_model.predict_proba(X_cls_test)[:, 1]
    loss = log_loss(y_cls_test, best_cls_model.predict_proba(X_cls_test))
    print("Log loss en test:", round(loss, 4))

    fpr, tpr, _ = roc_curve(y_cls_test, y_proba)
    precision, recall, _ = precision_recall_curve(y_cls_test, y_proba)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.lineplot(x=fpr, y=tpr, ax=axes[0])
    axes[0].set_title("Curva ROC")
    axes[0].set_xlabel("Falsos positivos")
    axes[0].set_ylabel("Verdaderos positivos")

    sns.lineplot(x=recall, y=precision, ax=axes[1])
    axes[1].set_title("Curva Precision-Recall")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precisión")
    plt.show()
"""
        ),
        code(
            r"""
# Revisamos los errores de regresión del mejor modelo.
reg_df = reg_metrics
best_reg_name = reg_df.sort_values("test_rmse").iloc[0]["modelo"]
best_reg_model = reg_models[best_reg_name]
pred_reg = best_reg_model.predict(X_reg_test)

residuos = pd.DataFrame({
    "real": y_reg_test,
    "predicción": pred_reg,
    "error": y_reg_test - pred_reg,
})

fig, ax = plt.subplots(figsize=(8, 4))
sns.scatterplot(data=residuos, x="real", y="predicción", ax=ax)
ax.plot([1, 7], [1, 7], color="black", linestyle="--")
ax.set_title(f"Regresión en test: {best_reg_name}")
plt.show()

display(residuos.head(10))
"""
        ),
        md(
            """
            ## Lectura de evaluación

            Las métricas se leen desde el problema, no desde una tabla abstracta. En
            clasificación, accuracy ayuda a tener una visión general, pero no es suficiente:
            si el modelo falla justo en los estudiantes que están en riesgo, la solución
            pierde valor operativo. Por eso se observan F1, recall, precision, ROC-AUC, log
            loss y matriz de confusión.

            El recall es especialmente relevante cuando la salida se usa como alerta temprana.
            Un falso negativo significa que el sistema no avisó sobre un estudiante que podía
            necesitar apoyo. Un falso positivo, en cambio, suele traducirse en una revisión
            adicional. Ambos errores importan, pero no tienen el mismo costo académico.

            En regresión, MAE y RMSE se interpretan en escala de nota. RMSE penaliza más los
            errores grandes, por eso es útil para revisar si el modelo se equivoca demasiado
            en casos extremos. La línea diagonal del gráfico real versus predicción ayuda a
            verificar visualmente si las estimaciones acompañan la tendencia general o si el
            modelo se vuelve poco confiable en ciertos tramos de rendimiento.

            La conclusión metodológica es que el modelo no debe defenderse solo por una métrica
            alta. Debe defenderse porque separa entrenamiento y prueba, evita fuga de
            información, compara alternativas y traduce los errores a consecuencias reales de
            acompañamiento académico.
            """
        ),
    ]
    write_notebook("03_model_evaluation.ipynb", cells)


def notebook_04():
    cells = [
        md(
            """
            # 04 - Optimización de hiperparámetros

            Optimizamos modelos sobre train con validación cruzada. El test se usa solo al
            final para comparar si la búsqueda mejora respecto al baseline.
            """
        ),
        code(SETUP),
        code(
            r"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from evparcial.ml.data_preprocessing import balance_classification_training_data, select_features
from evparcial.ml.model_evaluation import evaluate_classification, evaluate_regression
from evparcial.ml.model_training import build_preprocessor, get_supervised_models, train_models

df = pd.read_csv(DATA_MODEL)
"""
        ),
        code(
            r"""
# Separamos datos para clasificación y regresión manteniendo test intacto.
X_cls, y_cls, cls_num, cls_cat = select_features(df, task="classification")
X_reg, y_reg, reg_num, reg_cat = select_features(df, task="regression")

X_cls_train, X_cls_test, y_cls_train, y_cls_test = train_test_split(
    X_cls,
    y_cls,
    test_size=0.25,
    random_state=42,
    stratify=y_cls,
)
X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.25,
    random_state=42,
)

X_cls_train_bal, y_cls_train_bal = balance_classification_training_data(
    X_cls_train,
    y_cls_train,
)
"""
        ),
        code(
            r"""
# Baseline para comparar contra la optimización.
baseline_cls = train_models(
    get_supervised_models(task="classification", preprocessor=build_preprocessor(cls_num, cls_cat)),
    X_cls_train_bal,
    y_cls_train_bal,
)
baseline_reg = train_models(
    get_supervised_models(task="regression", preprocessor=build_preprocessor(reg_num, reg_cat)),
    X_reg_train,
    y_reg_train,
)

display(evaluate_classification(baseline_cls, X_cls_train_bal, y_cls_train_bal, X_cls_test, y_cls_test))
display(evaluate_regression(baseline_reg, X_reg_train, y_reg_train, X_reg_test, y_reg_test))
"""
        ),
        code(
            r"""
# GridSearch para clasificación: buscamos mejorar recall/F1 sin tocar test.
rf_classifier = Pipeline([
    ("preprocessor", build_preprocessor(cls_num, cls_cat)),
    ("model", RandomForestClassifier(random_state=42, class_weight="balanced")),
])

param_grid_cls = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [4, 8, None],
    "model__min_samples_leaf": [1, 3, 5],
}

grid_cls = GridSearchCV(
    rf_classifier,
    param_grid=param_grid_cls,
    scoring="f1",
    cv=3,
    n_jobs=-1,
)
grid_cls.fit(X_cls_train_bal, y_cls_train_bal)

print("Mejores parámetros clasificación:")
print(grid_cls.best_params_)
print("Mejor F1 CV:", round(grid_cls.best_score_, 4))
"""
        ),
        code(
            r"""
# RandomizedSearch para regresión: reducimos RMSE ajustando el bosque aleatorio.
rf_regressor = Pipeline([
    ("preprocessor", build_preprocessor(reg_num, reg_cat)),
    ("model", RandomForestRegressor(random_state=42)),
])

param_dist_reg = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [4, 8, 12, None],
    "model__min_samples_leaf": [1, 2, 4, 6],
    "model__max_features": ["sqrt", 0.7, 1.0],
}

random_reg = RandomizedSearchCV(
    rf_regressor,
    param_distributions=param_dist_reg,
    n_iter=12,
    scoring="neg_root_mean_squared_error",
    cv=3,
    random_state=42,
    n_jobs=-1,
)
random_reg.fit(X_reg_train, y_reg_train)

print("Mejores parámetros regresión:")
print(random_reg.best_params_)
print("Mejor RMSE CV:", round(-random_reg.best_score_, 4))
"""
        ),
        code(
            r"""
# Evaluación final de modelos optimizados sobre test.
optimized_cls_metrics = evaluate_classification(
    {"optimized_random_forest": grid_cls.best_estimator_},
    X_cls_train_bal,
    y_cls_train_bal,
    X_cls_test,
    y_cls_test,
)
optimized_reg_metrics = evaluate_regression(
    {"optimized_random_forest_regressor": random_reg.best_estimator_},
    X_reg_train,
    y_reg_train,
    X_reg_test,
    y_reg_test,
)

display(optimized_cls_metrics)
display(optimized_reg_metrics)
"""
        ),
        md(
            """
            ## Lectura de optimización

            La optimización no se presenta como una búsqueda automática sin criterio. En
            clasificación se usa `GridSearchCV` porque el espacio de búsqueda es pequeño y
            conviene revisar combinaciones concretas de profundidad, número de árboles y
            tamaño mínimo de hoja. En regresión se usa `RandomizedSearchCV` porque el espacio
            es más amplio y una búsqueda aleatoria permite explorar más configuraciones con
            un costo razonable.

            El punto clave es que la búsqueda se realiza sobre entrenamiento con validación
            cruzada. El test queda reservado para la comparación final, de modo que la mejora
            observada no sea consecuencia de ajustar hiperparámetros mirando los datos de
            evaluación. Esta separación es una práctica central de machine learning aplicado.

            Si la optimización mejora F1 o reduce RMSE, se puede defender como una mejora real
            del modelo. Si la mejora fuera pequeña, igualmente tendría valor porque confirma
            que el baseline ya estaba razonablemente configurado. En ambos casos, el análisis
            muestra madurez: se evalúa el impacto, no solo se ejecuta una función de Scikit-learn.

            Para producción académica, el siguiente paso no sería agrandar indefinidamente la
            grilla, sino validar por semestre o cohorte. Eso permitiría comprobar si el modelo
            generaliza a nuevos periodos y no solo al corte histórico disponible.
            """
        ),
    ]
    write_notebook("04_hyperparameter_optimization.ipynb", cells)


def notebook_05():
    cells = [
        md(
            """
            # 05 - Análisis final e interpretación

            Este notebook consolida los resultados generados por el sistema, explica la
            utilidad del modelo y deja una lectura final para la entrega.
            """
        ),
        code(SETUP),
        code(
            r"""
import json
import pandas as pd

# Cargamos resultados persistidos por el módulo de modelamiento.
paths = {
    "classification": RESULTS_DIR / "metrics" / "classification_metrics.csv",
    "classification_balanced": RESULTS_DIR / "metrics" / "classification_metrics_balanced.csv",
    "regression": RESULTS_DIR / "metrics" / "regression_metrics.csv",
    "gridsearch_classifier": RESULTS_DIR / "metrics" / "gridsearch_classifier.json",
    "randomsearch_regressor": RESULTS_DIR / "metrics" / "randomsearch_regressor.json",
    "unsupervised": RESULTS_DIR / "metrics" / "unsupervised_pca_kmeans.json",
    "unsupervised_comparison": RESULTS_DIR / "metrics" / "unsupervised_model_comparison.csv",
    "classification_predictions": RESULTS_DIR / "test_outputs" / "classification_test_predictions.csv",
    "regression_predictions": RESULTS_DIR / "test_outputs" / "regression_test_predictions.csv",
}

for name, path in paths.items():
    print(name, "->", path.exists(), path)
"""
        ),
        code(
            r"""
classification = pd.read_csv(paths["classification"])
balanced = pd.read_csv(paths["classification_balanced"])
regression = pd.read_csv(paths["regression"])
with open(paths["gridsearch_classifier"], encoding="utf-8") as f:
    gridsearch_classifier = json.load(f)
with open(paths["randomsearch_regressor"], encoding="utf-8") as f:
    randomsearch_regressor = json.load(f)

with open(paths["unsupervised"], encoding="utf-8") as f:
    unsupervised = json.load(f)
unsupervised_comparison = pd.read_csv(paths["unsupervised_comparison"])

display(classification)
display(balanced)
display(regression)
display(unsupervised_comparison)
display(pd.Series(gridsearch_classifier, name="valor").to_frame())
display(pd.Series(randomsearch_regressor, name="valor").to_frame())
display(pd.Series(unsupervised, name="valor").to_frame())
"""
        ),
        code(
            r"""
# Revisamos predicciones de test con datos reales de alumnos para explicar la salida.
cls_pred = pd.read_csv(paths["classification_predictions"])
reg_pred = pd.read_csv(paths["regression_predictions"])

display(cls_pred.head(10))
display(reg_pred.head(10))
print("Filas de test clasificación:", len(cls_pred))
print("Filas de test regresión:", len(reg_pred))
"""
        ),
        code(
            r"""
# Ordenamos casos de mayor riesgo para priorizar intervención académica.
risk_cols = [
    "id_estudiante",
    "carrera",
    "sede",
    "nombre_asignatura",
    "tasa_asistencia",
    "promedio_evaluaciones_tempranas",
    "y_real_aprobado",
    "y_pred_aprobado",
    "probabilidad_aprobacion",
]

available_risk_cols = [col for col in risk_cols if col in cls_pred.columns]
riesgo = cls_pred[available_risk_cols].sort_values("probabilidad_aprobacion").head(15)
display(riesgo)
"""
        ),
        md(
            """
            ## Interpretación final

            El sistema resuelve un problema real: priorizar acompañamiento académico antes de
            que el resultado final esté decidido. La clasificación permite ordenar casos por
            probabilidad de aprobación, la regresión entrega una estimación aproximada de nota
            final y el análisis no supervisado identifica perfiles de comportamiento sin usar
            la etiqueta. Juntos, estos tres enfoques convierten datos administrativos en una
            herramienta de apoyo para tutores, docentes y coordinación.

            La métrica más importante no es una sola para todos los escenarios. Para una alerta
            temprana, recall y F1 son centrales porque el costo de no detectar a un estudiante
            en riesgo puede ser alto. Precision ayuda a controlar cuántos casos derivados
            realmente requieren atención. ROC-AUC revisa separación global de probabilidades y
            log loss evalúa si esas probabilidades están siendo razonables, no solo si la clase
            final coincide.

            En regresión, el RMSE se interpreta como error en escala de nota. Su valor no debe
            usarse para decidir automáticamente si alguien aprueba o reprueba, sino para medir
            la magnitud del riesgo. Un estudiante con baja probabilidad de aprobación, baja
            asistencia y nota estimada débil debería ser priorizado para revisión humana.

            El aprendizaje no supervisado aporta una lectura distinta: no pregunta quién aprueba,
            sino qué patrones se parecen. Eso permite diseñar intervenciones más finas. Por
            ejemplo, no es lo mismo un grupo con baja asistencia que otro con asistencia aceptable
            pero evaluaciones tempranas débiles. El primero puede requerir seguimiento de
            asistencia; el segundo, reforzamiento académico focalizado.

            La recomendación final es usar el modelo como semáforo de priorización, nunca como
            veredicto automático. La salida debe activar conversación, tutoría y revisión
            docente. Desde la mirada de ciencia de datos, el valor del proyecto está en haber
            conectado contexto, datos reales, métricas, validación y una decisión accionable.
            """
        ),
    ]
    write_notebook("05_final_analysis.ipynb", cells)


def notebook_06():
    cells = [
        md(
            """
            # 06 - Modelos no supervisados y KNN exploratorio

            Este notebook usa variables reales derivadas del dataset universitario para
            descubrir perfiles sin mirar la etiqueta de aprobación. Se comparan KMeans,
            DBSCAN y clustering jerárquico; además se aplica la técnica del codo para
            elegir `k` en KMeans y se usa KNN como herramienta exploratoria para encontrar
            estudiantes similares.
            """
        ),
        code(SETUP),
        code(
            r"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from evparcial.ml.model_training import build_preprocessor
from evparcial.ml.unsupervised_analysis import (
    compare_unsupervised_methods,
    run_pca_kmeans,
    select_unsupervised_features,
)

sns.set_theme(style="whitegrid", palette="Set2")

df = pd.read_csv(DATA_MODEL)
X_unsup, num_cols, cat_cols = select_unsupervised_features(df)

print("Datos usados por no supervisado:", X_unsup.shape)
print("Numéricas:", num_cols)
print("Categóricas:", cat_cols)
display(X_unsup.head())
"""
        ),
        code(
            r"""
# Preprocesamos variables numéricas y categóricas reales para clustering.
preprocessor = build_preprocessor(num_cols, cat_cols)
X_prepared = preprocessor.fit_transform(X_unsup)

print("Matriz preparada para no supervisado:", X_prepared.shape)
"""
        ),
        code(
            r"""
# Técnica del codo para KMeans: comparamos inercia y silhouette entre distintos k.
elbow_rows = []
for k in range(2, 9):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = kmeans.fit_predict(X_prepared)
    elbow_rows.append({
        "k": k,
        "inercia": kmeans.inertia_,
        "silhouette": silhouette_score(X_prepared, labels),
    })

elbow_df = pd.DataFrame(elbow_rows)
display(elbow_df)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.lineplot(data=elbow_df, x="k", y="inercia", marker="o", ax=axes[0])
axes[0].set_title("Técnica del codo para KMeans")
axes[0].set_xlabel("Cantidad de clusters")
axes[0].set_ylabel("Inercia")

sns.lineplot(data=elbow_df, x="k", y="silhouette", marker="o", ax=axes[1])
axes[1].set_title("Silhouette por cantidad de clusters")
axes[1].set_xlabel("Cantidad de clusters")
axes[1].set_ylabel("Silhouette")
plt.show()
"""
        ),
        code(
            r"""
# Comparamos tres técnicas no supervisadas en el mismo espacio PCA.
# KMeans busca centroides, DBSCAN busca densidad y jerárquico construye grupos por cercanía.
comparison, labels_by_method, coords_df = compare_unsupervised_methods(
    X_unsup,
    num_cols,
    cat_cols,
    n_clusters=3,
)

display(comparison)

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True, sharey=True)
for ax, method in zip(axes, ["KMeans", "DBSCAN", "Agglomerative"]):
    plot_df = coords_df.copy()
    plot_df["cluster"] = labels_by_method[method].astype(str)
    sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="cluster", palette="Set2", ax=ax, s=35)
    ax.set_title(method)
    ax.legend(title="cluster", fontsize=8)
plt.suptitle("Comparación de clustering sobre PCA")
plt.tight_layout()
plt.show()
"""
        ),
        code(
            r"""
# Entrenamos el modelo no supervisado final con k=3, consistente con el pipeline.
clustered, metrics, profile, loadings = run_pca_kmeans(
    X_unsup,
    num_cols,
    cat_cols,
    n_clusters=3,
)

display(pd.Series(metrics, name="valor").to_frame())
display(profile)
display(loadings.head(15))
"""
        ),
        code(
            r"""
# Visualizamos clusters en dos componentes principales.
fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(
    data=clustered,
    x="PC1",
    y="PC2",
    hue="cluster",
    palette="Set2",
    alpha=0.8,
    ax=ax,
)
ax.set_title("Clusters de estudiantes en PCA")
ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")
plt.show()
"""
        ),
        code(
            r"""
# KNN exploratorio: no predice aprobación; busca estudiantes similares.
# La curva usa la distancia promedio al vecino k para elegir una vecindad razonable.
knn_rows = []
for k in range(2, 16):
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X_prepared)
    distances, _ = nn.kneighbors(X_prepared)
    knn_rows.append({
        "k": k,
        "distancia_promedio_al_vecino_k": distances[:, -1].mean(),
    })

knn_elbow = pd.DataFrame(knn_rows)
display(knn_elbow)

fig, ax = plt.subplots(figsize=(8, 4))
sns.lineplot(data=knn_elbow, x="k", y="distancia_promedio_al_vecino_k", marker="o", ax=ax)
ax.set_title("Codo exploratorio para vecindad KNN")
ax.set_xlabel("Cantidad de vecinos")
ax.set_ylabel("Distancia promedio")
plt.show()
"""
        ),
        code(
            r"""
# Ejemplo de casos similares para un estudiante de test exploratorio.
selected_index = 0
k_neighbors = 6
nn = NearestNeighbors(n_neighbors=k_neighbors)
nn.fit(X_prepared)
distances, indices = nn.kneighbors(X_prepared[selected_index:selected_index + 1])

similar_cases = df.iloc[indices[0]].copy()
similar_cases["distancia_knn"] = distances[0]

cols_to_show = [
    "id_estudiante",
    "carrera",
    "sede",
    "nombre_asignatura",
    "tasa_asistencia",
    "promedio_evaluaciones_tempranas",
    "nota_final_ponderada",
    "aprobado",
    "distancia_knn",
]
display(similar_cases[[col for col in cols_to_show if col in similar_cases.columns]])
"""
        ),
        md(
            """
            ## Qué observa KNN

            KNN observa el espacio de características preparado: asistencia, evaluaciones
            tempranas, carga académica, asignatura, carrera, sede y estado de matrícula.
            Su salida no es una predicción final; sirve para explicar un caso mostrando
            alumnos históricamente parecidos y revisar qué ocurrió con ellos.

            En la comparación no supervisada, KMeans queda como segmentación principal
            porque produce grupos accionables, sin puntos ruido y fáciles de comunicar a un
            equipo académico. DBSCAN obtiene buen silhouette, pero separa más grupos y marca
            ruido; eso puede ser útil para detectar casos atípicos, aunque no siempre es la
            mejor forma de diseñar una estrategia institucional simple. El método jerárquico
            funciona como contraste: permite revisar si una partición parecida aparece sin
            depender de centroides.

            Esta parte es importante para la defensa porque muestra criterio: no se eligió el
            algoritmo solo por la métrica más alta. Se evaluó la utilidad del resultado. En un
            contexto educativo, tres perfiles claros pueden ser más accionables que una
            segmentación demasiado fragmentada. El objetivo no es producir clusters elegantes,
            sino perfiles que ayuden a decidir qué tipo de apoyo conviene priorizar.

            KNN complementa esa lectura al nivel de caso. Si un tutor pregunta por qué un
            estudiante fue marcado como riesgoso, se pueden mostrar registros históricamente
            similares y observar su asistencia, primeras evaluaciones y resultado final. Esa
            explicación por vecinos hace que el modelo sea más transparente y conversable.
            """
        ),
    ]
    write_notebook("06_unsupervised_modeling.ipynb", cells)


if __name__ == "__main__":
    NOTEBOOKS_DIR.mkdir(exist_ok=True)
    notebook_01()
    notebook_02()
    notebook_03()
    notebook_04()
    notebook_05()
    notebook_06()
