
"""Funciones de preparación de datos para el caso Educación Universitaria.

El módulo deja explícito el contrato de entrada/salida para que el flujo sea
reproducible en notebooks, scripts o Kedro.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "nota_promedio", "nota_minima", "nota_maxima", "cantidad_evaluaciones",
    "ponderacion_total", "nota_final_ponderada", "nota_eval_1", "nota_eval_2",
    "promedio_evaluaciones_tempranas", "brecha_eval_1_2", "tendencia_notas",
    "ponderacion_temprana", "evaluaciones_tempranas",
    "proporcion_evaluaciones_tempranas", "total_clases", "presentes",
    "ausentes", "justificados", "tardanzas", "tasa_asistencia",
    "asistencia_no_justificada", "tasa_inasistencia_no_justificada",
    "tasa_tardanza", "tasa_presencia_estricta",
    "tiene_calificacion", "tiene_eval_1", "tiene_eval_2", "tiene_asistencia",
    "carga_asignaturas", "antiguedad_ingreso", "semestre", "anio", "anio_ingreso",
]
CATEGORICAL_FEATURES = [
    "carrera", "sede", "estado_matricula", "nombre_asignatura", "seccion", "riesgo_academico",
]
TARGET_CLASSIFICATION = "aprobado"
TARGET_REGRESSION = "nota_final_ponderada"

IDENTIFIER_COLUMNS = [
    "id_inscripcion", "id_estudiante", "nombre", "rut", "email", "docente", "codigo_asignatura",
]
CLASSIFICATION_LEAKAGE_COLUMNS = [
    TARGET_CLASSIFICATION,
    TARGET_REGRESSION,
    "nota_promedio",
    "nota_minima",
    "nota_maxima",
    "resultado_academico",
    "riesgo_academico",
]
REGRESSION_LEAKAGE_COLUMNS = [
    TARGET_REGRESSION,
    TARGET_CLASSIFICATION,
    "nota_promedio",
    "nota_minima",
    "nota_maxima",
    "resultado_academico",
    "riesgo_academico",
]

@dataclass(frozen=True)
class DatasetSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Carga el dataset integrado y valida que tenga registros."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de datos: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("El dataset está vacío; no es posible modelar.")
    return df


def clean_for_modeling(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica limpieza defensiva para modelado sin modificar el DataFrame original."""
    data = df.copy()
    data = data.drop_duplicates()

    # Validamos que existan los targets, pero no los imputamos:
    # si una inscripción no tiene nota real, no debe entrar al entrenamiento supervisado.
    required_targets = {TARGET_CLASSIFICATION, TARGET_REGRESSION}
    missing_targets = sorted(required_targets - set(data.columns))
    if missing_targets:
        raise ValueError(f"Faltan columnas objetivo requeridas: {missing_targets}")

    for col in NUMERIC_FEATURES + [TARGET_REGRESSION, TARGET_CLASSIFICATION]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    # Solo imputamos variables predictoras numéricas; los targets se filtran en select_features.
    feature_numeric_cols = [
        col for col in NUMERIC_FEATURES if col not in {TARGET_REGRESSION, TARGET_CLASSIFICATION}
    ]
    for col in feature_numeric_cols:
        if col in data.columns:
            data[col] = data[col].fillna(data[col].median())

    # Las variables categóricas faltantes se completan con la moda para que el pipeline no falle.
    for col in CATEGORICAL_FEATURES:
        if col in data.columns:
            mode = data[col].mode(dropna=True)
            data[col] = data[col].fillna(mode.iloc[0] if not mode.empty else "Sin dato")
    return data


def select_features(df: pd.DataFrame, task: Literal["classification", "regression"] = "classification") -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Selecciona X, y y columnas por tipo para pipelines de Scikit-learn."""
    data = clean_for_modeling(df)

    # El entrenamiento supervisado usa solo inscripciones con target real.
    if "tiene_calificacion" in data.columns:
        data = data[data["tiene_calificacion"].eq(1)].copy()
    target = TARGET_CLASSIFICATION if task == "classification" else TARGET_REGRESSION
    data = data[data[target].notna()].copy()

    if task == "classification":
        data[target] = data[target].astype(int)

    # Quitamos identificadores y variables que revelan el resultado final para evitar fuga.
    leakage_cols = CLASSIFICATION_LEAKAGE_COLUMNS if task == "classification" else REGRESSION_LEAKAGE_COLUMNS
    drop_cols = IDENTIFIER_COLUMNS + leakage_cols
    feature_cols = [c for c in data.columns if c not in drop_cols]
    if not feature_cols:
        raise ValueError("No quedan columnas predictoras despues de aplicar la seleccion de variables.")
    X = data[feature_cols]
    y = data[target]
    num_cols = [c for c in NUMERIC_FEATURES if c in X.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in X.columns]
    return X, y, num_cols, cat_cols


def make_train_test_split(df: pd.DataFrame, task: Literal["classification", "regression"] = "classification") -> DatasetSplit:
    """Construye split reproducible con estratificación cuando corresponde."""
    X, y, _, _ = select_features(df, task=task)
    stratify = y if task == "classification" and y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=stratify
    )
    return DatasetSplit(X_train, X_test, y_train, y_test)


def balance_classification_training_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    strategy: Literal["oversample_minority"] = "oversample_minority",
) -> tuple[pd.DataFrame, pd.Series]:
    """Balancea solo entrenamiento mediante sobremuestreo de la clase minoritaria."""
    if strategy != "oversample_minority":
        raise ValueError(f"Estrategia de balanceo no soportada: {strategy}")

    train_df = X_train.copy()
    train_df[TARGET_CLASSIFICATION] = y_train.to_numpy()
    counts = train_df[TARGET_CLASSIFICATION].value_counts()
    if len(counts) < 2 or counts.nunique() == 1:
        return X_train.copy(), y_train.copy()

    majority_class = counts.idxmax()
    majority = train_df[train_df[TARGET_CLASSIFICATION] == majority_class]
    balanced_parts = [majority]
    for class_value in counts.index:
        if class_value == majority_class:
            continue
        minority = train_df[train_df[TARGET_CLASSIFICATION] == class_value]
        balanced_parts.append(
            resample(
                minority,
                replace=True,
                n_samples=len(majority),
                random_state=RANDOM_STATE + int(class_value),
            )
        )

    balanced = (
        pd.concat(balanced_parts, ignore_index=True)
        .sample(frac=1, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )
    y_balanced = balanced[TARGET_CLASSIFICATION].astype(int)
    X_balanced = balanced.drop(columns=[TARGET_CLASSIFICATION])
    return X_balanced, y_balanced
