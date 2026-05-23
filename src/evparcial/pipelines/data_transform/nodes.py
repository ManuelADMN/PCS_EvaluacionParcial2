from __future__ import annotations

import numpy as np
import pandas as pd

from evparcial.utils import min_max_scale


def build_dataset_universitario(
    estudiantes_clean: pd.DataFrame,
    inscripciones_clean: pd.DataFrame,
    calificaciones_clean: pd.DataFrame,
    asistencia_clean: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Consolidamos calificaciones reales por inscripción para construir el target final.
    calificaciones_grouped = calificaciones_clean.groupby("id_inscripcion", dropna=False)
    calificaciones_agg = calificaciones_grouped.agg(
        nota_promedio=("nota", "mean"),
        nota_minima=("nota", "min"),
        nota_maxima=("nota", "max"),
        cantidad_evaluaciones=("id_calificacion", "nunique"),
        ponderacion_total=("ponderacion", "sum"),
    ).reset_index()

    def _weighted_grade(group: pd.DataFrame) -> float:
        weights = group["ponderacion"].fillna(0)
        if weights.sum() <= 0:
            return float(group["nota"].mean())
        return float(np.average(group["nota"], weights=weights))

    weighted = calificaciones_grouped.apply(_weighted_grade)
    calificaciones_agg["nota_final_ponderada"] = (
        weighted.reset_index(drop=True).round(2)
    )

    # Extraemos primeras evaluaciones reales para simular alerta temprana durante el semestre.
    ordered_grades = calificaciones_clean.sort_values(
        ["id_inscripcion", "numero_evaluacion", "fecha", "id_calificacion"]
    )
    grade_pivot = (
        ordered_grades.pivot_table(
            index="id_inscripcion",
            columns="numero_evaluacion",
            values="nota",
            aggfunc="first",
        )
        .rename(columns={1: "nota_eval_1", 2: "nota_eval_2"})
        .reset_index()
    )
    for column in ["nota_eval_1", "nota_eval_2"]:
        if column not in grade_pivot.columns:
            grade_pivot[column] = np.nan
    grade_pivot = grade_pivot[["id_inscripcion", "nota_eval_1", "nota_eval_2"]]

    early_grades = ordered_grades[ordered_grades["numero_evaluacion"].le(2)]
    early_agg = (
        early_grades.groupby("id_inscripcion", dropna=False)
        .agg(
            promedio_evaluaciones_tempranas=("nota", "mean"),
            ponderacion_temprana=("ponderacion", "sum"),
            evaluaciones_tempranas=("id_calificacion", "nunique"),
        )
        .reset_index()
    )
    early_features = grade_pivot.merge(early_agg, on="id_inscripcion", how="left")
    early_features["brecha_eval_1_2"] = (
        early_features["nota_eval_2"] - early_features["nota_eval_1"]
    )
    early_features["tendencia_notas"] = np.select(
        [
            early_features["brecha_eval_1_2"] > 0.2,
            early_features["brecha_eval_1_2"] < -0.2,
        ],
        [1, -1],
        default=0,
    )
    early_features["proporcion_evaluaciones_tempranas"] = (
        early_features["evaluaciones_tempranas"] / 2
    ).clip(0, 1)

    # Convertimos asistencia real en tasas interpretables para gestión académica.
    asistencia_flags = asistencia_clean.assign(
        presente=(asistencia_clean["estado_asistencia"] == "Presente").astype(int),
        ausente=(asistencia_clean["estado_asistencia"] == "Ausente").astype(int),
        justificado=(asistencia_clean["estado_asistencia"] == "Justificado").astype(int),
        tardanza=(asistencia_clean["estado_asistencia"] == "Tardanza").astype(int),
    )

    asistencia_agg = (
        asistencia_flags.groupby("id_inscripcion", dropna=False)
        .agg(
            total_clases=("id_asistencia", "nunique"),
            presentes=("presente", "sum"),
            ausentes=("ausente", "sum"),
            justificados=("justificado", "sum"),
            tardanzas=("tardanza", "sum"),
        )
        .reset_index()
    )
    asistencia_agg["tasa_asistencia"] = (
        (asistencia_agg["presentes"] + asistencia_agg["justificados"])
        / asistencia_agg["total_clases"]
    ).round(4)
    asistencia_agg["asistencia_no_justificada"] = (
        asistencia_agg["ausentes"] + asistencia_agg["tardanzas"]
    )
    asistencia_agg["tasa_inasistencia_no_justificada"] = (
        asistencia_agg["asistencia_no_justificada"] / asistencia_agg["total_clases"]
    ).round(4)
    asistencia_agg["tasa_tardanza"] = (
        asistencia_agg["tardanzas"] / asistencia_agg["total_clases"]
    ).round(4)
    asistencia_agg["tasa_presencia_estricta"] = (
        asistencia_agg["presentes"] / asistencia_agg["total_clases"]
    ).round(4)

    carga_asignaturas = (
        inscripciones_clean.groupby(["id_estudiante", "anio", "semestre"], dropna=False)
        .size()
        .rename("carga_asignaturas")
        .reset_index()
    )

    dataset = (
        inscripciones_clean.merge(
            estudiantes_clean, on="id_estudiante", how="inner"
        )
        .merge(calificaciones_agg, on="id_inscripcion", how="left")
        .merge(early_features, on="id_inscripcion", how="left")
        .merge(asistencia_agg, on="id_inscripcion", how="left")
        .merge(
            carga_asignaturas,
            on=["id_estudiante", "anio", "semestre"],
            how="left",
        )
    )

    dataset["tiene_calificacion"] = dataset["cantidad_evaluaciones"].notna().astype(int)
    dataset["tiene_eval_1"] = dataset["nota_eval_1"].notna().astype(int)
    dataset["tiene_eval_2"] = dataset["nota_eval_2"].notna().astype(int)
    dataset["tiene_asistencia"] = dataset["total_clases"].notna().astype(int)

    # Los conteos faltantes sí pueden ser cero; las notas faltantes no se inventan.
    fill_count_columns = [
        "cantidad_evaluaciones",
        "ponderacion_temprana",
        "evaluaciones_tempranas",
        "total_clases",
        "presentes",
        "ausentes",
        "justificados",
        "tardanzas",
        "asistencia_no_justificada",
        "carga_asignaturas",
    ]
    for column in fill_count_columns:
        dataset[column] = dataset[column].fillna(0)
    dataset["tendencia_notas"] = dataset["tendencia_notas"].fillna(0).round().astype("int64")
    dataset["carga_asignaturas"] = dataset["carga_asignaturas"].round().astype("int64")
    dataset["proporcion_evaluaciones_tempranas"] = dataset[
        "proporcion_evaluaciones_tempranas"
    ].fillna(0)

    dataset["antiguedad_ingreso"] = (
        dataset["anio"] - dataset["anio_ingreso"]
    ).clip(lower=0)

    dataset["resultado_academico"] = pd.cut(
        dataset["nota_final_ponderada"],
        bins=[-np.inf, 3.9, 4.9, 5.9, np.inf],
        labels=["Critico", "En Riesgo", "Aceptable", "Sobresaliente"],
    ).astype("string")

    dataset["riesgo_academico"] = np.select(
        [
            (dataset["nota_final_ponderada"] < 4.0)
            | (dataset["tasa_asistencia"] < 0.70),
            (
                (dataset["nota_final_ponderada"] >= 4.0)
                & (dataset["nota_final_ponderada"] < 5.0)
            )
            | (
                (dataset["tasa_asistencia"] >= 0.70)
                & (dataset["tasa_asistencia"] < 0.85)
            ),
        ],
        ["Alto", "Medio"],
        default="Bajo",
    )

    dataset["aprobado"] = np.where(
        dataset["tiene_calificacion"].eq(1),
        (dataset["nota_final_ponderada"] >= 4.0).astype(int),
        pd.NA,
    )

    dataset = dataset.sort_values(
        ["anio", "semestre", "id_estudiante", "id_inscripcion"]
    ).reset_index(drop=True)

    resumen_asignaturas = (
        dataset.groupby(["anio", "semestre", "nombre_asignatura"], dropna=False)
        .agg(
            estudiantes_inscritos=("id_estudiante", "nunique"),
            nota_final_promedio=("nota_final_ponderada", "mean"),
            asistencia_promedio=("tasa_asistencia", "mean"),
            tasa_aprobacion=("aprobado", "mean"),
        )
        .reset_index()
        .sort_values(["anio", "semestre", "tasa_aprobacion"], ascending=[True, True, False])
    )
    resumen_asignaturas["nota_final_promedio"] = resumen_asignaturas[
        "nota_final_promedio"
    ].round(2)
    resumen_asignaturas["asistencia_promedio"] = resumen_asignaturas[
        "asistencia_promedio"
    ].round(4)
    resumen_asignaturas["tasa_aprobacion"] = pd.to_numeric(
        resumen_asignaturas["tasa_aprobacion"],
        errors="coerce",
    ).round(4)

    return dataset, resumen_asignaturas


def build_dataset_modelo(
    dataset_universitario: pd.DataFrame,
    numeric_columns_to_scale: list[str],
    categorical_columns_to_encode: list[str],
) -> pd.DataFrame:
    """Construye un dataset de modelado sin exponer predictores filtrados.

    El archivo puede conservar targets para analisis, pero no crea features
    escaladas/codificadas desde columnas que revelan el resultado final.
    """
    leakage_columns = {
        "nota_promedio",
        "nota_minima",
        "nota_maxima",
        "nota_final_ponderada",
        "resultado_academico",
        "riesgo_academico",
        "aprobado",
    }
    metadata_columns = [
        "id_inscripcion",
        "id_estudiante",
        "codigo_asignatura",
        "nombre",
        "rut",
        "email",
        "docente",
    ]
    target_columns = ["aprobado", "nota_final_ponderada"]

    safe_numeric = [
        col
        for col in numeric_columns_to_scale
        if col in dataset_universitario.columns and col not in leakage_columns
    ]
    safe_categorical = [
        col
        for col in categorical_columns_to_encode
        if col in dataset_universitario.columns and col not in leakage_columns
    ]
    keep_columns = [
        col
        for col in metadata_columns + safe_numeric + safe_categorical + target_columns
        if col in dataset_universitario.columns
    ]
    base = dataset_universitario[keep_columns].copy()

    scaled = min_max_scale(base, safe_numeric)

    encoded = pd.get_dummies(
        scaled,
        columns=safe_categorical,
        prefix=safe_categorical,
        dtype=int,
    )

    return encoded
