from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.append(str(Path.cwd() / "src"))


def test_kedro_default_pipeline_is_registered() -> None:
    pytest.importorskip("kedro")

    from evparcial.pipeline_registry import register_pipelines

    pipelines = register_pipelines()

    assert "__default__" in pipelines
    assert len(pipelines["__default__"].nodes) > 0


def test_feature_selection_avoids_target_leakage() -> None:
    from evparcial.ml.data_preprocessing import select_features

    df = pd.read_csv("data/03_primary/dataset_universitario.csv", encoding="latin1")
    X_cls, _, _, _ = select_features(df, task="classification")
    X_reg, y_reg, _, _ = select_features(df, task="regression")
    _, y_cls, _, _ = select_features(df, task="classification")

    leakage_columns = {
        "aprobado",
        "nota_final_ponderada",
        "nota_promedio",
        "nota_minima",
        "nota_maxima",
        "resultado_academico",
        "riesgo_academico",
    }

    assert leakage_columns.isdisjoint(X_cls.columns)
    assert leakage_columns.isdisjoint(X_reg.columns)
    assert "nota_eval_1" in X_cls.columns
    assert "promedio_evaluaciones_tempranas" in X_reg.columns
    assert not y_cls.isna().any()
    assert not y_reg.isna().any()


def test_class_balancing_only_changes_training_distribution() -> None:
    from evparcial.ml.data_preprocessing import (
        balance_classification_training_data,
        make_train_test_split,
    )

    df = pd.read_csv("data/03_primary/dataset_universitario.csv", encoding="latin1")
    split = make_train_test_split(df, task="classification")

    X_balanced, y_balanced = balance_classification_training_data(
        split.X_train, split.y_train
    )

    assert len(X_balanced) == len(y_balanced)
    assert y_balanced.value_counts().nunique() == 1
    assert len(split.X_test) == len(split.y_test)


def test_streamlit_uses_exported_test_outputs_only() -> None:
    cls_test = pd.read_csv("results/test_outputs/classification_test_predictions.csv")
    reg_test = pd.read_csv("results/test_outputs/regression_test_predictions.csv")

    assert {"y_real_aprobado", "y_pred_aprobado", "probabilidad_aprobacion"}.issubset(cls_test.columns)
    assert {"y_real_nota_final", "y_pred_nota_final", "error_absoluto"}.issubset(reg_test.columns)
    assert len(cls_test) > 0
    assert len(reg_test) > 0
