from __future__ import annotations

import pandas as pd

from evparcial.ml.data_preprocessing import (
    balance_classification_training_data,
    make_train_test_split,
    select_features,
)
from evparcial.ml.model_evaluation import evaluate_classification, evaluate_regression
from evparcial.ml.model_training import (
    build_preprocessor,
    get_supervised_models,
    train_models,
)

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


def _model_input_frame(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_name: str,
) -> pd.DataFrame:
    train = X_train.copy()
    train[target_name] = y_train.to_numpy()
    train["split"] = "train"

    test = X_test.copy()
    test[target_name] = y_test.to_numpy()
    test["split"] = "test"

    return pd.concat([train, test], axis=0).reset_index(drop=True)


def train_classification_kedro(
    dataset_universitario: pd.DataFrame,
) -> tuple[pd.DataFrame, object, pd.DataFrame, pd.DataFrame]:
    """Entrena clasificacion dentro de Kedro y exporta capas 05/06/07."""
    split = make_train_test_split(dataset_universitario, task="classification")
    _, _, num_cols, cat_cols = select_features(dataset_universitario, task="classification")
    model_input = _model_input_frame(
        split.X_train,
        split.y_train,
        split.X_test,
        split.y_test,
        target_name="aprobado",
    )

    X_balanced, y_balanced = balance_classification_training_data(
        split.X_train,
        split.y_train,
    )
    preprocessor = build_preprocessor(num_cols, cat_cols)
    models = get_supervised_models("classification", preprocessor)
    trained = train_models(models, X_balanced, y_balanced)
    metrics = evaluate_classification(
        trained,
        X_balanced,
        y_balanced,
        split.X_test,
        split.y_test,
    )

    best_name = str(metrics.iloc[0]["modelo"])
    best_model = trained[best_name]
    y_pred = best_model.predict(split.X_test)
    if hasattr(best_model, "predict_proba"):
        score = best_model.predict_proba(split.X_test)[:, 1]
    else:
        score = y_pred

    metadata = dataset_universitario.loc[
        split.X_test.index,
        [col for col in METADATA_COLUMNS if col in dataset_universitario.columns],
    ].reset_index(drop=True)
    predictions = pd.concat([metadata, split.X_test.reset_index(drop=True)], axis=1)
    predictions["y_real_aprobado"] = split.y_test.to_numpy()
    predictions["y_pred_aprobado"] = y_pred
    predictions["probabilidad_aprobacion"] = score
    predictions["modelo"] = best_name

    return model_input, best_model, predictions, metrics


def train_regression_kedro(
    dataset_universitario: pd.DataFrame,
) -> tuple[pd.DataFrame, object, pd.DataFrame, pd.DataFrame]:
    """Entrena regresion dentro de Kedro y exporta capas 05/06/07."""
    split = make_train_test_split(dataset_universitario, task="regression")
    _, _, num_cols, cat_cols = select_features(dataset_universitario, task="regression")
    model_input = _model_input_frame(
        split.X_train,
        split.y_train,
        split.X_test,
        split.y_test,
        target_name="nota_final_ponderada",
    )

    preprocessor = build_preprocessor(num_cols, cat_cols)
    models = get_supervised_models("regression", preprocessor)
    trained = train_models(models, split.X_train, split.y_train)
    metrics = evaluate_regression(
        trained,
        split.X_train,
        split.y_train,
        split.X_test,
        split.y_test,
    )

    best_name = str(metrics.iloc[0]["modelo"])
    best_model = trained[best_name]
    y_pred = best_model.predict(split.X_test)

    metadata = dataset_universitario.loc[
        split.X_test.index,
        [col for col in METADATA_COLUMNS if col in dataset_universitario.columns],
    ].reset_index(drop=True)
    predictions = pd.concat([metadata, split.X_test.reset_index(drop=True)], axis=1)
    predictions["y_real_nota_final"] = split.y_test.to_numpy()
    predictions["y_pred_nota_final"] = y_pred
    predictions["error_absoluto"] = (
        predictions["y_real_nota_final"] - predictions["y_pred_nota_final"]
    ).abs()
    predictions["modelo"] = best_name

    return model_input, best_model, predictions, metrics
