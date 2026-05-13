
"""Definición y entrenamiento de modelos supervisados."""
from __future__ import annotations

from typing import Literal

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

RANDOM_STATE = 42


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Crea un preprocesador común para variables numéricas y categóricas."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, num_cols),
        ("cat", categorical_pipe, cat_cols),
    ])


def get_supervised_models(task: Literal["classification", "regression"], preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    """Devuelve múltiples modelos en formato Pipeline para comparación justa."""
    if task == "classification":
        estimators = {
            "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
            "decision_tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE, class_weight="balanced"),
            "random_forest": RandomForestClassifier(n_estimators=80, max_depth=8, random_state=RANDOM_STATE, class_weight="balanced"),
            "knn": KNeighborsClassifier(n_neighbors=7),
        }
    else:
        estimators = {
            "linear_regression": LinearRegression(),
            "decision_tree_regressor": DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
            "random_forest_regressor": RandomForestRegressor(n_estimators=80, max_depth=8, random_state=RANDOM_STATE),
        }
    return {name: Pipeline([("preprocessor", preprocessor), ("model", model)]) for name, model in estimators.items()}


def train_models(models: dict[str, Pipeline], X_train, y_train) -> dict[str, Pipeline]:
    """Entrena todos los modelos recibidos."""
    trained = {}
    for name, model in models.items():
        trained[name] = model.fit(X_train, y_train)
    return trained
