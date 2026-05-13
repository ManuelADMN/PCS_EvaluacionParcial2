
"""Optimización de hiperparámetros con GridSearchCV y RandomizedSearchCV."""
from __future__ import annotations

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

RANDOM_STATE = 42


def grid_search_random_forest_classifier(pipeline, X_train, y_train) -> GridSearchCV:
    param_grid = {
        "model__n_estimators": [50, 100],
        "model__max_depth": [4, 8],
        "model__min_samples_split": [2],
    }
    search = GridSearchCV(
        pipeline, param_grid=param_grid, scoring="f1", cv=3, n_jobs=None, refit=True, verbose=0
    )
    return search.fit(X_train, y_train)


def randomized_search_random_forest_regressor(pipeline, X_train, y_train) -> RandomizedSearchCV:
    param_dist = {
        "model__n_estimators": [50, 100],
        "model__max_depth": [4, 8, None],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
    }
    search = RandomizedSearchCV(
        pipeline, param_distributions=param_dist, n_iter=4, scoring="neg_root_mean_squared_error",
        cv=3, random_state=RANDOM_STATE, n_jobs=None, refit=True, verbose=0
    )
    return search.fit(X_train, y_train)
