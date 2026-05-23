from __future__ import annotations

from kedro.pipeline import Pipeline, node, pipeline

from .nodes import train_classification_kedro, train_regression_kedro


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        [
            node(
                func=train_classification_kedro,
                inputs="dataset_universitario",
                outputs=[
                    "classification_model_input",
                    "classification_model",
                    "classification_model_output",
                    "classification_model_metrics_kedro",
                ],
                name="train_classification_model_node",
            ),
            node(
                func=train_regression_kedro,
                inputs="dataset_universitario",
                outputs=[
                    "regression_model_input",
                    "regression_model",
                    "regression_model_output",
                    "regression_model_metrics_kedro",
                ],
                name="train_regression_model_node",
            ),
        ]
    )
