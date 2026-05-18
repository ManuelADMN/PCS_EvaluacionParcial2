# Checklist de Entrega - Evaluación Parcial 2

## Encargo

- [x] Proyecto organizado y reproducible.
- [x] Notebooks numerados del 01 al 06.
- [x] Código modular en `src/evparcial/ml/`.
- [x] Pipelines de Kedro ejecutan desde datos crudos hasta `dataset_universitario_modelo`.
- [x] Modelos supervisados de clasificación y regresión.
- [x] Split train/test visible en notebooks.
- [x] Balanceo de clases aplicado solo sobre train.
- [x] Métricas supervisadas sobre test y validación cruzada.
- [x] Optimización con GridSearchCV y RandomizedSearchCV.
- [x] Notebook no supervisado con PCA, KMeans, DBSCAN, clustering jerárquico, técnica del codo y KNN exploratorio.
- [x] Streamlit usa predicciones generadas desde test.
- [x] Métricas exportadas en `results/metrics/`.
- [x] Visualizaciones exportadas en `plots/`.
- [x] Modelos serializados en `models/trained_models/`.
- [x] README actualizado con explicación de modelos, outputs y glosario.
- [x] Informe técnico final en `docs/InformeTecnico_EV2.md`.
- [x] Guion de presentación en `docs/Presentacion_EV2.md`.
- [x] Defensa por indicador en `docs/Defensa_Rubrica_EV2.md`.
- [x] Ficha técnica y ética del modelo en `docs/Ficha_Modelo_EV2.md`.
- [x] Notebooks reconstruidos en UTF-8 con tildes y ñ correctas.
- [x] Variables enriquecidas derivadas solo desde datos reales.
- [x] Callbacks de Kedro registrados para trazabilidad.

## Comando Principal

```bash
pip install -r requirements.txt
pip install -e .
kedro run
python -m evparcial.ml.run_full_modeling
```

## Resultados Principales

- Problema de negocio: alerta temprana de riesgo académico.
- Clasificación: predice `aprobado`.
- Regresión: predice `nota_final_ponderada`.
- No supervisado: compara PCA + KMeans, DBSCAN y clustering jerárquico sin usar target.
- KNN exploratorio: encuentra inscripciones similares para explicar casos.

## Métricas Actuales

- Mejor clasificación balanceada: Logistic Regression.
- F1 test clasificación: `0.839`.
- Recall test clasificación: `0.929`.
- ROC-AUC clasificación: `0.876`.
- Mejor regresión: Random Forest Regressor.
- RMSE test regresión: `1.215`.
- MAE test regresión: `0.819`.
- R2 test regresión: `0.378`.
- KMeans: 3 clusters.
- Comparación no supervisada exportada en `unsupervised_model_comparison.csv`.
- Silhouette: `0.772`.
- Calinski-Harabasz: `2399.797`.
- Davies-Bouldin: `0.388`.

## Notebooks

- [x] `notebooks/01_exploratory_analysis.ipynb`
- [x] `notebooks/02_supervised_modeling.ipynb`
- [x] `notebooks/03_model_evaluation.ipynb`
- [x] `notebooks/04_hyperparameter_optimization.ipynb`
- [x] `notebooks/05_final_analysis.ipynb`
- [x] `notebooks/06_unsupervised_modeling.ipynb`

## Verificación Ejecutada

- [x] `kedro run`
- [x] Ejecución completa de notebooks 01 a 06 con `nbclient`.
- [x] Limpieza de caracteres corruptos en notebooks.
