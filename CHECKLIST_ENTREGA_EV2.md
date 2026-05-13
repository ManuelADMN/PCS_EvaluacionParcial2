# Checklist de entrega — Evaluación Parcial 2

## Encargo

- [x] Proyecto organizado y reproducible.
- [x] Notebooks numerados del 01 al 05.
- [x] Código modular en `src/evparcial/ml/`.
- [x] Wrappers de compatibilidad en `src/data_preprocessing.py`, `src/model_training.py`, `src/model_evaluation.py`, `src/hyperparameter_tuning.py`.
- [x] Modelos supervisados de clasificación y regresión.
- [x] Pipelines de Scikit-learn con imputación, escalamiento y One-Hot Encoding.
- [x] Validación cruzada y múltiples métricas.
- [x] Optimización con GridSearchCV y RandomizedSearchCV.
- [x] Aprendizaje no supervisado con PCA + KMeans.
- [x] Métricas exportadas en `results/metrics/`.
- [x] Visualizaciones exportadas en `plots/`.
- [x] Modelos serializados en `models/trained_models/`.
- [x] Informe técnico en `docs/InformeTecnico_EV2.md`.
- [x] README actualizado con instrucciones de ejecución.
- [x] Selección de variables revisada para evitar fuga de información en clasificación y regresión.
- [x] Pruebas automatizadas básicas para pipeline Kedro y selección de features.
- [x] Dataset enriquecido solo con variables derivadas de datos reales de calificaciones y asistencia.
- [x] Balanceo de clases por sobremuestreo en entrenamiento y comparación documentada.
- [x] Callbacks de Kedro registrados para trazabilidad de ejecución.

## Comando principal

```bash
pip install -r requirements.txt
pip install -e .
python -m evparcial.ml.run_full_modeling
```

## Resultados principales generados

- Problema de negocio: alerta temprana de riesgo/rendimiento académico para priorizar apoyo estudiantil.
- Entrenamiento supervisado: 425 inscripciones con calificación real registrada.
- Clasificación balanceada: Logistic Regression, F1 test 0.839 y recall 0.929.
- Mejor modelo de regresión: Random Forest Regressor, RMSE test 1.215.
- Clustering: PCA + KMeans con 3 clusters, silhouette 0.558.
