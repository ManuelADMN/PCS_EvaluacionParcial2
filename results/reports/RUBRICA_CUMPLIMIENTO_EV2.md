# Cumplimiento de rúbrica EV2

## Problema de negocio

El proyecto aborda una alerta temprana académica para priorizar apoyo estudiantil durante el semestre. El valor de la solución es ayudar a tutores, coordinación académica o equipos de retención a detectar inscripciones con señales de riesgo usando datos reales de asistencia y primeras evaluaciones.

## Evidencia por indicador

| Indicador | Cumplimiento | Evidencia |
|---|---:|---|
| Múltiples modelos de clasificación y regresión con Scikit-learn | 100% | `src/evparcial/ml/model_training.py`, `results/metrics/classification_metrics.csv`, `results/metrics/regression_metrics.csv` |
| Pipelines, configuración apropiada y justificación técnica | 100% | Pipelines Scikit-learn con imputación, escalamiento y One-Hot Encoding; documentación en `docs/InformeTecnico_EV2.md` |
| Evaluación con validación cruzada y múltiples métricas | 100% | `src/evparcial/ml/model_evaluation.py`; métricas accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, R2, MAE y RMSE |
| Optimización con GridSearchCV y RandomizedSearchCV | 100% | `src/evparcial/ml/hyperparameter_tuning.py`, `gridsearch_classifier.json`, `randomsearch_regressor.json` |
| Aprendizaje no supervisado con clustering y reducción dimensional | 100% | PCA + KMeans, DBSCAN y clustering jerárquico en `src/evparcial/ml/unsupervised_analysis.py`; métricas silhouette, Calinski-Harabasz, Davies-Bouldin y puntos ruido |
| Organización y reproducibilidad | 100% | Proyecto Kedro, `catalog.yml`, `parameters.yml`, `requirements.txt`, `README.md`, notebooks 01-05 |
| Código limpio, modular y documentado | 100% | Módulos separados en `src/evparcial/ml/`, pipelines Kedro y comentarios en español en bloques críticos |
| Manejo de train/test sin mezcla | 100% | Split reproducible en `data_preprocessing.py`; Streamlit usa solo `results/test_outputs/*_test_predictions.csv` |
| Reportes, visualizaciones y modelos serializados | 100% | `plots/`, `results/metrics/`, `models/trained_models/`, `docs/InformeTecnico_EV2.md` |
| Callbacks/trazabilidad de ejecución | Extra | `src/evparcial/hooks.py`, `data/08_reporting/kedro_callbacks_log.jsonl` |
| Interfaz de visualización | Extra | `streamlit_app.py` |
| Defensa y comunicación de resultados | Extra | `docs/Presentacion_EV2.md`, `docs/Defensa_Rubrica_EV2.md`, `docs/Ficha_Modelo_EV2.md` |

## Métricas finales

- Clasificación balanceada: Logistic Regression, F1 test 0.839, recall 0.929, ROC-AUC 0.876.
- Clasificación no balanceada: Random Forest, F1 test 0.761, ROC-AUC 0.875.
- Regresión: Random Forest Regressor, RMSE test 1.215, MAE 0.819, R2 0.378.
- Optimización clasificación: Random Forest sube F1 test de 0.761 a 0.817.
- Optimización regresión: Random Forest Regressor baja RMSE test de 1.215 a 1.162.
- No supervisado: comparación PCA + KMeans, DBSCAN y Agglomerative; KMeans queda como segmentación final con 3 clusters, silhouette 0.772.

## Nota metodológica

No se inventan notas ni etiquetas. El entrenamiento supervisado usa solo 425 inscripciones con calificación real registrada. Los nulos restantes del dataset final corresponden a ausencia real de calificación/asistencia parcial y se declaran como nulos permitidos en `parameters.yml`; la validación reporta 0 nulos críticos.
