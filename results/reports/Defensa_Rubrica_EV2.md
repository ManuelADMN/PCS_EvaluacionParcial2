# Defensa por rúbrica EV2

## IEE 2.1.1 - Modelos de clasificación y regresión

Evidencia:

- `src/evparcial/ml/model_training.py`
- `notebooks/02_supervised_modeling.ipynb`
- `results/metrics/classification_metrics.csv`
- `results/metrics/regression_metrics.csv`

Argumento para defensa: se comparan modelos lineales, árboles, Random Forest y KNN usando pipelines de Scikit-learn con imputación, escalamiento y One-Hot Encoding. La selección no es arbitraria: combina baseline interpretable, modelos no lineales y un método basado en vecinos.

## IEE 2.1.2 / IEE 2.2.1 - Evaluación, métricas y validación cruzada

Evidencia:

- `src/evparcial/ml/model_evaluation.py`
- `notebooks/03_model_evaluation.ipynb`
- `results/metrics/classification_extra_metrics.json`
- `plots/classification_confusion_matrix.png`

Argumento para defensa: se usan métricas complementarias porque el problema tiene costo asimétrico. En alerta temprana, recall y F1 importan más que accuracy aislada. ROC-AUC y log loss revisan calidad probabilística; MAE/RMSE/R2 evalúan regresión.

## IEE 2.3.1 - Optimización de hiperparámetros

Evidencia:

- `src/evparcial/ml/hyperparameter_tuning.py`
- `notebooks/04_hyperparameter_optimization.ipynb`
- `results/metrics/gridsearch_classifier.json`
- `results/metrics/randomsearch_regressor.json`

Argumento para defensa: `GridSearchCV` se usa cuando el espacio es acotado y se quiere revisar combinaciones definidas. `RandomizedSearchCV` se usa para regresión porque permite explorar más combinaciones con menor costo computacional.

## Aprendizaje no supervisado

Evidencia:

- `src/evparcial/ml/unsupervised_analysis.py`
- `notebooks/06_unsupervised_modeling.ipynb`
- `results/metrics/unsupervised_model_comparison.csv`
- `results/metrics/cluster_profile.csv`
- `plots/pca_kmeans_clusters.png`

Argumento para defensa: se comparan KMeans, DBSCAN y clustering jerárquico en el mismo espacio PCA. DBSCAN mejora silhouette, pero KMeans se selecciona por accionabilidad: 3 grupos, sin ruido y con mejor Davies-Bouldin. Esto demuestra criterio técnico, no solo ejecutar algoritmos.

## Organización y reproducibilidad

Evidencia:

- `kedro run`
- `python -m evparcial.ml.run_full_modeling`
- `README.md`
- `conf/base/catalog.yml`
- `conf/base/parameters.yml`
- `data/08_reporting/kedro_callbacks_log.jsonl`

Argumento para defensa: Kedro deja el flujo modular, reproducible y auditable. Los callbacks registran ejecución de nodos, cierre de pipeline y errores.

## Preguntas probables y respuestas breves

**¿Por qué no usar solo accuracy?**  
Porque puede ocultar errores importantes si las clases están desbalanceadas. En este problema es más grave no detectar a un estudiante en riesgo.

**¿Por qué balancear solo train?**  
Porque balancear test alteraría la realidad de evaluación y produciría métricas artificiales.

**¿Por qué KMeans si DBSCAN tuvo más silhouette?**  
Porque la selección final considera más de una métrica y el uso real. KMeans entrega tres perfiles claros sin puntos ruido y con menor Davies-Bouldin.

**¿Qué decisión real habilita el modelo?**  
Priorizar seguimiento académico, tutorías y alertas docentes antes del cierre del curso.

**¿Qué limitación reconocerías?**  
El dataset no reemplaza criterio académico ni entrevistas. Además, conviene validar por nuevos semestres y monitorear sesgos por carrera o sede.

