# EV Parcial 2 - SCY1101
### Hecho por: Manuel Diaz Mancilla


## Guia de presentacion y defensa

Proyecto de ciencia de datos desarrollado con Kedro, Scikit-learn y Streamlit para una solucion de **alerta temprana de riesgo academico universitario**.


La pregunta central es:

> Con datos parciales de asistencia, evaluaciones tempranas y contexto academico, podemos identificar inscripciones con riesgo para priorizar apoyo antes del cierre del semestre?

El proyecto cumple los focos de la Evaluacion Parcial 2:

- modelos supervisados de clasificacion y regresion con Scikit-learn;
- aprendizaje no supervisado con clustering y reduccion dimensional;
- evaluacion con validacion cruzada y metricas comparativas;
- optimizacion con `GridSearchCV` y `RandomizedSearchCV`;
- proyecto reproducible, modular y documentado;
- resultados comunicables mediante notebooks, reportes, graficos y dashboard.

## Como defender el proyecto en 30 segundos

Este trabajo no busca reemplazar la decision docente. Construye un sistema reproducible para priorizar apoyo academico. Primero se limpian e integran datos de estudiantes, inscripciones, calificaciones y asistencia con Kedro. Luego se crean variables tempranas sin usar informacion futura indebida. Se comparan modelos de clasificacion para predecir aprobacion/riesgo, modelos de regresion para estimar nota final y tecnicas no supervisadas para segmentar perfiles. La seleccion final prioriza interpretabilidad, recall y accionabilidad, porque en una alerta temprana el error mas grave es no detectar a un estudiante que necesita apoyo.

## Reproduccion completa

Desde la raiz del proyecto:

```powershell
pip install -r requirements.txt
pip install -e .
kedro run
python -m evparcial.ml.run_full_modeling
python -m pytest -q
streamlit run streamlit_app.py --server.port 8502
```

Dashboard:

```text
http://127.0.0.1:8502
```

Si no se instala el paquete en modo editable:

```powershell
$env:PYTHONPATH='src'
```

## Estructura exigida por la pauta

| Elemento solicitado | Evidencia en el proyecto |
|---|---|
| `notebooks/01_exploratory_analysis.ipynb` | EDA, visualizaciones, patrones y diagnostico inicial |
| `notebooks/02_supervised_modeling.ipynb` | Modelos supervisados de clasificacion y regresion |
| `notebooks/03_model_evaluation.ipynb` | Validacion cruzada, metricas y comparacion |
| `notebooks/04_hyperparameter_optimization.ipynb` | Optimizacion con GridSearchCV y RandomizedSearchCV |
| `notebooks/05_final_analysis.ipynb` | Integracion, conclusiones y recomendaciones |
| `notebooks/06_unsupervised_modeling.ipynb` | Extra: PCA, KMeans, DBSCAN y clustering jerarquico |
| `src/evparcial/ml/data_preprocessing.py` | Preparacion, split train/test y variables de modelado |
| `src/evparcial/ml/model_training.py` | Definicion y entrenamiento de modelos |
| `src/evparcial/ml/model_evaluation.py` | Evaluacion y comparacion de modelos |
| `src/evparcial/ml/hyperparameter_tuning.py` | Optimizacion de hiperparametros |
| `src/evparcial/ml/unsupervised_analysis.py` | Analisis no supervisado |
| `models/trained_models/` | Modelos serializados |
| `results/metrics/` | Metricas exportadas |
| `plots/` | Visualizaciones finales |
| `docs/InformeTecnico_EV2.md` | Informe tecnico |
| `docs/Presentacion_EV2.md` | Guion de presentacion |
| `docs/Defensa_Rubrica_EV2.md` | Defensa por indicador |
| `streamlit_app.py` | Dashboard de apoyo visual |

## Datos usados

Fuente de referencia: Kaggle `students-grading-dataset`.

Tablas crudas:

- `data/01_raw/estudiantes.csv`
- `data/01_raw/inscripciones.csv`
- `data/01_raw/calificaciones.csv`
- `data/01_raw/asistencia.csv`

Regla metodologica clave: **no se inventan notas ni etiquetas**. Las variables nuevas se derivan desde registros disponibles. El entrenamiento supervisado usa solamente inscripciones con calificacion real disponible.

Variables relevantes creadas:

- `nota_eval_1`, `nota_eval_2`
- `promedio_evaluaciones_tempranas`
- `brecha_eval_1_2`
- `tendencia_notas`
- `tasa_asistencia`
- `tasa_inasistencia_no_justificada`
- `carga_asignaturas`
- `antiguedad_ingreso`
- `aprobado`

## Pipeline Kedro

Comando principal:

```powershell
kedro run
```

Pipelines registrados:

- `data_ingestion`: diagnostico inicial de tablas crudas.
- `data_cleaning`: limpieza y normalizacion de datos.
- `data_transform`: integracion, variables derivadas, dataset final y graficos.
- `data_validation`: validacion de esquema, nulos permitidos y auditoria.

Salidas principales:

- `data/03_primary/dataset_universitario.csv`
- `data/04_feature/dataset_universitario_modelo.csv`
- `data/08_reporting/diagnostico_inicial.csv`
- `data/08_reporting/comparacion_limpieza.csv`
- `data/08_reporting/reporte_validacion.json`
- `data/08_reporting/auditoria_datasets.csv`
- `data/08_reporting/kedro_callbacks_log.jsonl`

## Resultados supervisados

### Clasificacion: predecir `aprobado`

Objetivo de negocio: detectar inscripciones con riesgo academico para activar apoyo.

Modelos comparados:

- Logistic Regression
- Decision Tree
- Random Forest
- KNN

Mejor modelo para alerta temprana: **Logistic Regression balanceada**.

| Metrica de test | Resultado |
|---|---:|
| Accuracy | 0.813 |
| Balanced accuracy | 0.807 |
| Precision | 0.765 |
| Recall | 0.929 |
| F1 | 0.839 |
| ROC-AUC | 0.873 |

Justificacion para la defensa: se prioriza `recall` porque el falso negativo es el error mas costoso. En este contexto, un falso negativo significa no alertar a una inscripcion que podria requerir apoyo.

Visualizaciones:

- `plots/q1_clasificacion.png`
- `plots/classification_confusion_matrix.png`
- `plots/classification_f1.png`

### Regresion: predecir `nota_final_ponderada`

Objetivo de negocio: estimar rendimiento final esperado para complementar la alerta.

Modelos comparados:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Mejor modelo: **Random Forest Regressor**.

| Metrica de test | Resultado |
|---|---:|
| RMSE | 1.219 |
| MAE | 0.820 |
| R2 | 0.374 |

Justificacion para la defensa: Random Forest captura relaciones no lineales entre asistencia, evaluaciones tempranas y contexto academico. RMSE se interpreta en escala de nota y penaliza errores grandes.

Visualizacion:

- `plots/q2_regresion.png`
- `plots/regression_rmse.png`

## Optimizacion de hiperparametros

Clasificacion:

- Metodo: `GridSearchCV`
- Modelo optimizado: Random Forest Classifier
- F1 test baseline: 0.783
- F1 test optimizado: 0.790
- Mejora: +0.008
- Mejores parametros: `max_depth=4`, `min_samples_split=2`, `n_estimators=100`

Regresion:

- Metodo: `RandomizedSearchCV`
- Modelo optimizado: Random Forest Regressor
- RMSE test baseline: 1.219
- RMSE test optimizado: 1.170
- Mejora: -0.049
- Mejores parametros: `max_depth=4`, `min_samples_leaf=1`, `min_samples_split=2`, `n_estimators=50`

Justificacion para la defensa: `GridSearchCV` se usa cuando el espacio de busqueda es acotado y se quiere revisar combinaciones especificas. `RandomizedSearchCV` se usa en regresion para explorar combinaciones con menor costo computacional.

Evidencia:

- `results/metrics/gridsearch_classifier.json`
- `results/metrics/randomsearch_regressor.json`
- `plots/q4_optimizacion.png`

## Aprendizaje no supervisado

Objetivo: descubrir perfiles academicos sin usar el target `aprobado`.

Tecnicas aplicadas:

- PCA para reduccion dimensional.
- KMeans.
- DBSCAN.
- Clustering jerarquico aglomerativo.

Comparacion:

| Metodo | Clusters | Ruido | Silhouette | Calinski-Harabasz | Davies-Bouldin |
|---|---:|---:|---:|---:|---:|
| DBSCAN | 6 | 12 | 0.801 | 2973.886 | 1.024 |
| Agglomerative | 3 | 0 | 0.772 | 2365.697 | 0.391 |
| KMeans | 3 | 0 | 0.772 | 2399.797 | 0.388 |

Modelo seleccionado para segmentacion: **KMeans con 3 clusters**.

Justificacion para la defensa: DBSCAN obtiene mayor silhouette, pero genera ruido y mas grupos. KMeans se selecciona por accionabilidad: tres perfiles claros, sin puntos ruido y con mejor Davies-Bouldin.

Evidencia:

- `notebooks/06_unsupervised_modeling.ipynb`
- `results/metrics/unsupervised_model_comparison.csv`
- `results/metrics/cluster_profile.csv`
- `plots/q3_clustering.png`
- `plots/pca_kmeans_clusters.png`

## Cumplimiento 100% por indicador

| Indicador de la pauta | Como se cumple al 100% |
|---|---|
| IEE 2.1.1: multiples modelos de clasificacion y regresion con Scikit-learn | Se implementan Logistic Regression, Decision Tree, Random Forest, KNN, Linear Regression y regresores de arbol/bosque con pipelines, preprocesamiento y justificacion tecnica. |
| IEE 2.1.2: aprendizaje no supervisado | Se aplican PCA, KMeans, DBSCAN y Agglomerative Clustering; se comparan con silhouette, Calinski-Harabasz, Davies-Bouldin y visualizaciones. |
| IEE 2.2.1: validacion cruzada y multiples metricas | Se reportan metricas de CV y test: accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, log loss, MAE, RMSE y R2. |
| IEE 2.3.1: optimizacion con GridSearchCV y RandomizedSearchCV | Se documenta el proceso, parametros ganadores e impacto en F1/RMSE. |
| IEP 2.1.3: explicar modelos supervisados | El README, notebooks y presentacion justifican cada familia de modelos segun interpretabilidad, no linealidad y costo de error. |
| IEP 2.2.2: interpretar metricas | Se explica por que recall/F1 son criticos en alerta temprana y como RMSE/MAE/R2 se leen para notas. |
| IEP 2.3.2: explicar optimizacion e impacto | Se muestran mejoras cuantitativas y se proponen mejoras futuras. |

## Guion sugerido para 15 minutos

1. Problema y objetivo: alerta temprana para priorizar apoyo academico.
2. Datos: estudiantes, inscripciones, calificaciones y asistencia; variables derivadas sin inventar etiquetas.
3. Kedro: pipeline reproducible desde datos crudos hasta reportes, modelos y dashboard.
4. Clasificacion: comparar modelos, explicar seleccion de Logistic Regression balanceada y prioridad del recall.
5. Regresion: explicar Random Forest Regressor y lectura de RMSE/MAE/R2.
6. Optimizacion: explicar GridSearchCV, RandomizedSearchCV y mejoras obtenidas.
7. No supervisado: explicar PCA, KMeans, DBSCAN, clustering jerarquico y seleccion final.
8. Recomendaciones: usar como semaforo de priorizacion, no como decision automatica.

## Respuestas listas para defensa

**Por que no usar solo accuracy?**  
Porque puede ocultar errores importantes. En alerta temprana importa detectar la mayor cantidad posible de casos que necesitan apoyo; por eso recall y F1 son mas informativos.

**Por que balancear solo train?**  
Porque el test debe representar la realidad. Balancear test alteraria la evaluacion y produciria metricas artificiales.

**Por que seleccionar Logistic Regression balanceada si Random Forest tiene buen ROC-AUC?**  
Porque Logistic Regression balanceada logra mejor equilibrio operativo: F1 0.839, recall 0.929 e interpretabilidad para explicar alertas.

**Por que KMeans si DBSCAN tiene mayor silhouette?**  
Porque la decision final no depende de una sola metrica. KMeans entrega tres grupos accionables, sin ruido y con mejor Davies-Bouldin.

**Que limitaciones tiene el proyecto?**  
Debe validarse con nuevos semestres, monitorear sesgos por carrera/sede y usarse con revision humana. El modelo prioriza apoyo, no sanciona ni reemplaza criterio docente.

## Artefactos finales para revisar

- Informe tecnico: `docs/InformeTecnico_EV2.md`
- Guion de presentacion: `docs/Presentacion_EV2.md`
- Defensa por rubrica: `docs/Defensa_Rubrica_EV2.md`
- Ficha tecnica y etica: `docs/Ficha_Modelo_EV2.md`
- Metricas: `results/metrics/`
- Predicciones de test: `results/test_outputs/`
- Modelos serializados: `models/trained_models/`
- Graficos: `plots/`
- Dashboard: `streamlit_app.py`

## Recomendaciones finales

- Presentar el proyecto como una herramienta de apoyo a la decision academica.
- Mostrar primero el pipeline Kedro y luego las metricas.
- Defender la clasificacion desde el costo del falso negativo.
- Defender la regresion desde el error en escala de nota.
- Defender clustering desde accionabilidad, no solo desde silhouette.
- Cerrar con etica: supervision humana, transparencia y monitoreo de sesgos.
