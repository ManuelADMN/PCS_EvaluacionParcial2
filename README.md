# EV Parcial 2 - SCY1101

## Proyecto

**Caso:** Educación universitaria  
**Framework:** Kedro + Scikit-learn + Streamlit  
**Dataset de referencia:** Kaggle, `students-grading-dataset`  
**Fuente:** <https://www.kaggle.com/datasets/mahmoudelhemaly/students-grading-dataset>

Este proyecto construye una solución de ciencia de datos para una **alerta temprana de riesgo académico**. La meta no es predecir por curiosidad, sino apoyar una decisión real: priorizar acompañamiento estudiantil durante el semestre usando asistencia, evaluaciones tempranas y contexto académico.

Después del EDA se define el problema así:

> Con datos parciales disponibles antes del cierre del curso, ¿podemos identificar inscripciones con mayor riesgo académico para activar tutorías, seguimiento docente o apoyo institucional?

La solución integra:

- pipelines reproducibles con Kedro;
- limpieza, validación y auditoría de datos;
- modelos supervisados de clasificación y regresión;
- balanceo de clases aplicado solo sobre entrenamiento;
- evaluación con validación cruzada y métricas múltiples;
- optimización con `GridSearchCV` y `RandomizedSearchCV`;
- aprendizaje no supervisado con PCA, KMeans, DBSCAN y clustering jerárquico;
- notebooks ejecutables, reportes, visualizaciones, modelos serializados y app Streamlit.

## Datos de Entrada

Los datos crudos están en `data/01_raw/`:

- `estudiantes.csv`: información del estudiante.
- `inscripciones.csv`: asignaturas inscritas.
- `calificaciones.csv`: notas, ponderaciones y número de evaluación.
- `asistencia.csv`: registros de asistencia por clase.

No se crean estudiantes, notas ni asistencias falsas. Las variables nuevas se derivan desde datos reales. Para modelado supervisado solo se entrenan registros con calificación real disponible, evitando transformar datos faltantes en etiquetas inventadas.

## Contexto Resuelto Tras el EDA

El EDA muestra que la información temprana tiene valor operativo: asistencia, primeras evaluaciones, carga académica y contexto de inscripción permiten observar señales de riesgo antes de que el resultado final sea irreversible.

El problema tratado no es solo técnico. Es un problema de gestión académica:

- detectar estudiantes que podrían requerir apoyo;
- priorizar recursos de tutoría;
- orientar conversaciones docentes;
- diferenciar tipos de riesgo;
- evitar decisiones automáticas sin revisión humana.

Por eso el sistema se interpreta como **semáforo de priorización**, no como mecanismo sancionatorio ni como decisión automática.

## Instalación

Desde la raíz del proyecto:

```powershell
pip install -r requirements.txt
pip install -e .
```

Si no se instala el paquete en modo editable, usar `PYTHONPATH`:

```powershell
$env:PYTHONPATH='src'
```

## Ejecución Completa Recomendada

Orden sugerido para reproducir toda la entrega:

```powershell
$env:PYTHONPATH='src'
kedro run
python -m evparcial.ml.run_full_modeling
python -m pytest -q
streamlit run streamlit_app.py --server.port 8502
```

La app queda disponible en:

```text
http://127.0.0.1:8502
```

## Comandos Kedro

### Listar pipelines registrados

```powershell
kedro registry list
```

Pipelines esperados:

- `__default__`
- `data_ingestion`
- `data_cleaning`
- `data_transform`
- `data_validation`

### Ejecutar todo el pipeline Kedro

```powershell
kedro run
```

Este comando ejecuta el flujo completo desde datos crudos hasta datos limpios, dataset integrado, dataset de modelamiento, reportes, validación y auditoría.

### Ejecutar pipelines específicos

```powershell
kedro run --pipeline data_ingestion
kedro run --pipeline data_cleaning
kedro run --pipeline data_transform
kedro run --pipeline data_validation
```

Qué hace cada pipeline:

- `data_ingestion`: genera diagnóstico inicial de las tablas crudas.
- `data_cleaning`: limpia estudiantes, inscripciones, calificaciones y asistencia.
- `data_transform`: integra tablas, crea variables derivadas, genera dataset final y visualizaciones.
- `data_validation`: valida esquema, nulos permitidos y consistencia de outputs.

### Ejecutar nodos individuales

Kedro 1.3 usa `--nodes`, no `--node`.

```powershell
kedro run --nodes build_initial_diagnostic_node
kedro run --nodes clean_estudiantes_node
kedro run --nodes clean_inscripciones_node
kedro run --nodes clean_calificaciones_node
kedro run --nodes clean_asistencia_node
kedro run --nodes build_dataset_universitario_node
kedro run --nodes compare_before_after_cleaning_node
kedro run --nodes build_dataset_modelo_node
kedro run --nodes generate_visual_reports_node
kedro run --nodes validate_final_outputs_node
kedro run --nodes build_audit_report_node
```

### Qué hace cada nodo

| Nodo | Función |
|---|---|
| `build_initial_diagnostic_node` | Resume filas, columnas, nulos y duplicados de los datos crudos. |
| `clean_estudiantes_node` | Limpia datos de estudiantes y normaliza campos categóricos. |
| `clean_inscripciones_node` | Limpia inscripciones, semestre, año, carrera, sede y asignatura. |
| `clean_calificaciones_node` | Valida notas y ponderaciones dentro de rangos esperados. |
| `clean_asistencia_node` | Normaliza registros de asistencia y estados de clase. |
| `build_dataset_universitario_node` | Integra estudiantes, inscripciones, calificaciones y asistencia. |
| `compare_before_after_cleaning_node` | Compara calidad antes y después de limpieza. |
| `build_dataset_modelo_node` | Construye variables de modelamiento y codificaciones necesarias. |
| `generate_visual_reports_node` | Genera gráficos y reportes EDA en `data/08_reporting/`. |
| `validate_final_outputs_node` | Valida esquema final y nulos permitidos. |
| `build_audit_report_node` | Genera auditoría de datasets y trazabilidad de salidas. |

## Jupyter y Notebooks

Abrir Jupyter con contexto Kedro:

```powershell
kedro jupyter setup
kedro jupyter notebook
```

Si se prefiere JupyterLab:

```powershell
kedro jupyter lab
```

Orden sugerido de lectura y ejecución:

1. `notebooks/01_exploratory_analysis.ipynb`
2. `notebooks/02_supervised_modeling.ipynb`
3. `notebooks/03_model_evaluation.ipynb`
4. `notebooks/04_hyperparameter_optimization.ipynb`
5. `notebooks/06_unsupervised_modeling.ipynb`
6. `notebooks/05_final_analysis.ipynb`

`05_final_analysis.ipynb` se recomienda al final porque consolida resultados y traduce los hallazgos a decisiones.

Para reconstruir notebooks desde el script fuente:

```powershell
python scripts/rebuild_notebooks.py
```

Para ejecutar todos los notebooks desde consola:

```powershell
$env:PYTHONPATH='src'
python -c "from pathlib import Path; import nbformat; from nbclient import NotebookClient; root=Path.cwd(); names=['01_exploratory_analysis.ipynb','02_supervised_modeling.ipynb','03_model_evaluation.ipynb','04_hyperparameter_optimization.ipynb','05_final_analysis.ipynb','06_unsupervised_modeling.ipynb']; [nbformat.write((lambda nb: (NotebookClient(nb, timeout=900, kernel_name='python3').execute(cwd=str(root)), nb)[1])(nbformat.read(root/'notebooks'/name, as_version=4)), root/'notebooks'/name) for name in names]"
```

## Modelado Supervisado

### Clasificación

**Target:** `aprobado`

Pregunta:

> Con información parcial disponible, ¿esta inscripción probablemente terminará aprobada o en riesgo?

Modelos:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- KNN Classifier

Métricas:

- accuracy;
- balanced accuracy;
- precision;
- recall;
- F1;
- ROC-AUC;
- log loss;
- matriz de confusión.

Resultado actual:

- Mejor modelo: `balanced_logistic_regression`
- F1 test: `0.839`
- Recall test: `0.929`
- ROC-AUC: `0.876`

Interpretación: en alerta temprana, recall y F1 son claves porque un falso negativo deja sin alerta a un estudiante que podría necesitar apoyo. El balanceo se aplica únicamente sobre train para no contaminar la evaluación.

### Regresión

**Target:** `nota_final_ponderada`

Pregunta:

> ¿Qué nota final aproximada podría obtener la inscripción?

Modelos:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Métricas:

- R2;
- MAE;
- RMSE.

Resultado actual:

- Mejor modelo: `random_forest_regressor`
- RMSE test: `1.215`
- MAE test: `0.819`
- R2 test: `0.378`

Interpretación: la regresión dimensiona riesgo en escala de nota, pero no debe usarse como decisión automática.

## Optimización de Hiperparámetros

Se aplican dos estrategias:

- `GridSearchCV` para Random Forest Classifier.
- `RandomizedSearchCV` para Random Forest Regressor.

Impacto observado:

- clasificación: Random Forest mejora F1 test de aproximadamente `0.761` a `0.817`;
- regresión: Random Forest Regressor reduce RMSE test de aproximadamente `1.215` a `1.162`.

La optimización se realiza con validación cruzada sobre entrenamiento. El test queda reservado para medir impacto final.

## Aprendizaje No Supervisado

Técnicas usadas:

- PCA;
- KMeans;
- DBSCAN;
- clustering jerárquico aglomerativo;
- KNN exploratorio para casos similares.

Pregunta:

> ¿Qué grupos de inscripciones se parecen entre sí por comportamiento académico, asistencia y contexto?

Variables observadas:

- notas tempranas: `nota_eval_1`, `nota_eval_2`, `promedio_evaluaciones_tempranas`;
- evolución: `brecha_eval_1_2`, `tendencia_notas`;
- cobertura evaluativa: `ponderacion_temprana`, `evaluaciones_tempranas`, `proporcion_evaluaciones_tempranas`;
- asistencia: `total_clases`, `tasa_asistencia`, `tasa_presencia_estricta`, `tasa_inasistencia_no_justificada`, `tasa_tardanza`;
- contexto: `carga_asignaturas`, `antiguedad_ingreso`, `carrera`, `sede`, `estado_matricula`, `nombre_asignatura`, `seccion`.

Comparación actual:

| Método | Clusters | Ruido | Silhouette | Calinski-Harabasz | Davies-Bouldin |
|---|---:|---:|---:|---:|---:|
| DBSCAN | 6 | 12 | 0.801 | 2973.886 | 1.024 |
| Agglomerative | 3 | 0 | 0.772 | 2365.697 | 0.391 |
| KMeans | 3 | 0 | 0.772 | 2399.797 | 0.388 |

KMeans queda como segmentación final porque entrega tres perfiles claros, sin puntos ruido y con el menor Davies-Bouldin. DBSCAN se conserva como contraste para detectar posibles casos atípicos. El clustering jerárquico valida si aparece una partición similar sin depender de centroides.

## Separación Train/Test y Control de Fuga

El split train/test se realiza antes del entrenamiento. El balanceo de clases se aplica solo sobre train. Streamlit no entrena ni recalcula modelos; solo lee outputs generados sobre test:

- `results/test_outputs/classification_test_predictions.csv`
- `results/test_outputs/regression_test_predictions.csv`

Columnas excluidas para evitar fuga de información:

- identificadores personales;
- `aprobado` cuando no corresponde;
- `nota_final_ponderada` cuando no corresponde;
- `nota_promedio`;
- `nota_minima`;
- `nota_maxima`;
- `resultado_academico`;
- `riesgo_academico`.

## Outputs Principales

Datos:

- `data/02_intermediate/*_clean.csv`
- `data/03_primary/dataset_universitario.csv`
- `data/04_feature/dataset_universitario_modelo.csv`
- `data/08_reporting/resumen_asignaturas.csv`
- `data/08_reporting/reporte_validacion.json`
- `data/08_reporting/auditoria_datasets.csv`

Métricas:

- `results/metrics/classification_metrics.csv`
- `results/metrics/classification_metrics_balanced.csv`
- `results/metrics/classification_extra_metrics.json`
- `results/metrics/regression_metrics.csv`
- `results/metrics/gridsearch_classifier.json`
- `results/metrics/randomsearch_regressor.json`
- `results/metrics/unsupervised_model_comparison.csv`
- `results/metrics/unsupervised_model_comparison.json`
- `results/metrics/unsupervised_pca_kmeans.json`
- `results/metrics/cluster_profile.csv`
- `results/metrics/pca_feature_loadings.csv`
- `results/metrics/cluster_assignments.csv`

Modelos:

- `models/trained_models/best_classification_model.joblib`
- `models/trained_models/best_regression_model.joblib`
- `models/trained_models/optimized_classification_model.joblib`
- `models/trained_models/optimized_regression_model.joblib`

Visualizaciones:

- `plots/classification_f1.png`
- `plots/classification_confusion_matrix.png`
- `plots/regression_rmse.png`
- `plots/pca_kmeans_clusters.png`

## Evidencia de Cumplimiento de Rúbrica

| Requisito | Evidencia |
|---|---|
| Múltiples modelos de clasificación y regresión | `src/evparcial/ml/model_training.py`, notebooks 02 y 03 |
| Pipelines reproducibles | `kedro run`, `conf/base/catalog.yml`, `src/evparcial/pipelines/` |
| Validación cruzada y métricas múltiples | `src/evparcial/ml/model_evaluation.py`, `results/metrics/` |
| Optimización de hiperparámetros | `src/evparcial/ml/hyperparameter_tuning.py`, notebook 04 |
| Aprendizaje no supervisado | notebook 06, `unsupervised_model_comparison.csv` |
| Balanceo de clases | `balance_classification_training_data()` |
| Callbacks y trazabilidad | `src/evparcial/hooks.py`, `data/08_reporting/kedro_callbacks_log.jsonl` |
| Informe y defensa | `docs/InformeTecnico_EV2.md`, `docs/Defensa_Rubrica_EV2.md` |
| Presentación | `docs/Presentacion_EV2.md` |
| Uso responsable | `docs/Ficha_Modelo_EV2.md` |

## Documentos de Entrega

- `docs/InformeTecnico_EV2.md`
- `docs/RUBRICA_CUMPLIMIENTO_EV2.md`
- `docs/Presentacion_EV2.md`
- `docs/Defensa_Rubrica_EV2.md`
- `docs/Ficha_Modelo_EV2.md`
- `CHECKLIST_ENTREGA_EV2.md`

## Verificación Rápida

```powershell
$env:PYTHONPATH='src'
kedro run
python -m evparcial.ml.run_full_modeling
python -m pytest -q
python -m py_compile streamlit_app.py
```

Resultado esperado:

- pipeline Kedro completo sin errores;
- métricas y modelos actualizados;
- notebooks ejecutables;
- tests pasando;
- app Streamlit disponible para visualización.

## Glosario

- `aprobado`: target binario de clasificación.
- `nota_final_ponderada`: target de regresión.
- `promedio_evaluaciones_tempranas`: promedio de evaluaciones 1 y 2 disponibles.
- `brecha_eval_1_2`: diferencia entre evaluación 2 y evaluación 1.
- `tendencia_notas`: dirección de cambio entre evaluaciones tempranas.
- `tasa_asistencia`: presentes más justificados dividido por total de clases.
- `tasa_inasistencia_no_justificada`: ausentes más tardanzas dividido por total de clases.
- `carga_asignaturas`: cantidad de asignaturas inscritas por estudiante, año y semestre.
- `log loss`: pérdida probabilística de clasificación; menor es mejor.
- `F1`: balance entre precision y recall.
- `recall`: capacidad de detectar casos positivos.
- `RMSE`: error cuadrático medio en escala de nota.
- `MAE`: error absoluto medio en escala de nota.
- `silhouette`: separación de clusters; más alto suele ser mejor.
- `Davies-Bouldin`: compactación/separación de clusters; más bajo suele ser mejor.
- `Calinski-Harabasz`: separación entre clusters; más alto suele ser mejor.

