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

## Resultados por Pregunta de Negocio

### Pregunta 1 — ¿Esta inscripción terminará aprobada o en riesgo?

**Tipo:** Clasificación binaria · **Target:** `aprobado`  
**Datos de entrenamiento:** 425 inscripciones con calificación real registrada (224 aprobadas / 201 en riesgo).

#### Comparación de modelos (set de test, con balanceo de clases en train)

| Modelo | CV F1 | Test Accuracy | Test Balanced Acc. | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.824** | **0.813** | **0.807** | **0.765** | **0.929** | **0.839** | **0.876** |
| Decision Tree | 0.811 | 0.804 | 0.797 | 0.746 | 0.946 | 0.835 | 0.838 |
| Random Forest | 0.883 | 0.766 | 0.758 | 0.712 | 0.929 | 0.806 | 0.873 |
| KNN | 0.767 | 0.748 | 0.748 | 0.764 | 0.750 | 0.757 | 0.757 |

> **Modelo seleccionado: Logistic Regression con balanceo.**  
> En alerta temprana el error crítico es el **falso negativo**: dejar sin alerta a un estudiante que sí necesita apoyo. Por eso se prioriza recall (0.929) y F1 (0.839) sobre accuracy simple. La Logistic Regression balancea mejor ambas métricas y es más interpretable que un árbol o bosque.

![Clasificacion — metricas, matriz de confusion y distribucion de probabilidades](plots/q1_clasificacion.png)

#### Lectura de la matriz de confusión (panel B)

| | Predicho: Riesgo | Predicho: Aprobado |
|---|---:|---:|
| **Real: Riesgo (n=51)** | 35 VP → detectados | 16 FN → sin alerta |
| **Real: Aprobado (n=56)** | 4 FP → alerta innecesaria | 52 VN → correctos |

El modelo detecta 52 de 56 aprobados y 35 de 51 en riesgo real. Solo 16 estudiantes en riesgo no reciben alerta (FN), frente a 4 falsas alarmas (FP). En gestión académica esto es preferible al escenario inverso.

#### Detalle de clases (test)

| Clase | Precision | Recall | F1 | Soporte |
|---|---:|---:|---:|---:|
| 0 — Riesgo | 0.897 | 0.686 | 0.778 | 51 |
| 1 — Aprobado | 0.765 | 0.929 | 0.839 | 56 |
| **Macro avg** | **0.831** | **0.807** | **0.808** | **107** |

Log loss del modelo seleccionado: `0.613`.

---

### Pregunta 2 — ¿Qué nota final aproximada obtendrá esta inscripción?

**Tipo:** Regresión · **Target:** `nota_final_ponderada`

#### Comparación de modelos (set de test)

| Modelo | CV R² | CV MAE | CV RMSE | Test R² | Test MAE | Test RMSE |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest Regressor** | **0.467** | **0.814** | **1.185** | **0.378** | **0.819** | **1.215** |
| Decision Tree Regressor | 0.217 | 0.971 | 1.427 | 0.284 | 0.932 | 1.303 |
| Linear Regression | 0.354 | 0.939 | 1.309 | 0.157 | 1.062 | 1.415 |

> **Modelo seleccionado: Random Forest Regressor.**  
> Mejor R² (0.378), menor RMSE (1.215) y menor MAE (0.819) en test. Explica el 37.8 % de la varianza de la nota final usando solo datos parciales disponibles antes del cierre del curso. El error medio es de ±0.82 puntos en escala de 1 a 7.

![Regresion — comparacion de modelos, real vs predicho y distribucion de errores](plots/q2_regresion.png)

> **Interpretación operativa:** la regresión no reemplaza la nota real; complementa la alerta binaria con una estimación de magnitud. Una inscripción predicha con nota < 4.0 y clasificada como "riesgo" recibe prioridad máxima de seguimiento.

---

### Pregunta 3 — ¿Qué grupos de inscripciones se parecen entre sí?

**Tipo:** Clustering no supervisado · sin usar `aprobado` ni `nota_final_ponderada`.

Las variables con mayor peso explicativo en PCA son:

| Feature | Importancia 2D | Componente dominante |
|---|---:|---|
| `evaluaciones_tempranas` | 0.579 | PC2 — cobertura evaluativa |
| `proporcion_evaluaciones_tempranas` | 0.577 | PC2 — cobertura evaluativa |
| `ponderacion_temprana` | 0.564 | PC2 — cobertura evaluativa |
| `tasa_inasistencia_no_justificada` | 0.466 | PC1 — comportamiento asistencia |
| `tasa_asistencia` | 0.466 | PC1 — comportamiento asistencia |
| `asistencia_no_justificada` | 0.457 | PC1 — comportamiento asistencia |
| `tasa_presencia_estricta` | 0.407 | PC1 — comportamiento asistencia |
| `tasa_tardanza` | 0.372 | PC1 — comportamiento asistencia |

El espacio PCA muestra dos ejes principales: **PC1 = comportamiento de asistencia** y **PC2 = cobertura evaluativa temprana**.

#### Comparación de métodos de clustering

| Método | Clusters | Ruido | Silhouette | Calinski-Harabasz | Davies-Bouldin |
|---|---:|---:|---:|---:|---:|
| DBSCAN | 6 | 12 | 0.801 | 2973.9 | 1.024 |
| Agglomerative | 3 | 0 | 0.772 | 2365.7 | 0.391 |
| **KMeans** | **3** | **0** | **0.772** | **2399.8** | **0.388** |

> KMeans seleccionado: 3 perfiles operativos claros, sin puntos ruido y menor Davies-Bouldin (0.388 < 0.391). DBSCAN detecta 6 micro-grupos con 12 outliers, útil para auditoría de casos atípicos pero no como segmentación principal. Agglomerative valida la partición de 3 clusters sin depender de centroides.

![Clustering — espacio PCA, perfil de clusters y comparacion de metodos](plots/q3_clustering.png)

#### Perfil de los 3 clusters (KMeans)

| Cluster | n | Nota eval 1 | Nota eval 2 | Prom. eval tempranas | Tasa asistencia | Tasa inasist. no just. | Ponderación temprana | Descripción operativa |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **0** | 466 | — | — | — | 1.000 | 0.000 | 0.0 | Sin evaluaciones registradas, asistencia completa. Inscripciones tempranas o sin notas aún. |
| **1** | 86 | 3.96 | 4.56 | 4.20 | 0.156 | 0.844 | 6.2 | Notas razonables pero asistencia muy baja (84 % ausencias injustificadas). **Perfil de riesgo por inasistencia.** |
| **2** | 243 | 3.93 | 3.98 | 3.96 | 0.997 | 0.003 | 29.7 | Notas estables ~4, asistencia casi perfecta, mayor cobertura evaluativa. **Perfil de seguimiento regular.** |

> **Lectura para coordinación académica:**
> - **Cluster 0** requiere confirmación: son inscripciones sin datos aún o en inicio de semestre.
> - **Cluster 1** es la prioridad de alerta: asistencia críticamente baja con notas que aún no reflejan el riesgo real.
> - **Cluster 2** es el grupo estable: asistencia perfecta y rendimiento consistente alrededor del mínimo de aprobación.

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

Métricas calculadas:

- accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, log loss, matriz de confusión.

Resultado:

- Mejor modelo: `balanced_logistic_regression`
- F1 test: `0.839` · Recall test: `0.929` · ROC-AUC: `0.876`

### Regresión

**Target:** `nota_final_ponderada`

Pregunta:

> ¿Qué nota final aproximada podría obtener la inscripción?

Modelos:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Métricas calculadas: R², MAE, RMSE.

Resultado:

- Mejor modelo: `random_forest_regressor`
- RMSE test: `1.215` · MAE: `0.819` · R²: `0.378`

## Optimización de Hiperparámetros

Se aplican dos estrategias:

- `GridSearchCV` para Random Forest Classifier.
- `RandomizedSearchCV` para Random Forest Regressor.

#### Resultados GridSearch — Random Forest Classifier

| Parámetro | Valor óptimo |
|---|---|
| `n_estimators` | 50 |
| `max_depth` | 4 |
| `min_samples_split` | 2 |
| Mejor F1 CV | **0.797** |
| F1 test baseline | 0.761 |
| F1 test optimizado | **0.817** |
| **Mejora** | **+0.056** |

#### Resultados RandomSearch — Random Forest Regressor

| Parámetro | Valor óptimo |
|---|---|
| `n_estimators` | 50 |
| `max_depth` | 4 |
| `min_samples_split` | 2 |
| `min_samples_leaf` | 1 |
| Mejor RMSE CV | **1.164** |
| RMSE test baseline | 1.215 |
| RMSE test optimizado | **1.162** |
| **Mejora** | **−0.053** |

![Optimizacion de hiperparametros — GridSearch clasificacion y RandomSearch regresion](plots/q4_optimizacion.png)

La optimización se realiza con validación cruzada sobre train. El test queda reservado para medir impacto final y no participa en ningún paso de búsqueda.

## Aprendizaje No Supervisado

Técnicas usadas: PCA, KMeans, DBSCAN, clustering jerárquico aglomerativo, KNN exploratorio.

Pregunta:

> ¿Qué grupos de inscripciones se parecen entre sí por comportamiento académico, asistencia y contexto?

Variables observadas: `nota_eval_1`, `nota_eval_2`, `promedio_evaluaciones_tempranas`, `brecha_eval_1_2`, `tendencia_notas`, `ponderacion_temprana`, `evaluaciones_tempranas`, `proporcion_evaluaciones_tempranas`, `total_clases`, `tasa_asistencia`, `tasa_presencia_estricta`, `tasa_inasistencia_no_justificada`, `tasa_tardanza`, `carga_asignaturas`, `antiguedad_ingreso`, `carrera`, `sede`, `estado_matricula`, `nombre_asignatura`, `seccion`.

Comparación de métodos:

| Método | Clusters | Ruido | Silhouette | Calinski-Harabasz | Davies-Bouldin |
|---|---:|---:|---:|---:|---:|
| DBSCAN | 6 | 12 | 0.801 | 2973.886 | 1.024 |
| Agglomerative | 3 | 0 | 0.772 | 2365.697 | 0.391 |
| KMeans | 3 | 0 | 0.772 | 2399.797 | 0.388 |

KMeans queda como segmentación final: tres perfiles claros, sin puntos ruido y menor Davies-Bouldin.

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
- `results/plots/classification_f1.png` (copia estructural)
- `results/plots/classification_confusion_matrix.png`
- `results/plots/regression_rmse.png`
- `results/plots/pca_kmeans_clusters.png`

Reportes (también en `results/reports/`):

- `results/reports/InformeTecnico_EV2.md`
- `results/reports/RUBRICA_CUMPLIMIENTO_EV2.md`
- `results/reports/Defensa_Rubrica_EV2.md`
- `results/reports/Ficha_Modelo_EV2.md`
- `results/reports/Presentacion_EV2.md`

## Diccionario de Testing

Referencia completa para verificar cada componente del proyecto. Copia cada comando exactamente como aparece.

### 0. Instalación

```powershell
pip install -r requirements.txt
pip install -e .
```

Verificación:

```powershell
kedro --version
python -c "import evparcial; print('OK')"
```

---

### 1. Pipelines Kedro

#### 1.1 Pipeline completo

```powershell
kedro run
```

Salida esperada: `Pipeline execution completed successfully` con 11 tareas completadas.

Outputs generados:

| Archivo | Ruta |
|---|---|
| Diagnóstico inicial | `data/08_reporting/diagnostico_inicial.csv` |
| Datasets limpios | `data/02_intermediate/*_clean.csv` |
| Dataset integrado | `data/03_primary/dataset_universitario.csv` |
| Dataset de modelamiento | `data/04_feature/dataset_universitario_modelo.csv` |
| Comparación limpieza | `data/08_reporting/comparacion_limpieza.csv` |
| Reporte validación | `data/08_reporting/reporte_validacion.json` |
| Auditoría datasets | `data/08_reporting/auditoria_datasets.csv` |
| Resumen asignaturas | `data/08_reporting/resumen_asignaturas.csv` |

#### 1.2 Pipelines individuales

```powershell
kedro run --pipeline data_ingestion
kedro run --pipeline data_cleaning
kedro run --pipeline data_transform
kedro run --pipeline data_validation
```

Salida esperada en cada caso: `Pipeline execution completed successfully`.

#### 1.3 Listar pipelines registrados

```powershell
kedro registry list
```

Resultado esperado:

```
__default__
data_cleaning
data_ingestion
data_transform
data_validation
```

---

### 2. Nodos individuales

Cada nodo se ejecuta con `--nodes`. Kedro 1.3 usa `--nodes`, no `--node`.

| Nodo | Comando | Output |
|---|---|---|
| `build_initial_diagnostic_node` | `kedro run --nodes build_initial_diagnostic_node` | `data/08_reporting/diagnostico_inicial.csv` |
| `clean_estudiantes_node` | `kedro run --nodes clean_estudiantes_node` | `data/02_intermediate/estudiantes_clean.csv` |
| `clean_inscripciones_node` | `kedro run --nodes clean_inscripciones_node` | `data/02_intermediate/inscripciones_clean.csv` |
| `clean_calificaciones_node` | `kedro run --nodes clean_calificaciones_node` | `data/02_intermediate/calificaciones_clean.csv` |
| `clean_asistencia_node` | `kedro run --nodes clean_asistencia_node` | `data/02_intermediate/asistencia_clean.csv` |
| `compare_before_after_cleaning_node` | `kedro run --nodes compare_before_after_cleaning_node` | `data/08_reporting/comparacion_limpieza.csv` |
| `build_dataset_universitario_node` | `kedro run --nodes build_dataset_universitario_node` | `data/03_primary/dataset_universitario.csv` |
| `build_dataset_modelo_node` | `kedro run --nodes build_dataset_modelo_node` | `data/04_feature/dataset_universitario_modelo.csv` |
| `generate_visual_reports_node` | `kedro run --nodes generate_visual_reports_node` | PNGs en `data/08_reporting/` |
| `validate_final_outputs_node` | `kedro run --nodes validate_final_outputs_node` | `data/08_reporting/reporte_validacion.json` |
| `build_audit_report_node` | `kedro run --nodes build_audit_report_node` | `data/08_reporting/auditoria_datasets.csv` |

Verificación manual de un nodo (ejemplo: diagnóstico):

```powershell
kedro run --nodes build_initial_diagnostic_node
python -c "import pandas as pd; df=pd.read_csv('data/08_reporting/diagnostico_inicial.csv'); print(df)"
```

---

### 3. Modelado supervisado y no supervisado

```powershell
PYTHONPATH=src python -m evparcial.ml.run_full_modeling
```

Salida esperada (última línea):

```
Modelado completado. Resumen: {'best_classification_model': 'balanced_logistic_regression', ...}
```

Outputs generados:

| Tipo | Archivo |
|---|---|
| Métricas clasificación | `results/metrics/classification_metrics.csv` |
| Métricas clasificación balanceada | `results/metrics/classification_metrics_balanced.csv` |
| Métricas extra clasificación | `results/metrics/classification_extra_metrics.json` |
| Métricas regresión | `results/metrics/regression_metrics.csv` |
| GridSearch clasificador | `results/metrics/gridsearch_classifier.json` |
| RandomSearch regresor | `results/metrics/randomsearch_regressor.json` |
| Comparación no supervisada | `results/metrics/unsupervised_model_comparison.csv` |
| Perfil de clusters | `results/metrics/cluster_profile.csv` |
| Asignaciones de clusters | `results/metrics/cluster_assignments.csv` |
| Cargas PCA | `results/metrics/pca_feature_loadings.csv` |
| Modelo clasificación | `models/trained_models/best_classification_model.joblib` |
| Modelo regresión | `models/trained_models/best_regression_model.joblib` |
| Modelo clasificación optimizado | `models/trained_models/optimized_classification_model.joblib` |
| Modelo regresión optimizado | `models/trained_models/optimized_regression_model.joblib` |
| Plot F1 clasificación | `plots/classification_f1.png` |
| Plot matriz confusión | `plots/classification_confusion_matrix.png` |
| Plot RMSE regresión | `plots/regression_rmse.png` |
| Plot clusters PCA-KMeans | `plots/pca_kmeans_clusters.png` |
| Predicciones test clasificación | `results/test_outputs/classification_test_predictions.csv` |
| Predicciones test regresión | `results/test_outputs/regression_test_predictions.csv` |

Verificar métricas clave:

```powershell
python -c "
import pandas as pd, json
cls = pd.read_csv('results/metrics/classification_metrics_balanced.csv')
reg = pd.read_csv('results/metrics/regression_metrics.csv')
print('=== CLASIFICACION ==='); print(cls[['model','f1','roc_auc']].to_string(index=False))
print('=== REGRESION ===');     print(reg[['model','rmse','r2']].to_string(index=False))
gs  = json.load(open('results/metrics/gridsearch_classifier.json'))
rs  = json.load(open('results/metrics/randomsearch_regressor.json'))
print('GridSearch best params:', gs.get('best_params'))
print('RandomSearch best params:', rs.get('best_params'))
"
```

Verificar modelos serializados:

```powershell
python -c "
import joblib
for name in ['best_classification_model','best_regression_model','optimized_classification_model','optimized_regression_model']:
    m = joblib.load(f'models/trained_models/{name}.joblib')
    print(name, '->', type(m).__name__)
"
```

Verificar no supervisado:

```powershell
python -c "
import pandas as pd
df = pd.read_csv('results/metrics/unsupervised_model_comparison.csv')
print(df[['metodo','clusters','silhouette','davies_bouldin']].to_string(index=False))
"
```

---

### 4. Tests automatizados

```powershell
python -m pytest -q
```

Resultado esperado: `6 passed` sin errores.

Tests incluidos:

| Test | Qué verifica |
|---|---|
| `test_kedro_default_pipeline_is_registered` | El pipeline `__default__` está registrado y tiene nodos. |
| `test_feature_selection_avoids_target_leakage` | Las features no contienen columnas target ni derivadas de ellas. |
| `test_class_balancing_only_changes_training_distribution` | El balanceo solo modifica train; test permanece intacto. |
| `test_streamlit_uses_exported_test_outputs_only` | La app lee solo predicciones exportadas, no reentrena. |
| `test_unsupervised_comparison_has_multiple_methods` | La comparación incluye KMeans, DBSCAN y Agglomerative. |
| `test_delivery_artifacts_support_rubric_defense` | Todos los documentos de entrega existen y no están vacíos. |

Para correr un test específico:

```powershell
python -m pytest tests/test_run.py::test_feature_selection_avoids_target_leakage -v
```

---

### 5. Verificación de estructura de archivos

```powershell
python -c "
from pathlib import Path
required = [
    'notebooks/01_exploratory_analysis.ipynb',
    'notebooks/02_supervised_modeling.ipynb',
    'notebooks/03_model_evaluation.ipynb',
    'notebooks/04_hyperparameter_optimization.ipynb',
    'notebooks/05_final_analysis.ipynb',
    'notebooks/06_unsupervised_modeling.ipynb',
    'src/data_preprocessing.py',
    'src/model_training.py',
    'src/model_evaluation.py',
    'src/hyperparameter_tuning.py',
    'models/trained_models/best_classification_model.joblib',
    'models/trained_models/best_regression_model.joblib',
    'models/trained_models/optimized_classification_model.joblib',
    'models/trained_models/optimized_regression_model.joblib',
    'results/metrics/classification_metrics.csv',
    'results/metrics/regression_metrics.csv',
    'results/metrics/unsupervised_model_comparison.csv',
    'results/plots/classification_f1.png',
    'results/plots/regression_rmse.png',
    'results/reports/InformeTecnico_EV2.md',
    'results/reports/RUBRICA_CUMPLIMIENTO_EV2.md',
    'README.md',
    'conf/base/catalog.yml',
    'conf/base/parameters.yml',
    'requirements.txt',
]
ok, missing = [], []
for p in required:
    (ok if Path(p).exists() else missing).append(p)
print(f'OK: {len(ok)}/{len(required)}')
[print(' FALTA:', m) for m in missing]
"
```

Resultado esperado: `OK: 25/25` sin archivos faltantes.

---

### 6. App Streamlit

```powershell
streamlit run streamlit_app.py --server.port 8502
```

App disponible en `http://127.0.0.1:8502`.

Verificar que no tiene errores de importación:

```powershell
python -m py_compile streamlit_app.py && echo "OK"
```

---

### 7. Secuencia completa de reproducibilidad

Para reproducir desde cero en un entorno nuevo:

```powershell
pip install -r requirements.txt
pip install -e .
kedro run
PYTHONPATH=src python -m evparcial.ml.run_full_modeling
python -m pytest -q
```

Tiempo estimado: menos de 5 minutos.

---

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

