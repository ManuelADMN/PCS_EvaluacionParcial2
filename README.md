# EV Parcial 2 - SCY1101

## Proyecto

Caso: Educación Universitaria  
Framework: Kedro + Scikit-learn + Streamlit

El proyecto resuelve un problema de negocio académico: construir una alerta temprana para priorizar apoyo a estudiantes durante el semestre. La idea no es “predecir por predecir”, sino ayudar a coordinación académica, tutores o equipos de retención a identificar inscripciones con señales de riesgo usando datos reales de calificaciones parciales, asistencia y contexto académico.

## Datos de entrada

Los datos crudos están en `data/01_raw/`:

- `estudiantes.csv`: información del estudiante.
- `inscripciones.csv`: asignaturas inscritas.
- `calificaciones.csv`: notas, ponderaciones y número de evaluación.
- `asistencia.csv`: registros de asistencia por clase.

No se crean estudiantes, notas ni asistencias falsas. Las variables nuevas se derivan desde registros reales.

## Cómo ejecutar

```bash
pip install -r requirements.txt
pip install -e .
kedro run
python -m evparcial.ml.run_full_modeling
streamlit run streamlit_app.py --server.port 8502
```

Si no instalas el paquete en editable:

```bash
$env:PYTHONPATH='src'
python -m evparcial.ml.run_full_modeling
```

App Streamlit:

```text
http://127.0.0.1:8502
```

## Qué predice cada modelo

### Clasificación

Target: `aprobado`

Pregunta: “Con la información parcial disponible, esta inscripción/asignatura probablemente terminará aprobada o en riesgo?”

Valor: permite priorizar intervención académica temprana.

Modelos entrenados:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- KNN Classifier

Se evalúan con accuracy, balanced accuracy, precision, recall, F1, ROC-AUC y log loss. También se entrena una versión balanceada por sobremuestreo solo en train.

Resultado actual:

- Mejor modelo: `balanced_logistic_regression`
- F1 test: `0.839`
- Recall test: `0.929`
- ROC-AUC: `0.876`

### Regresión

Target: `nota_final_ponderada`

Pregunta: “Qué nota final aproximada podría obtener la inscripción?”

Valor: apoyo analítico para dimensionar riesgo, no decisión automática.

Modelos entrenados:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Se evalúan con R2, MAE y RMSE.

Resultado actual:

- Mejor modelo: `random_forest_regressor`
- RMSE test: `1.215`
- MAE test: `0.819`
- R2 test: `0.378`

### No supervisado

Técnica: PCA + KMeans

Pregunta: “Qué grupos de inscripciones se parecen entre sí por comportamiento académico y asistencia?”

Valor: descubrir perfiles de estudiantes/inscripciones sin usar etiquetas.

Variables numéricas usadas:

- `nota_eval_1`
- `nota_eval_2`
- `promedio_evaluaciones_tempranas`
- `brecha_eval_1_2`
- `tendencia_notas`
- `ponderacion_temprana`
- `evaluaciones_tempranas`
- `proporcion_evaluaciones_tempranas`
- `total_clases`
- `tasa_asistencia`
- `tasa_presencia_estricta`
- `tasa_inasistencia_no_justificada`
- `tasa_tardanza`
- `asistencia_no_justificada`
- `carga_asignaturas`
- `antiguedad_ingreso`

Variables categóricas usadas:

- `carrera`
- `sede`
- `estado_matricula`
- `nombre_asignatura`
- `seccion`

Resultado actual:

- Clusters: `3`
- Silhouette: `0.772`
- Calinski-Harabasz: `2399.797`
- Davies-Bouldin: `0.388`

### KNN exploratorio en Streamlit

KNN en la app no es el modelo productivo principal. Se usa para encontrar inscripciones similares dentro del conjunto de test.

Ve estas variables:

- `nota_eval_1`
- `nota_eval_2`
- `promedio_evaluaciones_tempranas`
- `tasa_asistencia`
- `tasa_inasistencia_no_justificada`
- `tasa_tardanza`
- `carga_asignaturas`
- `antiguedad_ingreso`

No usa targets ni predicciones como entrada. Sirve para explicar: “este caso se parece a estos otros casos”.

## Separación train/test

El split se realiza en `src/evparcial/ml/data_preprocessing.py`.

Streamlit no entrena ni recalcula predicciones. Solo lee outputs generados desde test:

- `results/test_outputs/classification_test_predictions.csv`
- `results/test_outputs/regression_test_predictions.csv`

Esto evita mezclar train con test en la interfaz.

## Outputs principales

### Datos procesados

- `data/02_intermediate/*_clean.csv`: tablas limpias.
- `data/03_primary/dataset_universitario.csv`: dataset integrado.
- `data/04_feature/dataset_universitario_modelo.csv`: dataset codificado/escalado para modelado.

### Reportes Kedro

- `data/08_reporting/diagnostico_inicial.csv`: diagnóstico de datos crudos.
- `data/08_reporting/comparacion_limpieza.csv`: comparación antes/después.
- `data/08_reporting/auditoria_datasets.csv`: auditoría con checksums.
- `data/08_reporting/reporte_validacion.json`: validación de esquema, integridad y nulos críticos.
- `data/08_reporting/kedro_callbacks_log.jsonl`: bitácora generada por callbacks.

### Métricas

- `results/metrics/classification_metrics.csv`: modelos de clasificación sin balanceo.
- `results/metrics/classification_metrics_balanced.csv`: modelos de clasificación con train balanceado.
- `results/metrics/classification_extra_metrics.json`: log loss, ROC curve, Precision-Recall y classification report.
- `results/metrics/regression_metrics.csv`: métricas de regresión.
- `results/metrics/gridsearch_classifier.json`: impacto de GridSearchCV.
- `results/metrics/randomsearch_regressor.json`: impacto de RandomizedSearchCV.
- `results/metrics/unsupervised_pca_kmeans.json`: métricas de clustering.
- `results/metrics/cluster_profile.csv`: perfil promedio/mediana de cada cluster.
- `results/metrics/pca_feature_loadings.csv`: variables que más influyen en PCA.
- `results/metrics/cluster_assignments.csv`: cluster asignado a cada registro usado en no supervisado.

### Modelos

- `models/trained_models/best_classification_model.joblib`
- `models/trained_models/best_regression_model.joblib`
- `models/trained_models/optimized_classification_model.joblib`
- `models/trained_models/optimized_regression_model.joblib`

### Plots

- `plots/classification_f1.png`
- `plots/classification_confusion_matrix.png`
- `plots/regression_rmse.png`
- `plots/pca_kmeans_clusters.png`

## Glosario

- `aprobado`: target binario de clasificación. Vale 1 si la nota final ponderada real es mayor o igual a 4.0.
- `nota_final_ponderada`: target de regresión. Nota final calculada usando nota y ponderación reales.
- `nota_eval_1`: nota real de la evaluación número 1, si existe.
- `nota_eval_2`: nota real de la evaluación número 2, si existe.
- `promedio_evaluaciones_tempranas`: promedio de evaluaciones 1 y 2 disponibles.
- `brecha_eval_1_2`: diferencia entre evaluación 2 y evaluación 1.
- `tendencia_notas`: 1 si sube, -1 si baja, 0 si no hay cambio relevante o falta información.
- `ponderacion_temprana`: suma de ponderaciones reales de evaluaciones tempranas.
- `proporcion_evaluaciones_tempranas`: cantidad de evaluaciones tempranas disponibles dividida por 2.
- `tasa_asistencia`: presentes más justificados dividido por total de clases.
- `tasa_presencia_estricta`: presentes dividido por total de clases.
- `tasa_inasistencia_no_justificada`: ausentes más tardanzas dividido por total de clases.
- `tasa_tardanza`: tardanzas dividido por total de clases.
- `carga_asignaturas`: cantidad de asignaturas inscritas por estudiante, año y semestre.
- `antiguedad_ingreso`: diferencia entre año del periodo y año de ingreso.
- `tiene_calificacion`: indica si existe al menos una calificación real.
- `tiene_eval_1`: indica si existe evaluación 1 real.
- `tiene_eval_2`: indica si existe evaluación 2 real.
- `tiene_asistencia`: indica si existe asistencia real.
- `resultado_academico`: etiqueta descriptiva construida desde nota final real.
- `riesgo_academico`: etiqueta descriptiva construida desde nota final/asistencia; no se usa como predictor supervisado.
- `log loss`: pérdida probabilística de clasificación. Menor es mejor.
- `F1`: balance entre precision y recall.
- `recall`: capacidad de detectar los casos positivos.
- `RMSE`: error cuadrático medio en escala de nota.
- `MAE`: error absoluto medio en escala de nota.
- `R2`: proporción aproximada de variabilidad explicada por el modelo.
- `silhouette`: separación de clusters. Más alto suele ser mejor.
- `Davies-Bouldin`: compactación/separación de clusters. Más bajo suele ser mejor.
- `Calinski-Harabasz`: separación entre clusters. Más alto suele ser mejor.

## Notebooks

1. `notebooks/01_exploratory_analysis.ipynb`
   - Explora dimensiones, nulos, duplicados, distribución de variables y patrones iniciales.

2. `notebooks/02_supervised_modeling.ipynb`
   - Construye splits, pipelines de Scikit-learn, modelos supervisados y balanceo de clases.

3. `notebooks/03_model_evaluation.ipynb`
   - Compara modelos con validación cruzada y métricas sobre test.

4. `notebooks/04_hyperparameter_optimization.ipynb`
   - Documenta GridSearchCV y RandomizedSearchCV, incluyendo impacto antes/después.

5. `notebooks/05_final_analysis.ipynb`
   - Resume hallazgos, interpretación y conclusiones del ciclo completo.

6. `notebooks/EDA_EdUni.ipynb`
   - EDA original de continuidad del proyecto.

## Validación contra rúbrica

Ver:

- `docs/RUBRICA_CUMPLIMIENTO_EV2.md`
- `docs/InformeTecnico_EV2.md`

## Verificación rápida

```bash
kedro run
python -m evparcial.ml.run_full_modeling
python -m pytest -q
python -m py_compile streamlit_app.py
```
