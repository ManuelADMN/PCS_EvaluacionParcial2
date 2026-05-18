# EV Parcial 2 - SCY1101

## Proyecto

Caso: Educación Universitaria  
Framework: Kedro + Scikit-learn + Streamlit
Fuente de referencia del dataset: Kaggle, `students-grading-dataset`.

El proyecto construye una alerta temprana de riesgo académico. La meta no es
predecir por predecir: el modelo ayuda a priorizar apoyo a estudiantes durante
el semestre usando datos reales de calificaciones parciales, asistencia y
contexto académico.

## Datos de Entrada

Dataset de referencia: <https://www.kaggle.com/datasets/mahmoudelhemaly/students-grading-dataset>

Los datos crudos están en `data/01_raw/`:

- `estudiantes.csv`: información del estudiante.
- `inscripciones.csv`: asignaturas inscritas.
- `calificaciones.csv`: notas, ponderaciones y número de evaluación.
- `asistencia.csv`: registros de asistencia por clase.

No se crean estudiantes, notas ni asistencias falsas. Las variables nuevas se
derivan desde datos reales.

## Cómo Ejecutar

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

## Qué Predice Cada Modelo

### Clasificación

Target: `aprobado`

Pregunta: con la información parcial disponible, ¿esta inscripción/asignatura
probablemente terminará aprobada o en riesgo?

Valor: priorizar intervención académica temprana.

Modelos:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- KNN Classifier

Métricas: accuracy, balanced accuracy, precision, recall, F1, ROC-AUC y log loss.
El balanceo se aplica solo sobre train mediante sobremuestreo.

Resultado actual:

- Mejor modelo: `balanced_logistic_regression`
- F1 test: `0.839`
- Recall test: `0.929`
- ROC-AUC: `0.876`

### Regresión

Target: `nota_final_ponderada`

Pregunta: ¿qué nota final aproximada podría obtener la inscripción?

Valor: dimensionar riesgo académico en escala de nota. No se usa como decisión
automática.

Modelos:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Métricas: R2, MAE y RMSE.

Resultado actual:

- Mejor modelo: `random_forest_regressor`
- RMSE test: `1.215`
- MAE test: `0.819`
- R2 test: `0.378`

### No Supervisado

Técnicas: PCA + KMeans, DBSCAN y clustering jerárquico aglomerativo

Pregunta: ¿qué grupos de inscripciones se parecen entre sí por comportamiento
académico, asistencia y contexto?

Valor: descubrir perfiles sin usar etiquetas de aprobación.

Variables observadas:

- Notas tempranas: `nota_eval_1`, `nota_eval_2`, `promedio_evaluaciones_tempranas`
- Evolución: `brecha_eval_1_2`, `tendencia_notas`
- Cobertura evaluativa: `ponderacion_temprana`, `evaluaciones_tempranas`, `proporcion_evaluaciones_tempranas`
- Asistencia: `total_clases`, `tasa_asistencia`, `tasa_presencia_estricta`, `tasa_inasistencia_no_justificada`, `tasa_tardanza`
- Contexto: `carga_asignaturas`, `antiguedad_ingreso`, `carrera`, `sede`, `estado_matricula`, `nombre_asignatura`, `seccion`

Resultado actual:

- Clusters: `3`
- Silhouette: `0.772`
- Calinski-Harabasz: `2399.797`
- Davies-Bouldin: `0.388`

Comparación metodológica:

- `KMeans`: segmentación final por estabilidad, lectura simple y ausencia de puntos ruido.
- `DBSCAN`: útil para detectar casos atípicos, pero puede concentrar demasiado ruido según `eps`.
- `Agglomerative`: alternativa jerárquica para contrastar si los grupos aparecen sin centroides.

### KNN Exploratorio

KNN en Streamlit y en el notebook no supervisado no reemplaza al modelo
principal. Se usa para encontrar inscripciones similares y explicar un caso con
vecinos históricos. No usa targets ni predicciones como entrada.

## Separación Train/Test

El split se realiza antes del entrenamiento supervisado. El balanceo de clases
se aplica únicamente a train. Streamlit no entrena ni recalcula modelos; solo
lee outputs generados sobre test:

- `results/test_outputs/classification_test_predictions.csv`
- `results/test_outputs/regression_test_predictions.csv`

## Outputs Principales

Datos:

- `data/02_intermediate/*_clean.csv`
- `data/03_primary/dataset_universitario.csv`
- `data/04_feature/dataset_universitario_modelo.csv`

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

## Notebooks

1. `notebooks/01_exploratory_analysis.ipynb`: EDA completo y ejecución de Kedro hasta model input.
2. `notebooks/02_supervised_modeling.ipynb`: split train/test, entrenamiento supervisado y balanceo.
3. `notebooks/03_model_evaluation.ipynb`: testing, matrices, curvas y métricas supervisadas.
4. `notebooks/04_hyperparameter_optimization.ipynb`: GridSearchCV y RandomizedSearchCV.
5. `notebooks/05_final_analysis.ipynb`: lectura final de métricas, predicciones y valor del modelo.
6. `notebooks/06_unsupervised_modeling.ipynb`: PCA, KMeans, DBSCAN, clustering jerárquico, técnica del codo y KNN exploratorio.
7. `notebooks/EDA_EdUni.ipynb`: EDA original de continuidad del proyecto.

## Validación Contra Rúbrica

Ver:

- `docs/RUBRICA_CUMPLIMIENTO_EV2.md`
- `docs/InformeTecnico_EV2.md`
- `docs/Presentacion_EV2.md`
- `docs/Defensa_Rubrica_EV2.md`
- `docs/Ficha_Modelo_EV2.md`
- `CHECKLIST_ENTREGA_EV2.md`

## Verificación Rápida

```bash
kedro run
python -m evparcial.ml.run_full_modeling
python -m pytest -q
python -m py_compile streamlit_app.py
```
