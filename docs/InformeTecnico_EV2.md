# Informe Técnico — Evaluación Parcial 2
## Programación para la Ciencia de Datos — SCY1101

**Proyecto:** Educación Universitaria — continuidad de Evaluación Parcial 1  
**Estudiante:** Manuel Alejandro Díaz Mancilla  
**Framework base:** Kedro + Scikit-learn  
**Dataset:** estudiantes, inscripciones, calificaciones y asistencia integrados  
**Fuente de referencia:** Kaggle, `students-grading-dataset`

---

## 1. Resumen ejecutivo

Este proyecto continúa el flujo desarrollado en la Evaluación Parcial 1 y lo extiende hacia un ciclo completo de machine learning. La base de datos integrada corresponde a un caso de educación universitaria basado en el dataset público de Kaggle `students-grading-dataset`, donde se consolidan datos de estudiantes, inscripciones, calificaciones y asistencia. A partir de esta información se construyen modelos supervisados y no supervisados para analizar rendimiento académico, predicción de aprobación, estimación de nota final y segmentación exploratoria de perfiles estudiantiles.

El flujo mantiene la lógica profesional del proyecto Kedro original: datos crudos en `data/01_raw`, datos limpios en `data/02_intermediate`, dataset integrado en `data/03_primary`, dataset transformado en `data/04_feature`, reportes en `data/08_reporting` y nuevos artefactos de modelado en `results/`, `plots/` y `models/trained_models/`.

Los modelos supervisados implementados incluyen clasificación y regresión con Scikit-learn. Para clasificación, el objetivo es predecir la variable `aprobado`. Para regresión, el objetivo es estimar `nota_final_ponderada`. También se incorpora análisis no supervisado con PCA, KMeans, DBSCAN y clustering jerárquico aglomerativo para explorar agrupaciones de estudiantes según comportamiento académico y asistencia.

---

## 2. Objetivo del proyecto

Construir una solución reproducible de machine learning aplicada a un problema de negocio educativo: generar una alerta temprana de desempeño académico para priorizar apoyo estudiantil durante el semestre. El valor del modelo no está en “adivinar notas” como ejercicio abstracto, sino en ayudar a coordinadores académicos, tutores o equipos de retención a identificar inscripciones que podrían necesitar intervención antes del cierre del curso.

Objetivos específicos:

1. Reutilizar el dataset limpio e integrado generado en la Evaluación Parcial 1.
2. Implementar múltiples modelos supervisados de clasificación y regresión.
3. Evaluar modelos mediante validación cruzada y métricas comparativas.
4. Optimizar hiperparámetros usando `GridSearchCV` y `RandomizedSearchCV`.
5. Aplicar aprendizaje no supervisado con reducción de dimensionalidad y clustering.
6. Documentar resultados, decisiones técnicas y recomendaciones.

---

## 3. Organización del proyecto

La estructura del proyecto queda preparada para una entrega reproducible:

```text
evparcial/
├── data/
│   ├── 01_raw/
│   ├── 02_intermediate/
│   ├── 03_primary/
│   ├── 04_feature/
│   └── 08_reporting/
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_supervised_modeling.ipynb
│   ├── 03_model_evaluation.ipynb
│   ├── 04_hyperparameter_optimization.ipynb
│   └── 05_final_analysis.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── hyperparameter_tuning.py
│   └── evparcial/ml/
├── models/trained_models/
├── results/metrics/
├── plots/
└── README.md
```

Esta organización permite separar datos, código, notebooks, modelos entrenados y resultados, facilitando revisión, ejecución y versionado.

---

## 4. Marco metodológico

La solución utiliza un enfoque de ingeniería de datos y machine learning basado en pipelines. Primero se parte desde el dataset integrado de la Evaluación Parcial 1. Luego se preparan variables numéricas y categóricas. Las variables numéricas se imputan con mediana y se escalan con `StandardScaler`. Las variables categóricas se imputan con moda y se codifican con `OneHotEncoder`.

La elección de Scikit-learn es adecuada porque permite construir pipelines reproducibles, comparar algoritmos de forma homogénea y aplicar validación cruzada y búsqueda de hiperparámetros con bajo costo de implementación.

Para evitar fuga de información, el modelado excluye identificadores personales y variables derivadas directamente del resultado académico. En clasificación no se usan `nota_final_ponderada`, `nota_promedio`, `nota_minima`, `nota_maxima`, `resultado_academico` ni `riesgo_academico`. En regresión tampoco se usan esas variables finales ni `aprobado`.

La mejora del dataset se realizó incorporando variables tempranas y defendibles: `nota_eval_1`, `nota_eval_2`, `promedio_evaluaciones_tempranas`, `brecha_eval_1_2`, `tendencia_notas`, `ponderacion_temprana`, `proporcion_evaluaciones_tempranas`, `tasa_inasistencia_no_justificada`, `tasa_tardanza` y `tasa_presencia_estricta`. Todas estas variables se derivan desde registros reales de `calificaciones_clean` y `asistencia_clean`; no se crean notas, clases ni estudiantes ficticios.

Para evitar targets inventados, el entrenamiento supervisado se limita a inscripciones con calificación real registrada (`tiene_calificacion = 1`). Esto reduce la muestra de modelado a 425 inscripciones de 795 registros totales, pero mejora la validez metodológica: una inscripción sin nota registrada no se trata como reprobada ni como nota cero.

---

## 5. Modelos supervisados implementados

### 5.1 Clasificación

Variable objetivo: `aprobado`.

Modelos implementados:

- Regresión logística.
- Árbol de decisión.
- Random Forest.
- KNN.

La clasificación responde a una necesidad de negocio clara: anticipar si un estudiante aprobará o no una inscripción/asignatura según sus características académicas y de asistencia.

Métricas utilizadas:

- Accuracy.
- Balanced Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.

Se prioriza F1-score porque equilibra precisión y exhaustividad. Esto es útil cuando interesa detectar estudiantes en riesgo sin depender únicamente de la exactitud global.

Resultado principal: con entrenamiento balanceado por sobremuestreo, Logistic Regression obtiene el mejor desempeño de clasificación, con F1 de test de 0.839 y recall de 0.929. El recall alto es valioso para un sistema de alerta temprana, porque reduce la probabilidad de dejar sin detectar casos que podrían requerir apoyo académico.

El balanceo se aplica solo sobre el conjunto de entrenamiento; el conjunto de test se mantiene intacto para evitar una evaluación artificial. Además, se conserva `class_weight="balanced"` en modelos compatibles.

### 5.2 Regresión

Variable objetivo: `nota_final_ponderada`.

Modelos implementados:

- Regresión lineal.
- Árbol de decisión regresor.
- Random Forest regresor.

Métricas utilizadas:

- R².
- MAE.
- RMSE.

Se prioriza RMSE para penalizar errores grandes en la predicción de nota, ya que un error alto puede afectar decisiones académicas.

Resultado principal: Random Forest Regressor obtiene el mejor desempeño de regresión con RMSE de test de 1.215, MAE de 0.819 y R² de 0.378. Esta métrica es más baja que versiones anteriores porque ya no se entrena con targets fabricados ni con la nota final indirectamente disponible. La regresión se interpreta como apoyo aproximado para estimar desempeño, no como mecanismo automático de decisión.

---

## 6. Aprendizaje no supervisado

Para exploración no supervisada se aplicó PCA, KMeans, DBSCAN y clustering jerárquico aglomerativo. PCA reduce el espacio de variables a dos componentes principales para visualizar patrones globales. KMeans permite agrupar registros con comportamiento similar usando centroides; DBSCAN agrega una mirada de densidad útil para encontrar posibles casos atípicos; y el clustering jerárquico permite contrastar si la segmentación aparece sin asumir centroides.

Este análisis no busca predecir una etiqueta, sino descubrir perfiles. Por ejemplo, grupos con alta asistencia y alto rendimiento, estudiantes con bajo rendimiento pero asistencia aceptable, o casos de alto riesgo académico.

Métricas utilizadas:

- Silhouette Score.
- Varianza explicada por PCA.
- Calinski-Harabasz.
- Davies-Bouldin.

Resultado principal: se comparan las métricas de los tres métodos en `results/metrics/unsupervised_model_comparison.csv`. KMeans se conserva como segmentación final con 3 clusters porque entrega perfiles accionables, estables y sin puntos ruido. DBSCAN se interpreta como herramienta complementaria para detectar observaciones atípicas, no como reemplazo directo del segmentador principal. Esto indica grupos útiles para exploración, aunque no debe interpretarse como clasificación causal.

---

## 7. Optimización de hiperparámetros

Se implementaron dos estrategias:

1. `GridSearchCV` para Random Forest Classifier.
2. `RandomizedSearchCV` para Random Forest Regressor.

`GridSearchCV` evalúa combinaciones definidas de forma exhaustiva y es apropiado cuando el espacio de búsqueda es pequeño. `RandomizedSearchCV` prueba combinaciones aleatorias y es más eficiente cuando el espacio de búsqueda es mayor.

Los hiperparámetros optimizados incluyen:

- `n_estimators`.
- `max_depth`.
- `min_samples_split`.
- `min_samples_leaf`.

El impacto se analiza comparando la métrica de validación cruzada antes y después de la búsqueda.

Impacto observado: en clasificación, GridSearchCV mejora el F1 de test de Random Forest de 0.761 a 0.817. En regresión, RandomizedSearchCV reduce el RMSE de test de Random Forest Regressor de 1.215 a 1.162. Esto muestra que la optimización aporta mejora real sin cambiar la definición del problema ni introducir variables con fuga.

El proyecto también incorpora callbacks de Kedro en `src/evparcial/hooks.py`, dejando una bitácora de ejecución en `data/08_reporting/kedro_callbacks_log.jsonl`. Esto aporta trazabilidad operacional del pipeline.

---

## 8. Resultados generados

La ejecución del flujo completo produce:

- `results/metrics/classification_metrics.csv`
- `results/metrics/regression_metrics.csv`
- `results/metrics/gridsearch_classifier.json`
- `results/metrics/randomsearch_regressor.json`
- `results/metrics/unsupervised_model_comparison.csv`
- `results/metrics/unsupervised_model_comparison.json`
- `results/metrics/unsupervised_pca_kmeans.json`
- `plots/classification_f1.png`
- `plots/regression_rmse.png`
- `plots/classification_confusion_matrix.png`
- `plots/pca_kmeans_clusters.png`
- `models/trained_models/best_classification_model.joblib`
- `models/trained_models/best_regression_model.joblib`
- `models/trained_models/optimized_classification_model.joblib`
- `models/trained_models/optimized_regression_model.joblib`

---

## 9. Reproducibilidad

El proyecto usa `random_state=42` para asegurar resultados consistentes. Además, todas las transformaciones están encapsuladas en pipelines de Scikit-learn, evitando fugas de datos entre entrenamiento y prueba.

La ejecución principal se puede realizar con:

```bash
python -m evparcial.ml.run_full_modeling
```

También se puede revisar paso a paso desde los notebooks numerados.

---

## 10. Conclusiones

El proyecto cumple un ciclo completo de ciencia de datos: carga, limpieza, transformación, modelado, evaluación, optimización y análisis final. La continuidad con Kedro permite mantener trazabilidad desde los datos originales hasta los modelos entrenados.

Desde el punto de vista técnico, los pipelines reducen errores manuales, permiten comparar modelos en igualdad de condiciones y facilitan reproducibilidad. Desde el punto de vista de negocio, el sistema puede apoyar alertas tempranas de riesgo académico y priorizar intervenciones estudiantiles.

---

## 11. Recomendaciones futuras

1. Incorporar más semestres para mejorar generalización temporal.
2. Agregar validación por cohortes para evitar sobreajuste histórico.
3. Incorporar interpretabilidad con importancia de variables.
4. Conectar el flujo a un dashboard académico.
5. Monitorear deriva de datos entre periodos académicos.
6. Evaluar ajuste de umbral en clasificación si hay desbalance de clases.

---

## 12. Referencias

- Documentación oficial de Scikit-learn.
- Documentación oficial de Pandas.
- Documentación oficial de NumPy.
- Documentación oficial de Kedro.
- Kaggle: https://www.kaggle.com/datasets/mahmoudelhemaly/students-grading-dataset
