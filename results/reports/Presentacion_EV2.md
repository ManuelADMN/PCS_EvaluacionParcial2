# Presentación EV2 - Guion de 15 minutos

## 1. Problema real y objetivo

El proyecto aborda una alerta temprana de riesgo académico en educación superior. El problema no es solo predecir una nota: la institución necesita priorizar apoyo antes de que el semestre termine. Con asistencia, evaluaciones tempranas y contexto académico se busca detectar inscripciones con señales de riesgo para orientar tutorías, seguimiento docente y decisiones de retención.

## 2. Datos y contexto

La fuente de referencia es el dataset público de Kaggle `students-grading-dataset`. En el proyecto se organiza la información como un caso universitario con estudiantes, inscripciones, calificaciones y asistencia. No se inventan notas ni etiquetas: las variables nuevas se derivan desde registros reales.

El flujo usa Kedro para dejar trazabilidad desde `data/01_raw` hasta outputs en `results/`, `plots/` y `models/`.

## 3. Preparación de datos

Se limpian datos crudos, se integran tablas y se generan variables tempranas:

- notas de evaluación 1 y 2;
- promedio temprano;
- brecha entre evaluaciones;
- tendencia de notas;
- tasa de asistencia;
- inasistencia no justificada;
- carga académica;
- antigüedad de ingreso.

Se evita fuga de información quitando variables finales como `nota_final_ponderada`, `nota_promedio`, `resultado_academico` y `riesgo_academico` cuando corresponde.

## 4. Modelos supervisados

Clasificación:

- Logistic Regression;
- Decision Tree;
- Random Forest;
- KNN.

Objetivo: predecir `aprobado`.

Regresión:

- Linear Regression;
- Decision Tree Regressor;
- Random Forest Regressor.

Objetivo: estimar `nota_final_ponderada`.

La clasificación usa balanceo solo sobre train y modelos con `class_weight="balanced"` cuando aplica. El test se mantiene intacto.

## 5. Métricas e interpretación

Para clasificación se reportan accuracy, balanced accuracy, precision, recall, F1, ROC-AUC y log loss. En este contexto el recall es crítico porque un falso negativo implica no detectar a un estudiante que podría necesitar apoyo.

Para regresión se reportan MAE, RMSE y R2. RMSE se interpreta en escala de nota y penaliza errores grandes.

Resultado principal de clasificación: `balanced_logistic_regression`, F1 test cercano a `0.839`, recall test cercano a `0.929` y ROC-AUC cercano a `0.876`.

Resultado principal de regresión: `random_forest_regressor`, RMSE test cercano a `1.215`.

## 6. Optimización

Se aplica `GridSearchCV` para Random Forest Classifier y `RandomizedSearchCV` para Random Forest Regressor. La optimización se hace con validación cruzada sobre train y se compara contra el baseline en test.

Impacto:

- Random Forest de clasificación mejora F1 test de aproximadamente `0.761` a `0.817`.
- Random Forest de regresión reduce RMSE test de aproximadamente `1.215` a `1.162`.

## 7. Aprendizaje no supervisado

Se comparan tres técnicas:

- KMeans;
- DBSCAN;
- clustering jerárquico aglomerativo.

Todas se evalúan en una proyección PCA común. DBSCAN logra mayor silhouette, pero detecta puntos ruido y genera más grupos. KMeans se selecciona como segmentación final porque entrega tres perfiles accionables, sin ruido y con el menor Davies-Bouldin.

Uso real: segmentar estrategias de apoyo. No todos los estudiantes en riesgo necesitan la misma intervención: algunos tienen bajo rendimiento con buena asistencia, otros baja asistencia con evaluaciones débiles, y otros requieren seguimiento por carga académica o contexto.

## 8. Recomendaciones

1. Usar el clasificador como herramienta de priorización, no como decisión automática.
2. Revisar semanalmente estudiantes con baja probabilidad de aprobación.
3. Complementar el score con criterio docente y entrevistas breves.
4. Reentrenar con nuevos semestres para mejorar generalización.
5. Monitorear métricas por carrera y sede para detectar sesgos operativos.

