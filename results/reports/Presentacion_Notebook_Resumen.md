# Resumen notebook de presentacion

| Bloque | Resultado |
|---|---|
| Clasificacion | logistic_regression / F1=0.839, Recall=0.929, ROC-AUC=0.873 |
| Regresion | random_forest_regressor / RMSE=1.219, MAE=0.820, R2=0.374 |
| Optimizacion clasificacion | F1 mejora +0.008 |
| Optimizacion regresion | RMSE cambia -0.049 |
| No supervisado | KMeans con 3 clusters seleccionado por accionabilidad y Davies-Bouldin bajo |
| Leakage | Sin columnas target/derivadas en features; imputacion dentro de sklearn Pipeline |