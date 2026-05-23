# Diccionario de nodos Kedro para grabar video

Este documento esta pensado para copiar y pegar comandos en PowerShell, uno por uno, mientras grabas la ejecucion del flujo.

Ejecutar siempre desde la raiz del proyecto:

```powershell
cd "C:\Users\madzm\OneDrive\Desktop\Proyectos\Kedro\EvParcial2"
```

Si Python no encuentra el paquete `evparcial`, activa `PYTHONPATH`:

```powershell
$env:PYTHONPATH="src"
```

## 0. Verificar pipelines registrados

```powershell
kedro registry list
```

Salida esperada:

```text
__default__
data_cleaning
data_ingestion
data_transform
data_validation
```

## 1. Diagnostico inicial

Nodo:

```text
build_initial_diagnostic_node
```

Comando:

```powershell
kedro run --nodes build_initial_diagnostic_node
```

Que hace:

- Lee las tablas crudas.
- Calcula filas, columnas, nulos y duplicados.

Output principal:

```text
data/08_reporting/diagnostico_inicial.csv
```

## 2. Limpieza de estudiantes

Nodo:

```text
clean_estudiantes_node
```

Comando:

```powershell
kedro run --nodes clean_estudiantes_node
```

Que hace:

- Limpia identificadores de estudiantes.
- Normaliza nombre, RUT, email, carrera, sede y estado de matricula.
- Valida rangos de anio de ingreso.

Output principal:

```text
data/02_intermediate/estudiantes_clean.csv
```

## 3. Limpieza de inscripciones

Nodo:

```text
clean_inscripciones_node
```

Comando:

```powershell
kedro run --nodes clean_inscripciones_node
```

Que hace:

- Limpia inscripciones por asignatura.
- Normaliza codigo de asignatura, seccion, docente, semestre y anio.
- Valida rangos de semestre y periodo academico.

Output principal:

```text
data/02_intermediate/inscripciones_clean.csv
```

## 4. Limpieza de calificaciones

Nodo:

```text
clean_calificaciones_node
```

Comando:

```powershell
kedro run --nodes clean_calificaciones_node
```

Que hace:

- Limpia notas y ponderaciones.
- Valida que las notas esten en escala esperada.
- Normaliza numero y tipo de evaluacion.

Output principal:

```text
data/02_intermediate/calificaciones_clean.csv
```

## 5. Limpieza de asistencia

Nodo:

```text
clean_asistencia_node
```

Comando:

```powershell
kedro run --nodes clean_asistencia_node
```

Que hace:

- Limpia registros de asistencia.
- Normaliza estados como presente, ausente, justificado o tardanza.
- Normaliza fechas y tipo de clase.

Output principal:

```text
data/02_intermediate/asistencia_clean.csv
```

## 6. Comparacion antes/despues de limpieza

Nodo:

```text
compare_before_after_cleaning_node
```

Comando:

```powershell
kedro run --nodes compare_before_after_cleaning_node
```

Que hace:

- Compara calidad de datos antes y despues de la limpieza.
- Resume nulos, duplicados y dimensiones por tabla.

Output principal:

```text
data/08_reporting/comparacion_limpieza.csv
```

## 7. Construccion del dataset universitario

Nodo:

```text
build_dataset_universitario_node
```

Comando:

```powershell
kedro run --nodes build_dataset_universitario_node
```

Que hace:

- Integra estudiantes, inscripciones, calificaciones y asistencia.
- Crea variables tempranas:
  - `nota_eval_1`
  - `nota_eval_2`
  - `promedio_evaluaciones_tempranas`
  - `brecha_eval_1_2`
  - `tasa_asistencia`
  - `tasa_inasistencia_no_justificada`
  - `carga_asignaturas`
- Construye targets:
  - `aprobado`
  - `nota_final_ponderada`

Outputs principales:

```text
data/03_primary/dataset_universitario.csv
data/08_reporting/resumen_asignaturas.csv
```

## 8. Construccion del dataset de modelado seguro

Nodo:

```text
build_dataset_modelo_node
```

Comando:

```powershell
kedro run --nodes build_dataset_modelo_node
```

Que hace:

- Genera dataset de features para analisis/modelado.
- Escala variables numericas permitidas.
- Codifica categoricas permitidas.
- Evita exponer one-hot encodings derivados del target como `riesgo_academico_*` o `resultado_academico_*`.

Output principal:

```text
data/04_feature/dataset_universitario_modelo.csv
```

## 9. Generacion de reportes visuales

Nodo:

```text
generate_visual_reports_node
```

Comando:

```powershell
kedro run --nodes generate_visual_reports_node
```

Que hace:

- Genera graficos para EDA y reporte.
- Usa outputs de limpieza y dataset integrado.

Outputs principales:

```text
data/08_reporting/nulos_antes_despues.png
data/08_reporting/distribucion_notas_finales.png
data/08_reporting/asistencia_promedio_por_carrera.png
```

## 10. Validacion final

Nodo:

```text
validate_final_outputs_node
```

Comando:

```powershell
kedro run --nodes validate_final_outputs_node
```

Que hace:

- Valida esquema esperado.
- Revisa nulos criticos.
- Revisa integridad entre estudiantes, inscripciones, calificaciones y asistencia.

Output principal:

```text
data/08_reporting/reporte_validacion.json
```

## 11. Auditoria de datasets

Nodo:

```text
build_audit_report_node
```

Comando:

```powershell
kedro run --nodes build_audit_report_node
```

Que hace:

- Genera auditoria general de datasets.
- Calcula dimensiones, nulos, duplicados y checksum.
- Sirve como evidencia de trazabilidad.

Output principal:

```text
data/08_reporting/auditoria_datasets.csv
```

## Secuencia recomendada para grabar el video

Copia y pega estos comandos uno por uno:

```powershell
kedro registry list
```

```powershell
kedro run --nodes build_initial_diagnostic_node
```

```powershell
kedro run --nodes clean_estudiantes_node
```

```powershell
kedro run --nodes clean_inscripciones_node
```

```powershell
kedro run --nodes clean_calificaciones_node
```

```powershell
kedro run --nodes clean_asistencia_node
```

```powershell
kedro run --nodes compare_before_after_cleaning_node
```

```powershell
kedro run --nodes build_dataset_universitario_node
```

```powershell
kedro run --nodes build_dataset_modelo_node
```

```powershell
kedro run --nodes generate_visual_reports_node
```

```powershell
kedro run --nodes validate_final_outputs_node
```

```powershell
kedro run --nodes build_audit_report_node
```

## Comandos extra para cerrar el video

Ejecutar pipeline completo:

```powershell
kedro run
```

Entrenar modelos y regenerar metricas:

```powershell
$env:PYTHONPATH="src"
python -m evparcial.ml.run_full_modeling
```

Ejecutar notebook unico de presentacion:

```powershell
$env:PYTHONPATH="src"
python -m jupyter nbconvert --to notebook --execute notebooks\00_presentacion_ev2_completa.ipynb --inplace --ExecutePreprocessor.timeout=1200
```

Ejecutar tests:

```powershell
$env:PYTHONPATH="src"
python -m pytest -q
```

## Frase breve para narrar mientras grabas

> Estoy ejecutando cada nodo del pipeline Kedro por separado para demostrar reproducibilidad. El flujo parte desde datos crudos, limpia cada tabla, integra el dataset universitario, genera un dataset de modelado seguro sin fuga de informacion, crea visualizaciones, valida salidas y deja una auditoria final en `data/08_reporting`.
