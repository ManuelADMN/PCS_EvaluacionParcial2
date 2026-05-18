# Ficha técnica y ética del modelo

## Propósito

Apoyar una alerta temprana de riesgo académico en educación superior. El modelo prioriza casos para revisión humana; no debe usarse para sancionar, excluir o decidir automáticamente la continuidad de un estudiante.

## Usuarios esperados

- coordinación académica;
- tutores;
- docentes jefes de asignatura;
- equipos de retención o acompañamiento estudiantil.

## Entradas principales

- evaluaciones tempranas;
- asistencia;
- tardanzas e inasistencias no justificadas;
- carga académica;
- carrera, sede, asignatura y sección;
- antigüedad de ingreso.

## Salidas

- probabilidad de aprobación;
- clasificación de riesgo;
- estimación aproximada de nota final;
- cluster o perfil académico exploratorio.

## Riesgos

- confundir correlación con causalidad;
- interpretar el score como decisión automática;
- sesgos por carrera, sede o asignatura;
- cambios entre semestres que degraden desempeño;
- ausencia de variables cualitativas importantes, como salud, trabajo, conectividad o situación familiar.

## Controles aplicados

- separación train/test;
- balanceo solo en train;
- exclusión de variables con fuga de información;
- validación cruzada;
- comparación de múltiples métricas;
- trazabilidad con callbacks de Kedro;
- documentación de supuestos y limitaciones.

## Recomendación de uso

Usar el modelo como semáforo de priorización. Un caso de alto riesgo debe activar revisión humana, conversación con el estudiante y apoyo académico proporcional. El sistema no reemplaza juicio profesional.

