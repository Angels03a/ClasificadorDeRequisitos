# F04 — Evaluación independiente

La línea base de F03 es `e814f69097fc9513247a01efed34bf1e7b4a9d75`.
E1 (Multinomial Naive Bayes, alpha 0.1, sin stop words) y E4 (Random Forest,
50 árboles, sin límite explícito de profundidad) quedaron seleccionadas por F1
macro medio de validación cruzada. No se cambian hiperparámetros en F04.

## Ejecución

Desde la raíz, con el entorno de F03 y el CSV aprobado:

```powershell
python -m unittest discover -s pruebas -v
python ejecutar_evaluacion_final.py
```

El ejecutor comprueba SHA-256 del CSV, versiones de Python y bibliotecas,
catálogo, particiones y selección de F03. Entrena exclusivamente con los 320
registros de ajuste y predice sobre los 80 reservados. No vuelve a ejecutar
validación cruzada. Rechaza resultados o modelos preexistentes; no los elimine
para repetir la evaluación con otros hiperparámetros.

## Evidencias

En `resultados/evaluacion_final/` se generan:

- `resumen.csv`: Accuracy, F1 macro y aciertos/total por modelo.
- `metricas_clases.csv`: Precision, Recall, F1 y Support para las cinco clases.
- `matrices.json`, `matriz_E1.png`, `matriz_E4.png`: filas reales, columnas predichas.
- `reproducibilidad.json`: huellas de los reportes F03, selección, particiones,
  versiones, huella del CSV y del artefacto de modelos.
- `predicciones.csv`: índice de fila del CSV sin encabezado (base cero), etiqueta
  real, predicha y acierto por modelo. No contiene texto; mantener este detalle
  por registro fuera de Git mientras no se confirme la licencia del corpus.

Los modelos se guardan en `datos/procesados/modelos.joblib`, excluido de Git.
Cargar solo artefactos generados localmente y de confianza. No se usan los 70
registros de `test.txt` en esta evaluación. La independencia es a nivel de
registros; no se ha confirmado independencia por proyecto.

## Resultados de prueba independiente — 5 de diciembre de 2026

Ejecución local de Ángel sobre el mismo CSV fijado en F03. Se aprobaron 57
pruebas automatizadas en 18.864 s. Se generaron siete reportes, 160 predicciones
(80 por modelo) y `modelos.joblib` (1 189 986 bytes); la carga posterior identificó
E1 y E4. Las matrices y métricas comunicadas por consola son consistentes.

| Modelo | Accuracy (%) | F1 macro (%) | Aciertos | Errores |
|---|---:|---:|---:|---:|
| E1 — Naive Bayes | 82.50 | 80.60 | 66/80 | 14 |
| E4 — Random Forest | 80.00 | 62.92 | 64/80 | 16 |

La ventaja descriptiva de E1 es 2.50 pp de Accuracy y 17.68 pp de F1 macro.
El ranking coincide con la selección previa por validación. No se seleccionan
nuevamente hiperparámetros a partir de estos resultados.

### Métricas por categoría

| Categoría | Support | E1 Precision | E1 Recall | E1 F1 | E4 Precision | E4 Recall | E4 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Funcional | 42 | 100.00 | 80.95 | 89.47 | 75.00 | 100.00 | 85.71 |
| Seguridad | 11 | 71.43 | 90.91 | 80.00 | 77.78 | 63.64 | 70.00 |
| Rendimiento | 10 | 77.78 | 70.00 | 73.68 | 100.00 | 80.00 | 88.89 |
| Usabilidad | 13 | 61.11 | 84.62 | 70.97 | 100.00 | 53.85 | 70.00 |
| Escalabilidad | 4 | 80.00 | 100.00 | 88.89 | 0.00 | 0.00 | 0.00 |

Métricas en porcentaje; Support es el número de casos reales. Precision de
E4 para escalabilidad se reporta como cero por la convención `zero_division=0`:
no existe ninguna predicción de esa clase y la razón matemática es indefinida.

### Matrices y errores

Orden de categorías: funcional, seguridad, rendimiento, usabilidad,
escalabilidad. Filas reales, columnas predichas. E1:

```text
34  2  1  4  1
 0 10  0  1  0
 0  1  7  2  0
 0  1  1 11  0
 0  0  0  0  4
```

E4:

```text
42  0  0  0  0
 4  7  0  0  0
 0  2  8  0  0
 6  0  0  7  0
 4  0  0  0  0
```

- E1: ningún requisito no funcional fue predicho como funcional. Ocho
  funcionales se clasificaron como no funcionales; el error individual más
  frecuente fue funcional a usabilidad (4). Identificó los cuatro casos de
  escalabilidad, con un falso positivo de funcional.
- E4: clasificó correctamente los 42 funcionales, pero predijo funcional en
  56 casos, incluyendo 14 no funcionales (4 de seguridad, 6 de usabilidad y
  4 de escalabilidad). No predijo escalabilidad en ningún caso. Su mejor
  F1 por clase frente a E1 fue rendimiento (88.89 frente a 73.68 %).
- La exactitud global oculta estas diferencias: un clasificador trivial que
  siempre predijera funcional tendría 52.50 % de Accuracy en esta partición.
  Ambos lo superan, pero E1 distribuye mejor su desempeño entre las clases.

### Comparación con validación cruzada

| Modelo | Accuracy CV (%) | Accuracy prueba (%) | F1 macro CV (%) | F1 macro prueba (%) |
|---|---:|---:|---:|---:|
| E1 | 79.69 | 82.50 | 73.40 | 80.60 |
| E4 | 74.06 | 80.00 | 60.84 | 62.92 |

Las métricas de CV son medias de cinco folds; las de prueba corresponden a
un único hold-out. Los valores superiores en prueba no prueban ausencia de
sobreajuste ni mejora estadísticamente significativa: difieren las muestras
y el tamaño de ajuste (256 por fold frente a 320 para la prueba).

### Limitaciones y decisiones

La clase escalabilidad tiene solo cuatro casos de prueba; cada acierto cambia
su Recall en 25 pp. El desbalance podría contribuir a la concentración de
predicciones de E4 en funcional, pero no demuestra una causa. No se garantiza
independencia por proyecto, ni generalización a otros corpus o al español.
Las diferencias son descriptivas; no se realizó prueba de significancia.
Se conserva E1 como opción principal del prototipo y E4 como comparador,
utilizando los mismos modelos entrenados en F04. No se publican textos ni
predicciones individuales. El análisis de ejemplos textuales queda pendiente
de revisión local del CSV y de las predicciones por índice; las matrices
permiten identificar tipos de confusión, no explicar el contenido de cada caso.

Fuente: salidas PowerShell de la ejecución local y métricas agregadas de
F03 publicadas en el commit de línea base. No se ha ejecutado `test.txt`
como evaluación complementaria.
