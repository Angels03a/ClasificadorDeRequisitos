# F03 — Ejecución y registro experimental

El ejecutor `ejecutar_experimentos.py` reutiliza `evaluar_configuraciones`
y las funciones de selección de F02. No ajusta modelos sobre el conjunto
reservado ni genera modelos definitivos. No utiliza MySQL.

## Línea base

CSV preparado: `datos/procesados/requisitos.csv`.
SHA-256: `6686010C888B918C268D4E1898C07F1459399D9D0A2736739C862BD4327606A5`.
Entorno local confirmado antes de la ejecución: Python 3.11.9,
scikit-learn 1.9.1, NumPy 2.4.6, SciPy 1.17.1 y Joblib 1.6.0.
Las versiones efectivas se registran durante la ejecución.

Primero validar el código con `python -m unittest discover -s pruebas -v`.
Después de aprobar la implementación, ejecutar desde la raíz:

```powershell
python ejecutar_experimentos.py
```

El comando comprueba la huella del CSV antes de entrenar. Si la carpeta
`resultados/experimentos/` existe, no la sobrescribe. Si se requiere una
repetición, conservar la ejecución anterior fuera de esa ruta antes de
volver a ejecutar; documentar el motivo y no cambiar el protocolo a partir
de los resultados de prueba.

## Evidencias generadas

- `configuraciones.json`: catálogo, hiperparámetros declarados y parámetros
  efectivos de los estimadores y vectorizadores.
- `metricas_folds.csv`: Accuracy y F1 macro por fold, 40 filas de datos.
- `resumen.csv`: medias y desviaciones estándar por configuración, ocho filas.
  La desviación se calcula con denominador cinco (poblacional, ddof=0);
  describe la dispersión observada, no un intervalo de confianza.
- `reproducibilidad.json`: huella del CSV, versiones efectivas, semilla,
  distribución e índices de las particiones y de cada fold. Los índices
  son de base cero respecto al orden del CSV sin encabezado. Las particiones
  se reconstruyen con las mismas funciones deterministas que la evaluación.
- `seleccion.json`: mejor configuración por algoritmo y mejor global según
  F1 macro medio de validación; empate exacto por orden del catálogo.

Los reportes se generan juntos y no incluyen textos del corpus ni predicciones
individuales. El conjunto reservado solo se identifica mediante índices y
conteos; no se usa para ajustar ni evaluar modelos en F03. Las métricas del
artículo deben provenir de una ejecución real, no de las pruebas unitarias.

## Resultados de validación cruzada — 5 de diciembre de 2026

Ejecución local del corpus real, informada por Ángel. Se generaron los cinco
reportes previstos, con 40 registros de métricas por fold y ocho configuraciones.
La suite automatizada reportó 50 pruebas aprobadas en 12.385 s. La prueba final
(80 requisitos) no se evaluó. La línea base del código antes de F03 fue
`3f66d661483a16a8b545b6a909c623a64deb4659`.

| ID | Configuración | Accuracy media (%) | Desv. Accuracy (pp) | F1 macro medio (%) | Desv. F1 (pp) |
|---|---|---:|---:|---:|---:|
| E1 | NB, alpha 0.1 | 79.69 | 3.83 | 73.40 | 5.02 |
| E2 | NB, alpha 0.5 | 79.69 | 3.70 | 71.83 | 6.85 |
| E3 | NB, alpha 1.0 | 76.88 | 3.19 | 65.31 | 7.39 |
| E4 | RF, 50 árboles | 74.06 | 3.22 | 60.84 | 6.81 |
| E5 | RF, 100 árboles | 73.44 | 3.95 | 58.12 | 9.73 |
| E6 | RF, 200 árboles | 74.06 | 3.37 | 59.56 | 8.89 |
| E7 | NB, alpha 1.0, stop words inglés | 77.81 | 3.03 | 66.89 | 8.18 |
| E8 | RF, 100 árboles, profundidad 10 | 64.38 | 4.98 | 40.72 | 9.14 |

Las cifras se redondean únicamente para presentación. Los valores completos
se conservan en `resultados/experimentos/resumen.csv`. Las desviaciones son
poblacionales entre folds, expresadas en puntos porcentuales (pp).

### Interpretación de las variables controladas

- Suavizado (E1–E3): E1 y E2 tienen la misma Accuracy media, pero E1 supera
  a E2 en F1 macro por 1.57 pp y a E3 por 8.09 pp. Un alpha menor obtuvo
  mejores resultados en este corpus; no se infiere que siempre sea óptimo.
- Stop words (E3 frente a E7): eliminar palabras frecuentes en inglés con
  alpha 1.0 incrementó el F1 macro en 1.58 pp y Accuracy en 0.94 pp. La
  desviación de F1 también aumentó (7.39 a 8.18 pp). No se evaluó esta
  transformación con otros valores de alpha.
- Cantidad de árboles (E4–E6): 50 árboles obtuvo el mayor F1 macro de RF;
  200 árboles igualó su Accuracy, pero quedó 1.28 pp por debajo en F1.
  Aumentar el número de árboles no mejoró el criterio principal.
- Profundidad (E5 frente a E8): limitar la profundidad a 10 redujo Accuracy
  en 9.06 pp y F1 macro en 17.40 pp. Es compatible con una capacidad
  insuficiente para este corpus, pero no demuestra subajuste sin comparar
  métricas de ajuste y validación.

### Selección fijada para F04

Por F1 macro medio y el criterio de desempate predefinido, se selecciona E1
(Naive Bayes, alpha 0.1) y E4 (Random Forest, 50 árboles, sin límite explícito
de profundidad). E1 es la mejor configuración global de validación: supera
a E4 en 12.56 pp de F1 macro y 5.63 pp de Accuracy (diferencias calculadas
antes de redondear). No se modifican configuraciones tras estos resultados.

En F04 se ajustarán ambos Pipelines seleccionados sobre los 320 requisitos
de entrenamiento y se medirán sobre los mismos 80 requisitos reservados,
con Accuracy, Precision, Recall, F1 y Support por clase, F1 macro y matrices
de confusión. La evaluación final no servirá para volver a elegir parámetros.

### Alcance y limitaciones

Los resultados son descriptivos de una única validación cruzada estratificada
de cinco folds sobre este corpus. La selección entre ocho configuraciones
puede optimizar las métricas de validación; estas no sustituyen la prueba
independiente. No se afirma significancia estadística ni superioridad general
de un algoritmo. El desbalance, la escasez de ejemplos de escalabilidad,
el idioma inglés y la independencia por proyecto no confirmada limitan la
generalización. Aún no se dispone de métricas finales por categoría.
