# Auditoría y preparación del dataset

## Procedencia

Software Requirements Dataset, publicado en Kaggle:

https://www.kaggle.com/datasets/iamsouvik/software-requirements-dataset

La licencia de redistribución no se encuentra confirmada.
Los archivos originales y procesados se mantienen fuera de Git.

## Características originales

- Formato: ETIQUETA:Texto del requisito.
- Codificación: UTF-8.
- Idioma observado: inglés.
- nfr.txt: 556 registros.
- test.txt: 70 registros.
- Categorías originales: 12.
- Registros inválidos: 0.
- Líneas vacías: 0.
- Solapamientos normalizados entre archivos: 0.

## Alcance de la clasificación

Se seleccionaron cinco categorías:

- F: funcional.
- SE: seguridad.
- PE: rendimiento.
- US: usabilidad.
- SC: escalabilidad.

La clasificación multiclase está permitida por la
sección 4 de las especificaciones del proyecto.

## Preparación

1. Lectura de los registros originales.
2. Separación por el primer carácter de dos puntos.
3. Normalización para detectar duplicados.
4. Eliminación de grupos con etiquetas contradictorias.
5. Eliminación de duplicados con la misma etiqueta.
6. Selección de las cinco categorías.
7. Conversión de las etiquetas a nombres en español.
8. Exportación a CSV conservando el texto original.

## Resultados

| Indicador | Cantidad |
|---|---:|
| Registros originales de nfr.txt | 556 |
| Duplicados eliminados | 2 |
| Registros contradictorios eliminados | 2 |
| Registros fuera del alcance | 152 |
| Registros finales | 400 |

## Distribución final

| Categoría | Cantidad | Porcentaje |
|---|---:|---:|
| Funcional | 208 | 52.00% |
| Seguridad | 55 | 13.75% |
| Rendimiento | 53 | 13.25% |
| Usabilidad | 63 | 15.75% |
| Escalabilidad | 21 | 5.25% |
| Total | 400 | 100.00% |

## Protocolo experimental

- Clasificadores: Multinomial Naive Bayes y Random Forest.
- Representación: Bag of Words.
- Partición estratificada: 80% entrenamiento y 20% prueba.
- Validación cruzada estratificada de cinco folds.
- Semilla aleatoria: 42.
- Selección de configuraciones mediante F1 macro.
- Vocabulario ajustado exclusivamente con entrenamiento.
- Sin balanceo artificial en los experimentos iniciales.
- Conjunto de prueba reservado para la evaluación final.

El archivo test.txt se reserva como conjunto complementario.
Contiene 59 registros pertenecientes al alcance seleccionado,
pero no incluye rendimiento ni escalabilidad.

## Limitaciones

- Existe desbalance entre las categorías.
- Escalabilidad dispone de únicamente 21 registros.
- No se ha confirmado la procedencia independiente de test.txt.
- No se dispone de identificadores de proyecto en el formato observado.
- El modelo se entrenará con requisitos en inglés.
- Los textos sintéticos anteriores no forman parte de los
  experimentos definitivos.

## Reproducibilidad

Desde la raíz del proyecto, con las dependencias instaladas:

    python auditar_dataset.py
    python preparar_dataset.py
    python -m unittest discover -s pruebas -v

El dataset limpio se genera en datos/procesados/requisitos.csv.

Las versiones del entorno local se registran en
requirements-lock.txt.

## Huellas SHA-256

- nfr.txt: 3D4AFC188AB4F9E935BBD4825C8DEEFF5D9659D06552E8AC6FD4B2689D55D26C
- test.txt: 801F4B7738F6A87B99BF21CC4BA6588D5A17B2161E0431D4C9333424298DD7CD
