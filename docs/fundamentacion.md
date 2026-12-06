# Fundamentación académica y evaluación

## Material consultado

- [10 - Aprendizaje automático](https://drive.google.com/file/d/1Wo1e1Ps35ypC7naoCMFZCIP5L8ythUiz/view), diapositivas 18–20 (aprendizaje supervisado), 28 y 31–33 (Pipeline y fuga de datos).
- [11 - Árboles de decisión](https://drive.google.com/file/d/18aSut8t0Di8xQ448QPSrowEWHRA48-Ox/view), diapositivas 2–6 y 20–27 (árboles, criterios y sobreajuste).
- [13 - Naive Bayes](https://drive.google.com/file/d/1Ll0rrGA_RTLuEOqGkCRo8OUVGMtNseTC/view), diapositivas 19–21 y 23–37: suavizado de Laplace, ejemplo de correo, Bag of Words, implementación con CountVectorizer y MultinomialNB y evaluación.
- [14 - Random Forest](https://drive.google.com/file/d/1z5s2_3wTEyWQLU9gE9V_8kR63KqBQ-qx/view), diapositivas 2–8 y 11: ensamble, Bagging, bootstrap y selección aleatoria de características.
- Apuntes Clase 12: Scikit-learn y Matplotlib.

Se reutilizan conceptos del curso para clasificación supervisada de texto.
Tkinter y MySQL son decisiones de implementación, no técnicas de IA.

## Dataset y categorías

Se utiliza el Software Requirements Dataset de Kaggle. La auditoría y
preparación están documentadas en `auditoria_dataset.md`. Se conservan 400
requisitos en inglés, con una etiqueta por registro:

| Categoría | Registros |
|---|---:|
| Funcional | 208 |
| Seguridad | 55 |
| Rendimiento | 53 |
| Usabilidad | 63 |
| Escalabilidad | 21 |

El modelo es multiclase, no multietiqueta. Los requisitos con varias
preocupaciones pueden ser ambiguos. Los ejemplos artificiales se conservan
solo como antecedentes o fixtures de pruebas, no para los experimentos.

## Procedimiento experimental

```mermaid
flowchart TD
    A[400 requisitos preparados] --> B[División estratificada 80/20]
    B --> C[320 de entrenamiento]
    B --> D[80 de prueba reservada]
    C --> E[5 folds estratificados de 256/64]
    E --> F[Normalización y Bag of Words dentro de cada Pipeline]
    F --> G[8 configuraciones: Naive Bayes y Random Forest]
    G --> H[Selección por F1 macro medio de validación]
    H --> I[Reentrenar las mejores configuraciones con 320 registros]
    I --> J[Evaluación final independiente en F04]
    D --> J
    J --> K[Persistir modelos seleccionados para el prototipo]
```

Se fija la semilla 42 en la partición, la validación cruzada y Random Forest.
La normalización convierte a minúsculas, sustituye puntuación por espacios
(conservando los caracteres de palabra de la expresión regular) y unifica
espacios. CountVectorizer tokeniza y cuenta palabras. No se ajusta el
vocabulario antes de dividir ni se aplica balanceo artificial inicial.
Cada configuración utiliza los mismos folds y aprende solo con sus datos
de ajuste. Los 80 ejemplos de prueba se mantienen fuera de la selección.

### Configuraciones predefinidas

| ID | Algoritmo | Parámetros variables | Stop words |
|---|---|---|---|
| E1 | Naive Bayes | alpha=0.1 | No |
| E2 | Naive Bayes | alpha=0.5 | No |
| E3 | Naive Bayes | alpha=1.0 | No |
| E4 | Random Forest | 50 árboles, sin límite explícito | No |
| E5 | Random Forest | 100 árboles, sin límite explícito | No |
| E6 | Random Forest | 200 árboles, sin límite explícito | No |
| E7 | Naive Bayes | alpha=1.0 | Inglés |
| E8 | Random Forest | 100 árboles, profundidad máxima 10 | No |

Se estudian alpha (E1–E3), número de árboles (E4–E6), stop words
(E3/E7) y profundidad (E5/E8). Naive Bayes multinomial utiliza frecuencias
por clase y suavizado; Random Forest combina árboles y usa muestras
bootstrap y subconjuntos de características. Se conservan los demás
parámetros de las bibliotecas instaladas, registrados en el entorno fijado.

Se selecciona la mejor configuración por algoritmo y se identifica la mejor
global mediante F1 macro medio de validación. En caso de empate exacto se
conserva la primera configuración del catálogo. Los dos Pipelines seleccionados
se ajustan con los 320 registros de entrenamiento y se evalúan con los 80
reservados en F04; la prueba final no interviene en la selección.

## Métricas y resultados

F03 reportará los valores por fold, media y dispersión de Accuracy y F1 macro.
F04 reportará Accuracy, Precision, Recall, F1 y Support por clase, F1 macro y
matrices de confusión. Las filas son etiquetas reales y las columnas predicciones,
en el orden de `CATEGORIAS`. Las métricas definitivas todavía no se han generado.
Los resultados del prototipo sintético anterior no deben citarse como resultados
experimentales del dataset real.

## Arquitectura

```mermaid
flowchart LR
    A[principal.py] --> B[Dataset y particiones]
    A --> C[Evaluación provisional]
    C --> D[Pipelines y catálogo]
    E[Entrenamiento y selección] --> D
    E --> F[Artefacto Joblib]
    A --> G[Interfaz futura]
    F --> G
    G --> H[Servicio de clasificación]
    G --> I[Repositorio MySQL pendiente]
    I --> J[(MySQL)]
```

La selección, entrenamiento, inferencia y persistencia se mantienen separadas.
La interfaz carga modelos ya entrenados. No se ajustan nuevos modelos al
abrirla. La integración MySQL todavía no está validada; no usar su esquema
anterior de cuatro clases con el dataset real.

## Limitaciones y pendientes

- Desbalance, especialmente escalabilidad (21 registros, cuatro en prueba).
- El corpus está en inglés; las etiquetas se muestran en español.
- No se dispone de identificadores de proyecto para efectuar una división por proyecto.
- `test.txt` se reserva como conjunto complementario; su independencia no está confirmada y no contiene todas las clases seleccionadas.
- La licencia de redistribución del corpus no está confirmada.
- F03 y F04 deben producir las métricas reales y los artefactos reproducibles.
- F05 debe adaptar el esquema SQL a cinco categorías y comprobar la interfaz y persistencia con MySQL.
