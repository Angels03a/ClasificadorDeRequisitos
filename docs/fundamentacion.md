# Fundamentación académica y evaluación

## Material consultado

- [10 - Aprendizaje automático](https://drive.google.com/file/d/1Wo1e1Ps35ypC7naoCMFZCIP5L8ythUiz/view), diapositivas 18–20 (aprendizaje supervisado), 28 y 31–33 (Pipeline y fuga de datos).
- [11 - Árboles de decisión](https://drive.google.com/file/d/18aSut8t0Di8xQ448QPSrowEWHRA48-Ox/view), diapositivas 2–6 y 20–27 (árboles, criterios y sobreajuste).
- [13 - Naive Bayes](https://drive.google.com/file/d/1Ll0rrGA_RTLuEOqGkCRo8OUVGMtNseTC/view), diapositivas 19–21 y 23–37: suavizado de Laplace, ejemplo de correo, Bag of Words, implementación con CountVectorizer y MultinomialNB y evaluación.
- [14 - Random Forest](https://drive.google.com/file/d/1z5s2_3wTEyWQLU9gE9V_8kR63KqBQ-qx/view), diapositivas 2–8 y 11: ensamble, Bagging, bootstrap y selección aleatoria de características.
- Apuntes Clase 12: Scikit-learn y Matplotlib.

Se eligió la clasificación de texto del ejemplo de correo y se adaptó a cuatro categorías. No se incorporaron algoritmos ajenos a los materiales. Tkinter y MySQL son decisiones de implementación, no afirmaciones de que fueran enseñados en IA. Las notas y materiales no relacionados directamente con clasificación no se usaron para escoger algoritmos.

## Categorías

- Funcional: comportamiento que el sistema debe ofrecer.
- Seguridad: protección de información, permisos, autenticación, integridad.
- Rendimiento: tiempo de respuesta, uso de recursos, concurrencia o capacidad de procesamiento.
- Usabilidad: facilidad de uso, accesibilidad y comprensión de la interfaz.

Cada requisito inicial tiene una etiqueta predominante. Un requisito que mezcla varias preocupaciones puede resultar ambiguo; este prototipo no es multietiqueta. Conviene dividirlo en requisitos atómicos antes de clasificar.

## Procedimiento

```mermaid
flowchart TD
    A[160 requisitos etiquetados] --> B[División estratificada 80/20]
    B --> C[128 de entrenamiento]
    B --> D[32 de prueba]
    C --> E[Normalización y Bag of Words]
    E --> F[Naive Bayes multinomial]
    E --> G[Random Forest]
    D --> H[Transformar usando vocabulario de entrenamiento]
    H --> I[Predicciones de prueba de ambos modelos]
    F --> I
    G --> I
    I --> J[F1 macro y matrices de confusión]
```

La normalización convierte a minúsculas, sustituye signos de puntuación por espacios y unifica espacios. CountVectorizer tokeniza y cuenta palabras. Se conservan palabras comunes y cifras para no perder términos de negación o magnitudes relevantes. Cada Pipeline aprende el vocabulario solo con entrenamiento, usando la misma división para ambos modelos. Para la demostración interactiva se ajustan modelos nuevos con los 160 ejemplos; eso no altera las métricas de la evaluación separada.

Naive Bayes utiliza las frecuencias por clase y suavizado de Laplace (alfa = 1) para evitar probabilidades nulas. Random Forest utiliza 100 árboles, entrenados con muestras bootstrap y subconjuntos aleatorios de características en sus divisiones. En Scikit-learn, el bosque predice mediante la media de las probabilidades de sus árboles, que es una variante de la combinación de votos explicada en clase.

## Resultados obtenidos

Prueba ejecutada con Python y scikit-learn 1.8.0, semilla 42, 32 ejemplos de prueba (8 por categoría). Matplotlib 3.10.8.

| Modelo | Exactitud | F1 macro |
|---|---:|---:|
| Naive Bayes | 0.7500 | 0.7446 |
| Random Forest | 0.6875 | 0.6780 |

Naive Bayes acertó 24 de 32; Random Forest, 22 de 32. El F1 macro promedia el F1 de las cuatro categorías con igual peso. Las filas de las matrices representan etiquetas reales, las columnas predicciones, en orden funcional, seguridad, rendimiento y usabilidad.

| Modelo / F1 | Funcional | Seguridad | Rendimiento | Usabilidad |
|---|---:|---:|---:|---:|
| Naive Bayes | .75 | .71 | .80 | .71 |
| Random Forest | .67 | .62 | .88 | .55 |

El bosque tuvo dificultades con usabilidad (3/8 aciertos). Naive Bayes fue mejor en este experimento concreto; no se ajustaron parámetros buscando mejorar el resultado sobre prueba. No se debe afirmar superioridad general: la muestra es pequeña y sintética, y el conjunto de prueba es un único corte.

## Arquitectura

```mermaid
flowchart LR
    A[principal.py] --> B[Interfaz]
    A --> C[Evaluación]
    A --> D[Repositorio MySQL]
    B --> E[Servicio de clasificación]
    B -->|Función de guardado inyectada| D
    C --> F[Modelos y vectorización]
    E --> F
    F --> G[Normalización]
    D --> H[(MySQL)]
```

Se usan módulos pequeños y funciones descriptivas. Solo se crean clases cuando hay estado compartido (ventana, modelos entrenados) o para representar una predicción. No se incluyen capas o patrones innecesarios.

## Evidencia y pendientes

- Ocho pruebas automatizadas del núcleo pasaron en el entorno de generación.
- Evaluación real y gráficas incluidas en `resultados/`.
- Pendiente: ejecutar instalación, creación de esquema, importación, interfaz y persistencia con MySQL en Windows. Este entorno no cuenta con el conector MySQL ni servidor configurado.
- Pendiente: revisar las etiquetas iniciales y realizar una prueba con requisitos auténticos que no estén en el CSV.
