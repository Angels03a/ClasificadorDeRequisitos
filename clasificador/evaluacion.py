from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from clasificador.modelos import crear_configuraciones, crear_modelos
from clasificador.texto import CATEGORIAS
from clasificador.particiones import crear_folds, dividir_dataset


def evaluar_modelos(filas: list[tuple[str, str]],
                    modelos: dict[str, Pipeline] | None = None) -> dict:
    # Evaluacion provisional por validacion cruzada; no se consulta la prueba.
    particiones = dividir_dataset(filas)
    entrenamiento = particiones.entrenamiento
    textos, etiquetas = zip(*entrenamiento)
    folds = crear_folds(entrenamiento)
    resultados = {}
    if modelos is None:
        modelos = crear_modelos()
    for nombre, modelo in modelos.items():
        predicciones = [''] * len(entrenamiento)
        exactitudes, valores_f1 = [], []
        for indices_ajuste, indices_validacion in folds:
            x_ajuste = [textos[i] for i in indices_ajuste]
            y_ajuste = [etiquetas[i] for i in indices_ajuste]
            x_validacion = [textos[i] for i in indices_validacion]
            y_validacion = [etiquetas[i] for i in indices_validacion]
            pipeline = clone(modelo)
            pipeline.fit(x_ajuste, y_ajuste)
            pred_fold = pipeline.predict(x_validacion)
            exactitudes.append(accuracy_score(y_validacion, pred_fold))
            valores_f1.append(f1_score(y_validacion, pred_fold, labels=CATEGORIAS,
                                       average='macro', zero_division=0))
            for indice, prediccion in zip(indices_validacion, pred_fold):
                predicciones[indice] = prediccion
        resultados[nombre] = {
            'exactitud': sum(exactitudes) / len(exactitudes),
            'f1_macro': sum(valores_f1) / len(valores_f1),
            'exactitudes_folds': exactitudes,
            'f1_macro_folds': valores_f1,
            'matriz': confusion_matrix(etiquetas, predicciones, labels=CATEGORIAS),
            'reporte': classification_report(etiquetas, predicciones, labels=CATEGORIAS, zero_division=0),
        }
    return resultados


def evaluar_configuraciones(filas: list[tuple[str, str]]) -> dict:
    # Las ocho configuraciones comparten exactamente los mismos folds.
    return evaluar_modelos(filas, crear_configuraciones())


def guardar_graficas(resultados: dict, carpeta: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    carpeta.mkdir(parents=True, exist_ok=True)
    for nombre, resultado in resultados.items():
        figura, eje = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(resultado['matriz'], display_labels=CATEGORIAS).plot(ax=eje, colorbar=False)
        eje.set(title=f'{nombre} - validación cruzada', xlabel='Predicción', ylabel='Categoría real')
        figura.tight_layout()
        figura.savefig(carpeta / f"matriz_{nombre.lower().replace(' ', '_')}.png", dpi=160)
        plt.close(figura)
    figura, eje = plt.subplots(figsize=(6, 4))
    eje.bar(list(resultados), [r['f1_macro'] for r in resultados.values()])
    eje.set(title='F1 macro medio de validación cruzada', ylabel='F1 macro', ylim=(0, 1))
    figura.tight_layout()
    figura.savefig(carpeta / 'comparacion_f1.png', dpi=160)
    plt.close(figura)
