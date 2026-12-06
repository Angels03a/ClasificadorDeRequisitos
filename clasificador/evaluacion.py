from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from clasificador.modelos import SEMILLA, crear_modelos
from clasificador.texto import CATEGORIAS
from clasificador.dataset import validar_dataset


def evaluar_modelos(filas: list[tuple[str, str]]) -> dict:
    validar_dataset(filas)
    textos, etiquetas = zip(*filas)
    x_entrenamiento, x_prueba, y_entrenamiento, y_prueba = train_test_split(
        textos, etiquetas, test_size=0.2, random_state=SEMILLA, stratify=etiquetas
    )
    resultados = {}
    for nombre, modelo in crear_modelos().items():
        modelo.fit(x_entrenamiento, y_entrenamiento)
        predicciones = modelo.predict(x_prueba)
        resultados[nombre] = {
            'exactitud': accuracy_score(y_prueba, predicciones),
            'f1_macro': f1_score(y_prueba, predicciones, labels=CATEGORIAS, average='macro', zero_division=0),
            'matriz': confusion_matrix(y_prueba, predicciones, labels=CATEGORIAS),
            'reporte': classification_report(y_prueba, predicciones, labels=CATEGORIAS, zero_division=0),
        }
    return resultados


def guardar_graficas(resultados: dict, carpeta: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    carpeta.mkdir(parents=True, exist_ok=True)
    for nombre, resultado in resultados.items():
        figura, eje = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(resultado['matriz'], display_labels=CATEGORIAS).plot(ax=eje, colorbar=False)
        eje.set(title=nombre, xlabel='Predicción', ylabel='Categoría real')
        figura.tight_layout()
        figura.savefig(carpeta / f"matriz_{nombre.lower().replace(' ', '_')}.png", dpi=160)
        plt.close(figura)
    figura, eje = plt.subplots(figsize=(6, 4))
    eje.bar(list(resultados), [r['f1_macro'] for r in resultados.values()])
    eje.set(title='Comparación de F1 macro', ylabel='F1 macro', ylim=(0, 1))
    figura.tight_layout()
    figura.savefig(carpeta / 'comparacion_f1.png', dpi=160)
    plt.close(figura)
