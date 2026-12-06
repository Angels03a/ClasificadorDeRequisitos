"""Punto de entrada F04: E1 y E4, sin seleccionar sobre la prueba."""
from pathlib import Path
from clasificador.dataset import RUTA_DATASET
from clasificador.entrenamiento import RUTA_MODELOS
from clasificador.evaluacion_final import ejecutar_evaluacion_final
from ejecutar_experimentos import DESTINO as EXPERIMENTOS, HUELLA_CSV

DESTINO = Path(__file__).resolve().parent / 'resultados' / 'evaluacion_final'


def main():
    try:
        resumen = ejecutar_evaluacion_final(RUTA_DATASET, EXPERIMENTOS, DESTINO, RUTA_MODELOS, HUELLA_CSV, ('E1', 'E4'))
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
    for r in resumen:
        print(f"{r['id']} {r['algoritmo']}: Accuracy={r['accuracy']:.6f}, F1 macro={r['f1_macro']:.6f}, aciertos={r['aciertos']}/{r['total']}")
    print('Resultados de prueba independiente:', DESTINO)
    print('Modelos entrenados:', RUTA_MODELOS)


if __name__ == '__main__':
    main()
