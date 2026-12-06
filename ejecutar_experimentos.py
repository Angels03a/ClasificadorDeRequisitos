"""Punto de entrada F03, desde el corpus real fijado en la auditoría."""
from pathlib import Path

from clasificador.dataset import RUTA_DATASET
from clasificador.experimentacion import ejecutar_experimentos

RAIZ = Path(__file__).resolve().parent
DESTINO = RAIZ / 'resultados' / 'experimentos'
HUELLA_CSV = '6686010C888B918C268D4E1898C07F1459399D9D0A2736739C862BD4327606A5'


def main() -> None:
    try:
        seleccion = ejecutar_experimentos(RUTA_DATASET, DESTINO, HUELLA_CSV)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(f'Resultados de validacion cruzada: {DESTINO}')
    print('Seleccion por algoritmo:', seleccion['por_algoritmo'])
    print('Mejor configuracion global:', seleccion['mejor_global'])
    print('Prueba final reservada: no evaluada.')


if __name__ == '__main__':
    main()
