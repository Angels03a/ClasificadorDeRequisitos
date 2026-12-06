import csv
from collections import Counter
from pathlib import Path

from clasificador.texto import CATEGORIAS, normalizar_texto, validar_requisito

RUTA_DATASET = Path(__file__).resolve().parents[1] / 'datos' / 'procesados' / 'requisitos.csv'


def leer_dataset(ruta: Path = RUTA_DATASET) -> list[tuple[str, str]]:
    with ruta.open(encoding='utf-8', newline='') as archivo:
        filas = [(fila['texto'], fila['categoria']) for fila in csv.DictReader(archivo)]
    validar_dataset(filas)
    return filas


def validar_dataset(filas: list[tuple[str, str]]) -> None:
    categorias = Counter(categoria for _, categoria in filas)
    if set(categorias) != set(CATEGORIAS) or min(categorias.values()) < 5:
        raise ValueError('Se requieren al menos cinco ejemplos de cada categoría válida.')
    textos = set()
    for texto, _ in filas:
        validar_requisito(texto)
        normalizado = normalizar_texto(texto)
        if normalizado in textos:
            raise ValueError('El dataset contiene requisitos duplicados.')
        textos.add(normalizado)
