from collections import Counter
from dataclasses import dataclass

from sklearn.model_selection import StratifiedKFold, train_test_split

from clasificador.dataset import validar_dataset
from clasificador.modelos import SEMILLA
from clasificador.texto import CATEGORIAS

PROPORCION_PRUEBA = 0.2
NUM_FOLDS = 5


@dataclass(frozen=True)
class Particiones:
    entrenamiento: tuple[tuple[str, str], ...]
    prueba: tuple[tuple[str, str], ...]


def dividir_dataset(filas: list[tuple[str, str]]) -> Particiones:
    validar_dataset(filas)
    entrenamiento, prueba = train_test_split(
        filas, test_size=PROPORCION_PRUEBA, random_state=SEMILLA,
        stratify=[categoria for _, categoria in filas],
    )
    distribucion = Counter(categoria for _, categoria in entrenamiento)
    if any(distribucion[categoria] < NUM_FOLDS for categoria in CATEGORIAS):
        raise ValueError('Se requieren al menos cinco ejemplos de cada categoria en entrenamiento.')
    if {categoria for _, categoria in prueba} != set(CATEGORIAS):
        raise ValueError('El conjunto de prueba debe contener las cinco categorias.')
    return Particiones(tuple(entrenamiento), tuple(prueba))


def crear_folds(entrenamiento: tuple[tuple[str, str], ...]) -> list[tuple]:
    # Los indices son relativos exclusivamente al conjunto de entrenamiento.
    validar_dataset(list(entrenamiento))
    textos, etiquetas = zip(*entrenamiento)
    validador = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEMILLA)
    return list(validador.split(textos, etiquetas))
