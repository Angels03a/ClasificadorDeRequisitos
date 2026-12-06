from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from clasificador.dataset import validar_dataset
from clasificador.modelos import CONFIGURACIONES, Configuracion, crear_modelo
from clasificador.texto import CATEGORIAS

RUTA_MODELOS = Path(__file__).resolve().parents[1] / 'datos' / 'procesados' / 'modelos.joblib'
ALGORITMOS = tuple(dict.fromkeys(c.algoritmo for c in CONFIGURACIONES))


@dataclass(frozen=True)
class ModeloEntrenado:
    configuracion: Configuracion
    pipeline: Pipeline


def seleccionar_configuraciones(resultados: dict) -> tuple[Configuracion, ...]:
    # Se reciben exclusivamente resultados de validacion cruzada.
    if set(resultados) != {c.identificador for c in CONFIGURACIONES}:
        raise ValueError('Se requieren los resultados de las ocho configuraciones.')
    for resultado in resultados.values():
        f1 = resultado['f1_macro']
        if not isfinite(f1) or not 0 <= f1 <= 1:
            raise ValueError('F1 macro de validacion invalido.')
    # En empate exacto se conserva la primera configuracion del catalogo.
    return tuple(max((c for c in CONFIGURACIONES if c.algoritmo == algoritmo),
                     key=lambda c: resultados[c.identificador]['f1_macro'])
                 for algoritmo in ALGORITMOS)


def seleccionar_mejor(resultados: dict) -> Configuracion:
    seleccion = seleccionar_configuraciones(resultados)
    return max((c for c in CONFIGURACIONES if c in seleccion),
               key=lambda c: resultados[c.identificador]['f1_macro'])


def validar_seleccion(seleccion: tuple[Configuracion, ...]) -> None:
    if (tuple(c.algoritmo for c in seleccion) != ALGORITMOS
            or any(c not in CONFIGURACIONES for c in seleccion)):
        raise ValueError('Se requiere una configuracion del catalogo por algoritmo, en orden.')


def entrenar_modelos(entrenamiento: tuple[tuple[str, str], ...],
                     seleccion: tuple[Configuracion, ...]) -> tuple[ModeloEntrenado, ...]:
    # El llamador entrega solo la particion de entrenamiento, nunca el hold-out.
    validar_seleccion(seleccion)
    validar_dataset(list(entrenamiento))
    textos, etiquetas = zip(*entrenamiento)
    modelos = []
    for configuracion in seleccion:
        pipeline = crear_modelo(configuracion)
        pipeline.fit(textos, etiquetas)
        modelos.append(ModeloEntrenado(configuracion, pipeline))
    return tuple(modelos)


def validar_modelos(modelos: tuple[ModeloEntrenado, ...]) -> None:
    validar_seleccion(tuple(m.configuracion for m in modelos))
    for modelo in modelos:
        pipeline = modelo.pipeline
        check_is_fitted(pipeline.named_steps['vectorizador'])
        check_is_fitted(pipeline.named_steps['clasificador'])
        if set(pipeline.classes_) != set(CATEGORIAS):
            raise ValueError('El modelo no reconoce las cinco categorias.')
        esperado = crear_modelo(modelo.configuracion)
        if (type(pipeline.named_steps['clasificador']) is not type(esperado.named_steps['clasificador'])
                or pipeline.named_steps['clasificador'].get_params() != esperado.named_steps['clasificador'].get_params()
                or pipeline.named_steps['vectorizador'].get_params() != esperado.named_steps['vectorizador'].get_params()):
            raise ValueError('El Pipeline no coincide con su configuracion declarada.')


def guardar_modelos(modelos: tuple[ModeloEntrenado, ...], ruta: Path = RUTA_MODELOS) -> None:
    validar_modelos(modelos)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelos, ruta)


def cargar_modelos(ruta: Path = RUTA_MODELOS) -> tuple[ModeloEntrenado, ...]:
    # Joblib solo debe cargar artefactos locales generados por nuestro proyecto.
    modelos = joblib.load(ruta)
    validar_modelos(modelos)
    return modelos
