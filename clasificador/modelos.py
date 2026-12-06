from dataclasses import dataclass

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from clasificador.texto import normalizar_texto

SEMILLA = 42


@dataclass(frozen=True)
class Configuracion:
    identificador: str
    algoritmo: str
    parametros: tuple[tuple[str, int | float | str | None], ...]
    stop_words: str | None = None


# Configuraciones fijadas antes de consultar los resultados experimentales.
CONFIGURACIONES = (
    Configuracion('E1', 'Naive Bayes', (('alpha', 0.1),)),
    Configuracion('E2', 'Naive Bayes', (('alpha', 0.5),)),
    Configuracion('E3', 'Naive Bayes', (('alpha', 1.0),)),
    Configuracion('E4', 'Random Forest', (('n_estimators', 50), ('max_depth', None))),
    Configuracion('E5', 'Random Forest', (('n_estimators', 100), ('max_depth', None))),
    Configuracion('E6', 'Random Forest', (('n_estimators', 200), ('max_depth', None))),
    Configuracion('E7', 'Naive Bayes', (('alpha', 1.0),), stop_words='english'),
    Configuracion('E8', 'Random Forest', (('n_estimators', 100), ('max_depth', 10))),
)


def crear_modelo(configuracion: Configuracion) -> Pipeline:
    parametros = dict(configuracion.parametros)
    if configuracion.algoritmo == 'Naive Bayes':
        algoritmo = MultinomialNB(**parametros)
    elif configuracion.algoritmo == 'Random Forest':
        algoritmo = RandomForestClassifier(random_state=SEMILLA, **parametros)
    else:
        raise ValueError(f'Algoritmo desconocido: {configuracion.algoritmo}')
    return Pipeline([
        ('vectorizador', CountVectorizer(
            preprocessor=normalizar_texto, stop_words=configuracion.stop_words,
        )),
        ('clasificador', algoritmo),
    ])


def crear_configuraciones() -> dict[str, Pipeline]:
    return {c.identificador: crear_modelo(c) for c in CONFIGURACIONES}


def crear_modelos() -> dict[str, Pipeline]:
    # Compatibilidad con la evaluacion provisional y el servicio anterior.
    # Estos modelos base no representan una seleccion experimental.
    return {c.algoritmo: crear_modelo(c) for c in CONFIGURACIONES
            if c.identificador in ('E3', 'E5')}
