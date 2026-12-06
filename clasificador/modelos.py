from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from clasificador.texto import normalizar_texto

SEMILLA = 42


def crear_modelos() -> dict[str, Pipeline]:
    algoritmos = {
        'Naive Bayes': MultinomialNB(alpha=1.0),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=SEMILLA),
    }
    return {
        nombre: Pipeline([
            ('vectorizador', CountVectorizer(preprocessor=normalizar_texto)),
            ('clasificador', algoritmo),
        ])
        for nombre, algoritmo in algoritmos.items()
    }
