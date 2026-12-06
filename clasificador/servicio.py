from dataclasses import dataclass

from clasificador.entrenamiento import ModeloEntrenado, validar_modelos
from clasificador.texto import CATEGORIAS, validar_requisito


@dataclass(frozen=True)
class Prediccion:
    modelo: str
    categoria: str
    probabilidad: float
    configuracion: str
    probabilidades: tuple[tuple[str, float], ...]


class ClasificadorRequisitos:
    def __init__(self, modelos: tuple[ModeloEntrenado, ...]) -> None:
        validar_modelos(modelos)
        self.modelos = modelos

    def clasificar(self, texto: str) -> list[Prediccion]:
        validar_requisito(texto)
        resultados = []
        for modelo in self.modelos:
            pipeline = modelo.pipeline
            vectorizador = pipeline.named_steps['vectorizador']
            if vectorizador.transform([texto]).nnz == 0:
                raise ValueError('No se reconocieron palabras del vocabulario de entrenamiento '
                                 f'({modelo.configuracion.identificador}).')
            categoria = str(pipeline.predict([texto])[0])
            probabilidades = dict(zip(pipeline.classes_, pipeline.predict_proba([texto])[0]))
            resultados.append(Prediccion(
                modelo.configuracion.algoritmo, categoria, float(probabilidades[categoria]),
                modelo.configuracion.identificador,
                tuple((c, float(probabilidades[c])) for c in CATEGORIAS),
            ))
        return resultados
