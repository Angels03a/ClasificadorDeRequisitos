from dataclasses import dataclass

from clasificador.dataset import validar_dataset
from clasificador.modelos import crear_modelos
from clasificador.texto import validar_requisito


@dataclass(frozen=True)
class Prediccion:
    modelo: str
    categoria: str
    probabilidad: float


class ClasificadorRequisitos:
    def __init__(self, filas: list[tuple[str, str]]) -> None:
        validar_dataset(filas)
        textos, etiquetas = zip(*filas)
        self.modelos = crear_modelos()
        for modelo in self.modelos.values():
            modelo.fit(textos, etiquetas)

    def clasificar(self, texto: str) -> list[Prediccion]:
        validar_requisito(texto)
        resultados = []
        for nombre, modelo in self.modelos.items():
            vectorizador = modelo.named_steps['vectorizador']
            if vectorizador.transform([texto]).nnz == 0:
                raise ValueError('No se reconocieron palabras del vocabulario de entrenamiento.')
            categoria = str(modelo.predict([texto])[0])
            indice = list(modelo.classes_).index(categoria)
            probabilidad = float(modelo.predict_proba([texto])[0][indice])
            resultados.append(Prediccion(nombre, categoria, probabilidad))
        return resultados
