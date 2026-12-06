import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline

from clasificador.entrenamiento import (ModeloEntrenado, cargar_modelos, entrenar_modelos,
                                        guardar_modelos, seleccionar_configuraciones, seleccionar_mejor)
from clasificador.modelos import CONFIGURACIONES, crear_modelo
from clasificador.particiones import dividir_dataset
from clasificador.servicio import ClasificadorRequisitos
from clasificador.texto import CATEGORIAS


class PruebasEntrenamiento(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        filas = [(f'The system shall {c} item unique{i}x{j}', c)
                 for i, c in enumerate(CATEGORIAS) for j in range(10)]
        cls.particiones = dividir_dataset(filas)
        # Puntuaciones artificiales para comprobar seleccion, no resultados reales.
        cls.resultados = {c.identificador: {'f1_macro': valor}
                          for c, valor in zip(CONFIGURACIONES, (.6, .7, .5, .4, .65, .55, .8, .75))}
        cls.seleccion = seleccionar_configuraciones(cls.resultados)
        cls.modelos = entrenar_modelos(cls.particiones.entrenamiento, cls.seleccion)

    def test_seleccion_por_algoritmo_y_global(self):
        self.assertEqual([c.identificador for c in self.seleccion], ['E7', 'E8'])
        self.assertEqual(seleccionar_mejor(self.resultados).identificador, 'E7')

    def test_empate_determinista(self):
        resultados = {c.identificador: {'f1_macro': .5} for c in reversed(CONFIGURACIONES)}
        self.assertEqual([c.identificador for c in seleccionar_configuraciones(resultados)], ['E1', 'E4'])
        self.assertEqual(seleccionar_mejor(resultados).identificador, 'E1')

    def test_rechaza_resultados_invalidos(self):
        with self.assertRaises(ValueError):
            seleccionar_configuraciones({})
        for valor in (float('nan'), -1, 2):
            resultados = dict(self.resultados, E1={'f1_macro': valor})
            with self.subTest(valor=valor), self.assertRaises(ValueError):
                seleccionar_configuraciones(resultados)

    def test_entrenamiento_excluye_prueba(self):
        ajustes = []
        fit_original = Pipeline.fit

        def fit(modelo, textos, etiquetas, **kwargs):
            ajustes.append(tuple(textos))
            return fit_original(modelo, textos, etiquetas, **kwargs)

        with patch.object(Pipeline, 'fit', fit):
            modelos = entrenar_modelos(self.particiones.entrenamiento, self.seleccion)
        esperados = tuple(t for t, _ in self.particiones.entrenamiento)
        self.assertEqual(ajustes, [esperados, esperados])
        for modelo in modelos:
            vocabulario = modelo.pipeline.named_steps['vectorizador'].vocabulary_
            for texto, _ in self.particiones.prueba:
                self.assertNotIn(texto.split()[-1], vocabulario)

    def test_parametros_seleccionados(self):
        nb, rf = self.modelos
        self.assertEqual(nb.pipeline.named_steps['vectorizador'].stop_words, 'english')
        self.assertEqual(rf.pipeline.named_steps['clasificador'].max_depth, 10)

    def test_prediccion_sin_reentrenamiento_y_probabilidades(self):
        with patch.object(Pipeline, 'fit', side_effect=AssertionError('No debe entrenar')):
            servicio = ClasificadorRequisitos(self.modelos)
            predicciones = servicio.clasificar('The system shall seguridad item')
        self.assertEqual([p.configuracion for p in predicciones], ['E7', 'E8'])
        for prediccion in predicciones:
            probabilidades = dict(prediccion.probabilidades)
            self.assertEqual(tuple(probabilidades), CATEGORIAS)
            self.assertAlmostEqual(sum(probabilidades.values()), 1)
            self.assertEqual(prediccion.probabilidad, probabilidades[prediccion.categoria])
            self.assertTrue(all(0 <= p <= 1 for p in probabilidades.values()))

    def test_rechaza_modelos_no_entrenados(self):
        modelos = tuple(ModeloEntrenado(c, crear_modelo(c)) for c in self.seleccion)
        with self.assertRaises(NotFittedError):
            ClasificadorRequisitos(modelos)

    def test_persistencia_conserva_predicciones(self):
        texto = 'The system shall seguridad item'
        with TemporaryDirectory() as directorio:
            ruta = Path(directorio) / 'modelos.joblib'
            guardar_modelos(self.modelos, ruta)
            cargados = cargar_modelos(ruta)
            self.assertEqual(ClasificadorRequisitos(self.modelos).clasificar(texto),
                             ClasificadorRequisitos(cargados).clasificar(texto))

    def test_rechaza_configuracion_inconsistente(self):
        alterado = ModeloEntrenado(CONFIGURACIONES[0], self.modelos[0].pipeline)
        with self.assertRaises(ValueError):
            ClasificadorRequisitos((alterado, self.modelos[1]))


if __name__ == '__main__':
    unittest.main()
