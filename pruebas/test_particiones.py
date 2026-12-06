import unittest
from collections import Counter
from unittest.mock import patch

from clasificador.evaluacion import evaluar_modelos
from clasificador.modelos import crear_modelos
from clasificador.particiones import NUM_FOLDS, crear_folds, dividir_dataset
from clasificador.texto import CATEGORIAS


class PruebasParticiones(unittest.TestCase):
    def setUp(self):
        # Corpus artificial de 400 registros con la distribucion de F01.
        cantidades = (208, 55, 53, 63, 21)
        self.filas = [(f'The system shall {categoria} token{j} unique{i}x{j}', categoria)
                      for i, (categoria, cantidad) in enumerate(zip(CATEGORIAS, cantidades))
                      for j in range(cantidad)]

    def test_particion_estratificada_y_disjunta(self):
        p = dividir_dataset(self.filas)
        self.assertEqual((len(p.entrenamiento), len(p.prueba)), (320, 80))
        self.assertFalse(set(p.entrenamiento) & set(p.prueba))
        self.assertEqual(set(p.entrenamiento) | set(p.prueba), set(self.filas))
        total = Counter(c for _, c in self.filas)
        prueba = Counter(c for _, c in p.prueba)
        self.assertEqual(set(prueba), set(CATEGORIAS))
        for categoria in CATEGORIAS:
            self.assertLessEqual(abs(prueba[categoria] - total[categoria] * 0.2), 1)

    def test_particion_reproducible(self):
        self.assertEqual(dividir_dataset(self.filas), dividir_dataset(self.filas))

    def test_rechaza_entrenamiento_insuficiente_para_cinco_folds(self):
        filas = [(f'The system shall {c} item {j}', c)
                 for c in CATEGORIAS for j in range(5)]
        with self.assertRaises(ValueError):
            dividir_dataset(filas)

    def test_folds_estratificados_y_cobertura(self):
        entrenamiento = dividir_dataset(self.filas).entrenamiento
        folds = crear_folds(entrenamiento)
        self.assertEqual(len(folds), NUM_FOLDS)
        universo = set(range(len(entrenamiento)))
        cobertura = Counter()
        for ajuste, validacion in folds:
            self.assertFalse(set(ajuste) & set(validacion))
            self.assertEqual(set(ajuste) | set(validacion), universo)
            for indices in (ajuste, validacion):
                self.assertEqual({entrenamiento[i][1] for i in indices}, set(CATEGORIAS))
            cobertura.update(validacion)
        self.assertEqual(cobertura, dict.fromkeys(universo, 1))

    def test_folds_reproducibles(self):
        entrenamiento = dividir_dataset(self.filas).entrenamiento
        primero = crear_folds(entrenamiento)
        segundo = crear_folds(entrenamiento)
        self.assertEqual([(a.tolist(), b.tolist()) for a, b in primero],
                         [(a.tolist(), b.tolist()) for a, b in segundo])

    def test_vocabulario_excluye_validacion_y_prueba(self):
        p = dividir_dataset(self.filas)
        ajuste, validacion = crear_folds(p.entrenamiento)[0]
        textos, categorias = zip(*(p.entrenamiento[i] for i in ajuste))
        texto_validacion = p.entrenamiento[validacion[0]][0]
        texto_prueba = p.prueba[0][0]
        for modelo in crear_modelos().values():
            modelo.fit(textos, categorias)
            vocabulario = modelo.named_steps['vectorizador'].vocabulary_
            for texto in (texto_validacion, texto_prueba):
                self.assertNotIn(texto.split()[-1], vocabulario)

    def test_evaluacion_no_ajusta_ni_predice_con_prueba(self):
        from sklearn.pipeline import Pipeline
        p = dividir_dataset(self.filas)
        textos_prueba = {t for t, _ in p.prueba}
        ajustes, predicciones = [], []
        fit_original, predict_original = Pipeline.fit, Pipeline.predict

        def fit(modelo, textos, etiquetas, **kwargs):
            ajustes.append(set(textos))
            return fit_original(modelo, textos, etiquetas, **kwargs)

        def predict(modelo, textos, **kwargs):
            predicciones.append(set(textos))
            return predict_original(modelo, textos, **kwargs)

        with patch.object(Pipeline, 'fit', fit), patch.object(Pipeline, 'predict', predict):
            resultados = evaluar_modelos(self.filas)
        self.assertEqual(len(ajustes), 2 * NUM_FOLDS)
        self.assertEqual(len(predicciones), len(ajustes))
        for ajuste, validacion in zip(ajustes, predicciones):
            self.assertFalse(ajuste & validacion)
            self.assertFalse((ajuste | validacion) & textos_prueba)
        for resultado in resultados.values():
            self.assertEqual(resultado['matriz'].sum(), 320)


if __name__ == '__main__':
    unittest.main()
