import unittest
from unittest.mock import patch

from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from clasificador.evaluacion import evaluar_configuraciones
from clasificador.modelos import (CONFIGURACIONES, SEMILLA, Configuracion,
                                  crear_configuraciones, crear_modelo, crear_modelos)
from clasificador.particiones import NUM_FOLDS, dividir_dataset
from clasificador.texto import CATEGORIAS


class PruebasModelos(unittest.TestCase):
    def test_catalogo_completo(self):
        self.assertEqual([c.identificador for c in CONFIGURACIONES],
                         [f'E{i}' for i in range(1, 9)])
        self.assertEqual(list(crear_configuraciones()), [f'E{i}' for i in range(1, 9)])

    def test_parametros_naive_bayes(self):
        modelos = crear_configuraciones()
        for identificador, alpha in [('E1', 0.1), ('E2', 0.5), ('E3', 1.0), ('E7', 1.0)]:
            modelo = modelos[identificador].named_steps['clasificador']
            self.assertIsInstance(modelo, MultinomialNB)
            self.assertEqual(modelo.alpha, alpha)

    def test_parametros_random_forest(self):
        modelos = crear_configuraciones()
        for identificador, arboles, profundidad in [
            ('E4', 50, None), ('E5', 100, None), ('E6', 200, None), ('E8', 100, 10)
        ]:
            modelo = modelos[identificador].named_steps['clasificador']
            self.assertIsInstance(modelo, RandomForestClassifier)
            self.assertEqual((modelo.n_estimators, modelo.max_depth, modelo.random_state),
                             (arboles, profundidad, SEMILLA))

    def test_stop_words_variable_controlada(self):
        modelos = crear_configuraciones()
        for identificador, modelo in modelos.items():
            self.assertEqual(modelo.named_steps['vectorizador'].stop_words,
                             'english' if identificador == 'E7' else None)
        for identificador in ('E3', 'E7'):
            modelos[identificador].fit(['the secure password', 'the reports'], ['SE', 'F'])
        self.assertIn('the', modelos['E3'].named_steps['vectorizador'].vocabulary_)
        self.assertNotIn('the', modelos['E7'].named_steps['vectorizador'].vocabulary_)

    def test_pipelines_independientes(self):
        modelos = crear_configuraciones()
        modelos['E1'].fit(['encrypt password', 'generate report'], ['SE', 'F'])
        self.assertFalse(hasattr(modelos['E2'].named_steps['vectorizador'], 'vocabulary_'))
        self.assertFalse(hasattr(crear_configuraciones()['E1'].named_steps['vectorizador'],
                                 'vocabulary_'))

    def test_modelos_base_compatibles(self):
        modelos = crear_modelos()
        self.assertEqual(list(modelos), ['Naive Bayes', 'Random Forest'])
        self.assertEqual(modelos['Naive Bayes'].named_steps['clasificador'].alpha, 1.0)
        self.assertEqual(modelos['Random Forest'].named_steps['clasificador'].n_estimators, 100)

    def test_algoritmo_desconocido(self):
        with self.assertRaises(ValueError):
            crear_modelo(Configuracion('X', 'Desconocido', ()))

    def test_configuraciones_comparten_folds_sin_prueba(self):
        filas = [(f'The system shall {c} item unique{i}x{j}', c)
                 for i, c in enumerate(CATEGORIAS) for j in range(10)]
        particiones = dividir_dataset(filas)
        reservados = {t for t, _ in particiones.prueba}
        ajustes, validaciones = [], []
        fit_original, predict_original = Pipeline.fit, Pipeline.predict

        def fit(modelo, textos, etiquetas, **kwargs):
            ajustes.append(tuple(textos))
            return fit_original(modelo, textos, etiquetas, **kwargs)

        def predict(modelo, textos, **kwargs):
            validaciones.append(tuple(textos))
            return predict_original(modelo, textos, **kwargs)

        with patch.object(Pipeline, 'fit', fit), patch.object(Pipeline, 'predict', predict):
            resultados = evaluar_configuraciones(filas)
        self.assertEqual(list(resultados), [f'E{i}' for i in range(1, 9)])
        self.assertEqual(len(ajustes), 8 * NUM_FOLDS)
        self.assertEqual(len(validaciones), len(ajustes))
        for i, (ajuste, validacion) in enumerate(zip(ajustes, validaciones)):
            self.assertEqual(ajuste, ajustes[i % NUM_FOLDS])
            self.assertEqual(validacion, validaciones[i % NUM_FOLDS])
            self.assertFalse(set(ajuste) & set(validacion))
            self.assertFalse((set(ajuste) | set(validacion)) & reservados)
        for resultado in resultados.values():
            self.assertEqual(len(resultado['f1_macro_folds']), NUM_FOLDS)
            self.assertEqual(len(resultado['exactitudes_folds']), NUM_FOLDS)
            self.assertAlmostEqual(resultado['f1_macro'], sum(resultado['f1_macro_folds']) / NUM_FOLDS)
            self.assertEqual(resultado['matriz'].sum(), len(particiones.entrenamiento))


if __name__ == '__main__':
    unittest.main()
