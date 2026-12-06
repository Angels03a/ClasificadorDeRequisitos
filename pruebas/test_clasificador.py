import unittest
from collections import Counter

from clasificador.dataset import leer_dataset, validar_dataset
from clasificador.evaluacion import evaluar_modelos
from clasificador.servicio import ClasificadorRequisitos
from clasificador.modelos import crear_modelos
from clasificador.texto import CATEGORIAS, normalizar_texto, validar_requisito


class PruebasClasificador(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.filas = leer_dataset()
        cls.servicio = ClasificadorRequisitos(cls.filas)

    def test_dataset_equilibrado(self):
        self.assertEqual(Counter(categoria for _, categoria in self.filas), dict.fromkeys(CATEGORIAS, 40))

    def test_normalizacion(self):
        self.assertEqual(normalizar_texto(' ¡CIFRADO!  de datos. '), 'cifrado de datos')

    def test_entrada_invalida(self):
        for texto in ('', '   ', '123', 'a' * 1001):
            with self.subTest(texto=texto[:12]), self.assertRaises(ValueError):
                validar_requisito(texto)

    def test_duplicados(self):
        with self.assertRaises(ValueError):
            validar_dataset(self.filas + [self.filas[0]])

    def test_predicciones(self):
        predicciones = self.servicio.clasificar('El acceso deberá requerir autenticación y contraseña.')
        self.assertEqual(len(predicciones), 2)
        for prediccion in predicciones:
            self.assertIn(prediccion.categoria, CATEGORIAS)
            self.assertTrue(0 <= prediccion.probabilidad <= 1)

    def test_vocabulario_desconocido(self):
        with self.assertRaises(ValueError):
            self.servicio.clasificar('zqxv zqwy')

    def test_vocabulario_aprendido_solo_en_entrenamiento(self):
        for modelo in crear_modelos().values():
            modelo.fit(["cifrado datos", "generar reporte"], ["seguridad", "funcional"])
            vectorizador = modelo.named_steps["vectorizador"]
            self.assertEqual(vectorizador.transform(["palabraexclusivaprueba"]).nnz, 0)
            self.assertNotIn("palabraexclusivaprueba", vectorizador.vocabulary_)

    def test_evaluacion(self):
        resultados = evaluar_modelos(self.filas)
        self.assertEqual(len(resultados), 2)
        for resultado in resultados.values():
            self.assertEqual(resultado['matriz'].shape, (4, 4))
            self.assertEqual(resultado['matriz'].sum(), 32)
            self.assertEqual(list(resultado['matriz'].sum(axis=1)), [8] * 4)
            self.assertTrue(0 <= resultado['f1_macro'] <= 1)
