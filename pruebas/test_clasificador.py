import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter

from clasificador.dataset import RUTA_DATASET, leer_dataset, validar_dataset
from clasificador.evaluacion import evaluar_modelos
from clasificador.servicio import ClasificadorRequisitos
from clasificador.modelos import CONFIGURACIONES, crear_modelos
from clasificador.entrenamiento import entrenar_modelos
from clasificador.particiones import dividir_dataset
from clasificador.texto import CATEGORIAS, MAPA_CATEGORIAS, normalizar_texto, validar_requisito


class PruebasClasificador(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Datos de prueba artificiales: nunca usar el corpus experimental aquí.
        ejemplos = (
            ('funcional', 'generate reports', 10),
            ('seguridad', 'encrypt password', 8),
            ('rendimiento', 'response latency', 7),
            ('usabilidad', 'accessible interface', 6),
            ('escalabilidad', 'concurrent users', 5),
        )
        cls.filas = [(f'The system shall {texto} for case {i}.', categoria)
                     for categoria, texto, cantidad in ejemplos
                     for i in range(cantidad)]
        seleccion = tuple(c for c in CONFIGURACIONES if c.identificador in ('E3', 'E5'))
        cls.servicio = ClasificadorRequisitos(entrenar_modelos(tuple(cls.filas), seleccion))

    def test_dataset_desbalanceado_valido(self):
        validar_dataset(self.filas)
        self.assertEqual(Counter(categoria for _, categoria in self.filas), {
            'funcional': 10, 'seguridad': 8, 'rendimiento': 7,
            'usabilidad': 6, 'escalabilidad': 5,
        })

    def test_categorias_oficiales(self):
        self.assertEqual(MAPA_CATEGORIAS, {
            'F': 'funcional', 'SE': 'seguridad', 'PE': 'rendimiento',
            'US': 'usabilidad', 'SC': 'escalabilidad',
        })
        self.assertEqual(CATEGORIAS, tuple(MAPA_CATEGORIAS.values()))

    def test_ruta_dataset_procesado(self):
        self.assertEqual(RUTA_DATASET.parts[-3:],
                         ('datos', 'procesados', 'requisitos.csv'))

    def test_lectura_csv(self):
        with TemporaryDirectory() as directorio:
            ruta = Path(directorio) / 'requisitos.csv'
            with ruta.open('w', encoding='utf-8', newline='') as archivo:
                escritor = csv.writer(archivo)
                escritor.writerow(['texto', 'categoria'])
                escritor.writerows(self.filas)
            self.assertEqual(leer_dataset(ruta), self.filas)

    def test_rechaza_categoria_faltante(self):
        filas = [(texto, categoria) for texto, categoria in self.filas
                 if categoria != 'escalabilidad']
        with self.assertRaises(ValueError):
            validar_dataset(filas)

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
        predicciones = self.servicio.clasificar('The system shall encrypt password.')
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
        filas = self.filas + [(f'Additional example {categoria} {i}', categoria)
                              for categoria in CATEGORIAS for i in range(5)]
        resultados = evaluar_modelos(filas)
        entrenamiento = dividir_dataset(filas).entrenamiento
        self.assertEqual(len(resultados), 2)
        for resultado in resultados.values():
            self.assertEqual(resultado['matriz'].shape, (5, 5))
            self.assertEqual(resultado['matriz'].sum(), len(entrenamiento))
            self.assertTrue(all(resultado['matriz'].sum(axis=1) > 0))
            self.assertTrue(0 <= resultado['f1_macro'] <= 1)
