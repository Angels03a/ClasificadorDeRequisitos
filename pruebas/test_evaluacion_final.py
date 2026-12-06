import csv
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from clasificador.dataset import leer_dataset
from clasificador.entrenamiento import cargar_modelos, entrenar_modelos
from clasificador.evaluacion_final import ejecutar_evaluacion_final
from clasificador.experimentacion import ejecutar_experimentos, sha256
from clasificador.particiones import dividir_dataset
from clasificador.texto import CATEGORIAS


class PruebasEvaluacionFinal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporal = TemporaryDirectory()
        cls.addClassCleanup(temporal.cleanup)
        cls.base = Path(temporal.name)
        cls.dataset_base = cls.base / 'requisitos.csv'
        with cls.dataset_base.open('w', encoding='utf-8', newline='') as archivo:
            escritor = csv.writer(archivo)
            escritor.writerow(['texto', 'categoria'])
            escritor.writerows((f'The system shall {c} unique{i}x{j}', c)
                               for i, c in enumerate(CATEGORIAS) for j in range(10))
        cls.huella = sha256(cls.dataset_base)
        cls.exp_base = cls.base / 'experimentos'
        ejecutar_experimentos(cls.dataset_base, cls.exp_base, cls.huella)

    def setUp(self):
        temporal = TemporaryDirectory()
        self.addCleanup(temporal.cleanup)
        raiz = Path(temporal.name)
        self.exp = raiz / 'experimentos'
        shutil.copytree(self.exp_base, self.exp)
        self.dataset = raiz / 'requisitos.csv'
        shutil.copyfile(self.dataset_base, self.dataset)
        self.destino = raiz / 'final'
        self.modelos = raiz / 'modelos.joblib'

    def ejecutar(self, esperada=None):
        return ejecutar_evaluacion_final(self.dataset, self.exp, self.destino, self.modelos, self.huella, esperada)

    def leer_csv(self, nombre):
        with (self.destino / nombre).open(encoding='utf-8', newline='') as archivo:
            return list(csv.DictReader(archivo))

    def test_exportacion_y_modelos(self):
        resumen = self.ejecutar()
        self.assertEqual(len(resumen), 2)
        self.assertEqual(len(self.leer_csv('metricas_clases.csv')), 10)
        pred = self.leer_csv('predicciones.csv')
        self.assertEqual(len(pred), 20)
        meta = json.loads((self.destino / 'reproducibilidad.json').read_text(encoding='utf-8'))
        self.assertTrue(meta['prueba_final_evaluada'])
        self.assertEqual(meta['modelos_sha256'], sha256(self.modelos))
        self.assertEqual(len(list(self.destino.glob('*.png'))), 2)
        matrices = json.loads((self.destino / 'matrices.json').read_text(encoding='utf-8'))
        for r, m in zip(resumen, cargar_modelos(self.modelos)):
            filas = [p for p in pred if p['id'] == r['id']]
            self.assertEqual({int(p['indice_csv']) for p in filas}, set(meta['prueba']['indices']))
            self.assertEqual(sum(int(p['acierto']) for p in filas), r['aciertos'])
            self.assertEqual(sum(map(sum, matrices['matrices'][r['id']])), 10)
            self.assertEqual(m.configuracion.identificador, r['id'])
        self.assertNotIn('The system shall', (self.destino / 'predicciones.csv').read_text())

    def test_entrenamiento_solo_particion(self):
        with patch('clasificador.evaluacion_final.entrenar_modelos', wraps=entrenar_modelos) as ajustar:
            self.ejecutar()
        p = dividir_dataset(leer_dataset(self.dataset))
        self.assertEqual(ajustar.call_args.args[0], p.entrenamiento)
        self.assertFalse(set(ajustar.call_args.args[0]) & set(p.prueba))

    def test_rechaza_huella(self):
        with self.dataset.open('a') as archivo:
            archivo.write('\n')
        with patch('clasificador.evaluacion_final.entrenar_modelos') as ajustar:
            with self.assertRaises(ValueError):
                self.ejecutar()
            ajustar.assert_not_called()

    def test_rechaza_particion_modificada(self):
        ruta = self.exp / 'reproducibilidad.json'
        m = json.loads(ruta.read_text())
        m['particiones']['prueba_reservada']['indices'].reverse()
        ruta.write_text(json.dumps(m))
        with self.assertRaises(ValueError):
            self.ejecutar()
        self.assertFalse(self.modelos.exists())

    def test_rechaza_seleccion_distinta(self):
        with patch('clasificador.evaluacion_final.entrenar_modelos') as ajustar:
            with self.assertRaises(ValueError):
                self.ejecutar(('E99', 'E4'))
            ajustar.assert_not_called()

    def test_no_sobrescribe(self):
        self.modelos.write_bytes(b'original')
        with self.assertRaises(FileExistsError):
            self.ejecutar()
        self.assertEqual(self.modelos.read_bytes(), b'original')
        self.assertFalse(self.destino.exists())

    def test_fallo_no_publica(self):
        with patch('clasificador.evaluacion_final.guardar_matrices', side_effect=RuntimeError('fallo')):
            with self.assertRaises(RuntimeError):
                self.ejecutar()
        self.assertFalse(self.destino.exists())
        self.assertFalse(self.modelos.exists())


if __name__ == '__main__':
    unittest.main()
