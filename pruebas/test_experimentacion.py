import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from clasificador.experimentacion import ejecutar_experimentos, sha256
from clasificador.modelos import CONFIGURACIONES
from clasificador.texto import CATEGORIAS


class PruebasExperimentacion(unittest.TestCase):
    def setUp(self):
        temporal = TemporaryDirectory()
        self.addCleanup(temporal.cleanup)
        raiz = Path(temporal.name)
        self.dataset = raiz / 'requisitos.csv'
        self.destino = raiz / 'experimentos'
        with self.dataset.open('w', encoding='utf-8', newline='') as archivo:
            escritor = csv.writer(archivo)
            escritor.writerow(['texto', 'categoria'])
            escritor.writerows((f'The system shall {c} unique{i}x{j}', c)
                               for i, c in enumerate(CATEGORIAS) for j in range(10))
        self.huella = sha256(self.dataset)

    def leer_json(self, nombre):
        return json.loads((self.destino / nombre).read_text(encoding='utf-8'))

    def leer_csv(self, nombre):
        with (self.destino / nombre).open(encoding='utf-8', newline='') as archivo:
            return list(csv.DictReader(archivo))

    def test_exportacion_integral(self):
        seleccion = ejecutar_experimentos(self.dataset, self.destino, self.huella)
        self.assertEqual({p.name for p in self.destino.iterdir()}, {
            'configuraciones.json', 'metricas_folds.csv', 'resumen.csv',
            'reproducibilidad.json', 'seleccion.json'})
        catalogo = self.leer_json('configuraciones.json')
        detalle = self.leer_csv('metricas_folds.csv')
        resumen = self.leer_csv('resumen.csv')
        self.assertEqual([c['id'] for c in catalogo], [c.identificador for c in CONFIGURACIONES])
        self.assertEqual(len(detalle), 40)
        self.assertEqual(len(resumen), 8)
        for r in resumen:
            folds = [f for f in detalle if f['id'] == r['id']]
            self.assertEqual([int(f['fold']) for f in folds], list(range(1, 6)))
            self.assertAlmostEqual(float(r['f1_macro_media']),
                                   sum(float(f['f1_macro']) for f in folds) / 5)
        self.assertEqual(seleccion, self.leer_json('seleccion.json'))
        self.assertEqual(seleccion['mejor_global'], max(resumen, key=lambda r: float(r['f1_macro_media']))['id'])
        metadata = self.leer_json('reproducibilidad.json')
        self.assertEqual(metadata['dataset_sha256'], self.huella)
        self.assertFalse(metadata['prueba_final_evaluada'])
        p = metadata['particiones']
        ajuste, prueba = set(p['entrenamiento']['indices']), set(p['prueba_reservada']['indices'])
        self.assertEqual((len(ajuste), len(prueba)), (40, 10))
        self.assertFalse(ajuste & prueba)
        self.assertEqual(ajuste | prueba, set(range(50)))
        cobertura = []
        for fold in p['folds']:
            a, v = set(fold['ajuste']), set(fold['validacion'])
            self.assertFalse(a & v)
            self.assertEqual(a | v, ajuste)
            self.assertFalse((a | v) & prueba)
            cobertura.extend(v)
        self.assertEqual(sorted(cobertura), sorted(ajuste))
        self.assertNotIn('The system shall', (self.destino / 'reproducibilidad.json').read_text(encoding='utf-8'))

    def test_rechaza_huella_distinta_sin_entrenar(self):
        with patch('clasificador.experimentacion.evaluar_configuraciones') as evaluar:
            with self.assertRaises(ValueError):
                ejecutar_experimentos(self.dataset, self.destino, '0' * 64)
            evaluar.assert_not_called()
        self.assertFalse(self.destino.exists())

    def test_no_sobrescribe_resultados(self):
        self.destino.mkdir()
        marcador = self.destino / 'evidencia.txt'
        marcador.write_text('original', encoding='utf-8')
        with patch('clasificador.experimentacion.evaluar_configuraciones') as evaluar:
            with self.assertRaises(FileExistsError):
                ejecutar_experimentos(self.dataset, self.destino, self.huella)
            evaluar.assert_not_called()
        self.assertEqual(marcador.read_text(encoding='utf-8'), 'original')

    def test_fallo_no_publica_reportes_parciales(self):
        with patch('clasificador.experimentacion.evaluar_configuraciones', side_effect=RuntimeError('fallo')):
            with self.assertRaises(RuntimeError):
                ejecutar_experimentos(self.dataset, self.destino, self.huella)
        self.assertFalse(self.destino.exists())


if __name__ == '__main__':
    unittest.main()
