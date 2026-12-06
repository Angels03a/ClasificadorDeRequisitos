import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import principal


class PruebasPrincipal(unittest.TestCase):
    def test_importacion_bloqueada(self):
        with patch('sys.argv', ['principal.py', 'importar']), \
                patch.object(principal, 'leer_dataset') as leer:
            with self.assertRaises(SystemExit) as error:
                principal.main()
            self.assertEqual(error.exception.code, 2)
            leer.assert_not_called()

    def test_evaluacion_mysql_bloqueada(self):
        with patch('sys.argv', ['principal.py', 'evaluar']), \
                patch.object(principal, 'ejecutar_evaluacion') as evaluar:
            with self.assertRaises(SystemExit) as error:
                principal.main()
            self.assertEqual(error.exception.code, 2)
            evaluar.assert_not_called()

    def test_evaluacion_csv_delega_dataset(self):
        filas = [('requisito de prueba', 'funcional')]
        with patch('sys.argv', ['principal.py', 'evaluar', '--csv']), \
                patch.object(principal, 'leer_dataset', return_value=filas), \
                patch.object(principal, 'ejecutar_evaluacion') as evaluar:
            principal.main()
            evaluar.assert_called_once_with(filas)

    def test_interfaz_sin_modelos_no_carga_artefacto(self):
        with TemporaryDirectory() as directorio:
            ruta = Path(directorio) / 'modelos.joblib'
            with patch.object(principal, 'RUTA_MODELOS', ruta), \
                    patch.object(principal, 'cargar_modelos') as cargar:
                with self.assertRaisesRegex(SystemExit, 'No existen modelos seleccionados'):
                    principal.iniciar_interfaz()
                cargar.assert_not_called()


if __name__ == '__main__':
    unittest.main()
