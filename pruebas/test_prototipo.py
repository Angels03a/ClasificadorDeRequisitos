import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import principal
from clasificador.interfaz import VentanaClasificador
from clasificador.repositorio import ErrorPersistencia, guardar_clasificaciones
from clasificador.servicio import Prediccion
from clasificador.texto import CATEGORIAS


def predicciones():
    valores = tuple((c, .8 if c == 'escalabilidad' else .05) for c in CATEGORIAS)
    return [Prediccion('Naive Bayes', 'escalabilidad', .8, 'E1', valores),
            Prediccion('Random Forest', 'escalabilidad', .8, 'E4', valores)]


class PruebasPrototipo(unittest.TestCase):
    def test_persistencia_par_y_probabilidades(self):
        conexion = Mock()
        with patch('clasificador.repositorio.conectar', return_value=conexion):
            guardar_clasificaciones("System's capacity must scale", predicciones())
        cursor = conexion.cursor.return_value
        sql, filas = cursor.executemany.call_args.args
        self.assertEqual(sql.count('%s'), 7)
        self.assertNotIn("System's", sql)
        self.assertEqual(len(filas), 2)
        self.assertEqual(filas[0][0], filas[1][0])
        self.assertEqual([f[3] for f in filas], ['E1', 'E4'])
        self.assertEqual(set(json.loads(filas[0][6])), set(CATEGORIAS))
        conexion.commit.assert_called_once()
        conexion.rollback.assert_not_called()
        cursor.close.assert_called_once()
        conexion.close.assert_called_once()

    def test_persistencia_rollback(self):
        conexion = Mock()
        conexion.cursor.return_value.executemany.side_effect = RuntimeError('fallo simulado')
        with patch('clasificador.repositorio.conectar', return_value=conexion):
            with self.assertRaises(ErrorPersistencia):
                guardar_clasificaciones('System capacity must scale', predicciones())
        conexion.rollback.assert_called_once()
        conexion.commit.assert_not_called()
        conexion.close.assert_called_once()

    def test_rechaza_par_incompleto(self):
        with patch('clasificador.repositorio.conectar') as conectar:
            with self.assertRaises(ErrorPersistencia):
                guardar_clasificaciones('System capacity must scale', predicciones()[:1])
            conectar.assert_not_called()

    def test_rechaza_distribucion_invalida(self):
        p = predicciones()
        p[0] = Prediccion('Naive Bayes', 'escalabilidad', .8, 'E1', (('escalabilidad', .8),))
        with patch('clasificador.repositorio.conectar') as conectar:
            with self.assertRaises(ErrorPersistencia):
                guardar_clasificaciones('System capacity must scale', p)
            conectar.assert_not_called()

    def test_huella_incorrecta_no_deserializa(self):
        with TemporaryDirectory() as temporal:
            modelo = Path(temporal) / 'modelos.joblib'
            registro = Path(temporal) / 'reproducibilidad.json'
            modelo.write_bytes(b'no es un modelo confiable')
            registro.write_text(json.dumps({'fase': 'F04', 'prueba_final_evaluada': True,
                                            'modelos_sha256': '0' * 64}), encoding='utf-8')
            with patch.object(principal, 'RUTA_MODELOS', modelo), \
                    patch.object(principal, 'RUTA_REPRODUCIBILIDAD', registro), \
                    patch.object(principal, 'cargar_modelos') as cargar:
                with self.assertRaisesRegex(SystemExit, 'no coincide'):
                    principal.iniciar_interfaz()
                cargar.assert_not_called()

    def test_cli_modo_sin_mysql(self):
        with patch('sys.argv', ['principal.py', 'interfaz', '--sin-mysql']), \
                patch.object(principal, 'iniciar_interfaz') as iniciar:
            principal.main()
            iniciar.assert_called_once_with(True)

    def crear_ventana_simulada(self, guardar=None):
        v = object.__new__(VentanaClasificador)
        v.entrada = Mock()
        v.entrada.get.return_value = 'System capacity must scale'
        v.clasificador = Mock()
        v.clasificador.clasificar.return_value = predicciones()
        v.guardar = guardar
        v.estado = Mock()
        v.tabla = Mock()
        v.distribucion = Mock()
        v.tabla.get_children.return_value = ()
        v.distribucion.get_children.return_value = ()
        return v

    def test_interfaz_sin_mysql_muestra_distribucion(self):
        v = self.crear_ventana_simulada()
        v.clasificar()
        self.assertEqual(v.tabla.insert.call_count, 2)
        self.assertEqual(v.distribucion.insert.call_count, 5)
        self.assertIn('consulta no guardada', v.estado.set.call_args.args[0])

    def test_interfaz_conserva_resultados_ante_fallo_mysql(self):
        guardar = Mock(side_effect=ErrorPersistencia('fallo'))
        v = self.crear_ventana_simulada(guardar)
        v.clasificar()
        guardar.assert_called_once()
        self.assertEqual(v.tabla.insert.call_count, 2)
        self.assertEqual(v.distribucion.insert.call_count, 5)
        self.assertIn('no se pudo guardar', v.estado.set.call_args.args[0])

    def test_interfaz_rechazo_no_guarda(self):
        guardar = Mock()
        v = self.crear_ventana_simulada(guardar)
        v.clasificador.clasificar.side_effect = ValueError('texto inválido')
        with patch('clasificador.interfaz.messagebox.showwarning') as aviso:
            v.clasificar()
        aviso.assert_called_once()
        guardar.assert_not_called()
        v.tabla.insert.assert_not_called()


if __name__ == '__main__':
    unittest.main()
