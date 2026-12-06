"""Persistencia complementaria: nunca proporciona datos de entrenamiento."""
import json
import os
from contextlib import closing, contextmanager
from uuid import uuid4

from clasificador.servicio import Prediccion
from clasificador.texto import CATEGORIAS, validar_requisito

BASE_DATOS = 'clasificador_requisitos_v2'


class ErrorPersistencia(RuntimeError):
    """No se pudo completar el registro en MySQL."""


def conectar():
    # Importación diferida: el modo sin MySQL no necesita el conector.
    import mysql.connector

    return mysql.connector.connect(
        host=os.getenv('MYSQL_HOST', 'localhost'),
        port=int(os.getenv('MYSQL_PORT', '3306')),
        user=os.getenv('MYSQL_USER', 'root'),
        password=os.environ['MYSQL_PASSWORD'],
        database=BASE_DATOS,
        connection_timeout=3,
        autocommit=False,
    )


@contextmanager
def abrir_cursor():
    with closing(conectar()) as conexion:
        with closing(conexion.cursor()) as cursor:
            try:
                yield cursor
                conexion.commit()
            except Exception:
                conexion.rollback()
                raise


def guardar_clasificaciones(texto: str, predicciones: list[Prediccion]) -> None:
    validar_requisito(texto)
    if [(p.modelo, p.configuracion) for p in predicciones] != [
        ('Naive Bayes', 'E1'), ('Random Forest', 'E4')
    ]:
        raise ErrorPersistencia('Se requieren las dos predicciones de F04.')
    consulta = str(uuid4())
    registros = []
    for p in predicciones:
        probabilidades = dict(p.probabilidades)
        if (len(p.probabilidades) != len(CATEGORIAS)
                or set(probabilidades) != set(CATEGORIAS) or p.categoria not in probabilidades
                or not 0 <= p.probabilidad <= 1
                or not all(0 <= v <= 1 for v in probabilidades.values())
                or abs(sum(probabilidades.values()) - 1) > 1e-6
                or abs(p.probabilidad - probabilidades[p.categoria]) > 1e-9):
            raise ErrorPersistencia('Distribución de probabilidades inválida.')
        registros.append((consulta, texto, p.modelo, p.configuracion, p.categoria,
                          p.probabilidad, json.dumps(probabilidades, allow_nan=False)))
    # Una transacción y un identificador de consulta para el par de resultados.
    try:
        with abrir_cursor() as cursor:
            cursor.executemany(
                'INSERT INTO clasificaciones '
                '(consulta, texto, modelo, configuracion, categoria, probabilidad, probabilidades) '
                'VALUES (%s, %s, %s, %s, %s, %s, %s)', registros,
            )
    except Exception as error:
        raise ErrorPersistencia('No se pudieron guardar las clasificaciones en MySQL.') from error
