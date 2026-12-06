import hashlib
import os
from contextlib import closing, contextmanager

import mysql.connector

from clasificador.servicio import Prediccion
from clasificador.texto import normalizar_texto


@contextmanager
def abrir_cursor():
    with closing(mysql.connector.connect(
        host=os.getenv('MYSQL_HOST', 'localhost'),
        port=int(os.getenv('MYSQL_PORT', '3306')),
        user=os.getenv('MYSQL_USER', 'root'),
        password=os.environ['MYSQL_PASSWORD'],
        database='clasificador_requisitos',
    )) as conexion:
        with closing(conexion.cursor()) as cursor:
            try:
                yield cursor
                conexion.commit()
            except Exception:
                conexion.rollback()
                raise


def importar_requisitos(filas: list[tuple[str, str]]) -> None:
    registros = [(texto, categoria, hashlib.sha256(normalizar_texto(texto).encode()).hexdigest())
                 for texto, categoria in filas]
    with abrir_cursor() as cursor:
        cursor.executemany(
            'INSERT INTO requisitos (texto, categoria, huella) VALUES (%s, %s, %s) '
            'ON DUPLICATE KEY UPDATE huella = huella', registros
        )


def obtener_requisitos() -> list[tuple[str, str]]:
    with abrir_cursor() as cursor:
        cursor.execute('SELECT texto, categoria FROM requisitos ORDER BY id')
        return cursor.fetchall()


def guardar_clasificaciones(texto: str, predicciones: list[Prediccion]) -> None:
    with abrir_cursor() as cursor:
        cursor.executemany(
            'INSERT INTO clasificaciones (texto, modelo, categoria, probabilidad) VALUES (%s, %s, %s, %s)',
            [(texto, p.modelo, p.categoria, p.probabilidad) for p in predicciones]
        )
