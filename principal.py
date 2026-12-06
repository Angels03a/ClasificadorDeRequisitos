import argparse
import json
from pathlib import Path

from clasificador.dataset import leer_dataset
from clasificador.evaluacion import evaluar_modelos, guardar_graficas
from clasificador.servicio import ClasificadorRequisitos
from clasificador.entrenamiento import RUTA_MODELOS, cargar_modelos
from clasificador.experimentacion import sha256

RUTA_REPRODUCIBILIDAD = Path(__file__).resolve().parent / "resultados" / "evaluacion_final" / "reproducibilidad.json"


def ejecutar_evaluacion(filas: list[tuple[str, str]]) -> None:
    print("Validacion cruzada provisional (no es la evaluacion final).")
    resultados = evaluar_modelos(filas)
    for nombre, resultado in resultados.items():
        print(f'\n{nombre}: exactitud={resultado["exactitud"]:.4f}, F1 macro={resultado["f1_macro"]:.4f}')
        print(resultado['reporte'])
        print(resultado['matriz'])
    guardar_graficas(resultados, Path('resultados') / 'validacion_provisional')


def iniciar_interfaz(sin_mysql: bool = False) -> None:
    if not RUTA_MODELOS.is_file():
        raise SystemExit("No existen modelos seleccionados. Complete la experimentacion y evaluacion final primero.")
    try:
        registro = json.loads(RUTA_REPRODUCIBILIDAD.read_text(encoding='utf-8'))
        if (registro['fase'] != 'F04' or registro['prueba_final_evaluada'] is not True
                or registro['modelos_sha256'].upper() != sha256(RUTA_MODELOS)):
            raise ValueError('El artefacto no coincide con la evaluación F04.')
        modelos = cargar_modelos(RUTA_MODELOS)
        if tuple(m.configuracion.identificador for m in modelos) != ('E1', 'E4'):
            raise ValueError('Se requieren los modelos E1 y E4 de F04.')
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f'No se pudieron verificar los modelos de F04: {error}') from error
    import tkinter as tk
    from clasificador.interfaz import VentanaClasificador
    from clasificador.repositorio import guardar_clasificaciones

    ventana = tk.Tk()
    VentanaClasificador(ventana, ClasificadorRequisitos(modelos),
                        None if sin_mysql else guardar_clasificaciones)
    ventana.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description='Clasificación de requisitos')
    parser.add_argument('accion', choices=('importar', 'evaluar', 'interfaz'))
    parser.add_argument('--csv', action='store_true', help='Evaluar desde el CSV sin MySQL')
    parser.add_argument('--sin-mysql', action='store_true', help='Clasificar sin guardar historial')
    argumentos = parser.parse_args()
    if argumentos.sin_mysql and argumentos.accion != 'interfaz':
        parser.error('--sin-mysql solo se admite con interfaz')
    if argumentos.csv and argumentos.accion != 'evaluar':
        parser.error('--csv solo se admite con evaluar')
    if argumentos.accion == 'evaluar':
        if not argumentos.csv:
            parser.error('Use evaluar --csv; la evaluacion desde MySQL no forma parte del protocolo.')
        ejecutar_evaluacion(leer_dataset())
    elif argumentos.accion == 'interfaz':
        iniciar_interfaz(argumentos.sin_mysql)
    else:
        parser.error('La importacion del corpus a MySQL esta deshabilitada; solo se almacena el historial.')


if __name__ == '__main__':
    main()
