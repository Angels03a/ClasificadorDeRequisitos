import argparse
from pathlib import Path

from clasificador.dataset import leer_dataset
from clasificador.evaluacion import evaluar_modelos, guardar_graficas
from clasificador.servicio import ClasificadorRequisitos
from clasificador.entrenamiento import RUTA_MODELOS, cargar_modelos


def ejecutar_evaluacion(filas: list[tuple[str, str]]) -> None:
    print("Validacion cruzada provisional (no es la evaluacion final).")
    resultados = evaluar_modelos(filas)
    for nombre, resultado in resultados.items():
        print(f'\n{nombre}: exactitud={resultado["exactitud"]:.4f}, F1 macro={resultado["f1_macro"]:.4f}')
        print(resultado['reporte'])
        print(resultado['matriz'])
    guardar_graficas(resultados, Path('resultados') / 'validacion_provisional')


def iniciar_interfaz() -> None:
    if not RUTA_MODELOS.is_file():
        raise SystemExit("No existen modelos seleccionados. Complete la experimentacion y evaluacion final primero.")
    modelos = cargar_modelos()
    import tkinter as tk
    from clasificador.interfaz import VentanaClasificador
    from clasificador.repositorio import guardar_clasificaciones

    ventana = tk.Tk()
    VentanaClasificador(ventana, ClasificadorRequisitos(modelos), guardar_clasificaciones)
    ventana.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description='Clasificación de requisitos')
    parser.add_argument('accion', choices=('importar', 'evaluar', 'interfaz'))
    parser.add_argument('--csv', action='store_true', help='Evaluar desde el CSV sin MySQL')
    argumentos = parser.parse_args()
    if argumentos.csv and argumentos.accion != 'evaluar':
        parser.error('--csv solo se admite con evaluar')
    if argumentos.accion == 'evaluar':
        if not argumentos.csv:
            parser.error('Use evaluar --csv; la evaluacion desde MySQL esta reservada para una fase posterior.')
        ejecutar_evaluacion(leer_dataset())
    elif argumentos.accion == 'interfaz':
        iniciar_interfaz()
    else:
        parser.error('La importacion a MySQL esta pendiente de la fase F05.')


if __name__ == '__main__':
    main()
