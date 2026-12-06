import argparse
from pathlib import Path

from clasificador.dataset import leer_dataset
from clasificador.evaluacion import evaluar_modelos, guardar_graficas
from clasificador.servicio import ClasificadorRequisitos


def ejecutar_evaluacion(filas: list[tuple[str, str]]) -> None:
    resultados = evaluar_modelos(filas)
    for nombre, resultado in resultados.items():
        print(f'\n{nombre}: exactitud={resultado["exactitud"]:.4f}, F1 macro={resultado["f1_macro"]:.4f}')
        print(resultado['reporte'])
        print(resultado['matriz'])
    guardar_graficas(resultados, Path('resultados'))


def iniciar_interfaz(filas: list[tuple[str, str]]) -> None:
    import tkinter as tk
    from clasificador.interfaz import VentanaClasificador
    from clasificador.repositorio import guardar_clasificaciones

    ventana = tk.Tk()
    VentanaClasificador(ventana, ClasificadorRequisitos(filas), guardar_clasificaciones)
    ventana.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description='Clasificación de requisitos')
    parser.add_argument('accion', choices=('importar', 'evaluar', 'interfaz'))
    parser.add_argument('--csv', action='store_true', help='Evaluar desde el CSV sin MySQL')
    argumentos = parser.parse_args()
    if argumentos.csv and argumentos.accion != 'evaluar':
        parser.error('--csv solo se admite con evaluar')
    if argumentos.csv:
        ejecutar_evaluacion(leer_dataset())
    else:
        from clasificador.repositorio import importar_requisitos, obtener_requisitos
        if argumentos.accion == 'importar':
            importar_requisitos(leer_dataset())
            print('Dataset importado.')
        elif argumentos.accion == 'evaluar':
            ejecutar_evaluacion(obtener_requisitos())
        else:
            iniciar_interfaz(obtener_requisitos())


if __name__ == '__main__':
    main()
