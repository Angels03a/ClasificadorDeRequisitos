import tkinter as tk
from collections.abc import Callable
from tkinter import messagebox, ttk

import mysql.connector

from clasificador.servicio import ClasificadorRequisitos, Prediccion


class VentanaClasificador:
    def __init__(self, ventana: tk.Tk, clasificador: ClasificadorRequisitos,
                 guardar: Callable[[str, list[Prediccion]], None]) -> None:
        self.ventana = ventana
        self.clasificador = clasificador
        self.guardar = guardar
        ventana.title('Clasificador de requisitos')
        ventana.minsize(660, 410)
        contenedor = ttk.Frame(ventana, padding=24)
        contenedor.pack(fill='both', expand=True)
        self.crear_entrada(contenedor)
        self.crear_resultados(contenedor)
        self.estado = tk.StringVar(value='Listo para clasificar.')
        ttk.Label(contenedor, textvariable=self.estado, wraplength=600).pack(anchor='w')

    def crear_entrada(self, contenedor: ttk.Frame) -> None:
        ttk.Label(contenedor, text='Clasificador de requisitos', font=('TkDefaultFont', 19, 'bold')).pack(anchor='w')
        ttk.Label(contenedor, text='Escribe un requisito para comparar los dos modelos.').pack(anchor='w', pady=(6, 12))
        self.entrada = tk.Text(contenedor, height=5, wrap='word')
        self.entrada.pack(fill='x')
        self.entrada.focus_set()
        acciones = ttk.Frame(contenedor)
        acciones.pack(fill='x', pady=12)
        ttk.Button(acciones, text='Clasificar', command=self.clasificar).pack(side='left')
        ttk.Button(acciones, text='Limpiar', command=self.limpiar).pack(side='left', padx=8)

    def crear_resultados(self, contenedor: ttk.Frame) -> None:
        self.tabla = ttk.Treeview(contenedor, columns=('modelo', 'categoria', 'probabilidad'), show='headings', height=2)
        for columna, titulo in [('modelo', 'Modelo'), ('categoria', 'Categoría'), ('probabilidad', 'Probabilidad estimada')]:
            self.tabla.heading(columna, text=titulo)
            self.tabla.column(columna, width=180, anchor='center')
        self.tabla.pack(fill='x')
        ttk.Label(contenedor, text='La probabilidad estimada no garantiza que la categoría sea correcta.', wraplength=600).pack(anchor='w', pady=10)

    def clasificar(self) -> None:
        texto = self.entrada.get('1.0', 'end').strip()
        self.tabla.delete(*self.tabla.get_children())
        self.estado.set('')
        try:
            predicciones = self.clasificador.clasificar(texto)
        except ValueError as error:
            messagebox.showwarning('Requisito inválido', str(error))
            return
        for prediccion in predicciones:
            self.tabla.insert('', 'end', values=(prediccion.modelo, prediccion.categoria.capitalize(), f'{prediccion.probabilidad:.1%}'))
        try:
            self.guardar(texto, predicciones)
            self.estado.set('Clasificaciones guardadas en MySQL.')
        except (mysql.connector.Error, KeyError, ValueError):
            self.estado.set('Se clasificó el texto, pero no se pudo guardar en MySQL.')

    def limpiar(self) -> None:
        self.entrada.delete('1.0', 'end')
        self.tabla.delete(*self.tabla.get_children())
        self.estado.set('Listo para clasificar.')
        self.entrada.focus_set()
