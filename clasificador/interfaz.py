import tkinter as tk
from collections.abc import Callable
from tkinter import messagebox, ttk

from clasificador.repositorio import ErrorPersistencia
from clasificador.servicio import ClasificadorRequisitos, Prediccion
from clasificador.texto import CATEGORIAS


class VentanaClasificador:
    def __init__(self, ventana: tk.Tk, clasificador: ClasificadorRequisitos,
                 guardar: Callable[[str, list[Prediccion]], None] | None = None) -> None:
        self.ventana = ventana
        self.clasificador = clasificador
        self.guardar = guardar
        ventana.title('Clasificador de requisitos')
        ventana.minsize(740, 580)
        contenedor = ttk.Frame(ventana, padding=24)
        contenedor.pack(fill='both', expand=True)
        self.crear_entrada(contenedor)
        self.crear_resultados(contenedor)
        self.estado = tk.StringVar(value=self.estado_inicial())
        ttk.Label(contenedor, textvariable=self.estado, wraplength=680).pack(anchor='w')

    def estado_inicial(self) -> str:
        return ('Listo para clasificar. Historial MySQL habilitado.' if self.guardar is not None
                else 'Listo para clasificar. Modo sin MySQL: no se guardarán las consultas.')

    def crear_entrada(self, contenedor: ttk.Frame) -> None:
        ttk.Label(contenedor, text='Clasificador de requisitos',
                  font=('TkDefaultFont', 19, 'bold')).pack(anchor='w')
        ttk.Label(contenedor, text='Escribe un requisito en inglés (máximo 1000 caracteres).',
                  wraplength=680).pack(anchor='w', pady=(6, 12))
        self.entrada = tk.Text(contenedor, height=5, wrap='word')
        self.entrada.pack(fill='x')
        self.entrada.focus_set()
        acciones = ttk.Frame(contenedor)
        acciones.pack(fill='x', pady=12)
        ttk.Button(acciones, text='Clasificar', command=self.clasificar).pack(side='left')
        ttk.Button(acciones, text='Limpiar', command=self.limpiar).pack(side='left', padx=8)

    def crear_tabla(self, contenedor, columnas, titulos, altura):
        tabla = ttk.Treeview(contenedor, columns=columnas, show='headings', height=altura)
        for columna, titulo in zip(columnas, titulos):
            tabla.heading(columna, text=titulo)
            tabla.column(columna, width=160, anchor='center')
        tabla.pack(fill='x')
        return tabla

    def crear_resultados(self, contenedor: ttk.Frame) -> None:
        ttk.Label(contenedor, text='Predicción por modelo').pack(anchor='w')
        self.tabla = self.crear_tabla(
            contenedor, ('modelo', 'configuracion', 'categoria', 'probabilidad'),
            ('Modelo', 'Configuración', 'Categoría', 'Probabilidad estimada'), 2,
        )
        ttk.Label(contenedor, text='Distribución por categoría').pack(anchor='w', pady=(10, 2))
        self.distribucion = self.crear_tabla(
            contenedor, ('categoria', 'nb', 'rf'), ('Categoría', 'Naive Bayes E1', 'Random Forest E4'), 5,
        )
        ttk.Label(contenedor, text='E1 es el modelo principal por F1 macro de validación. '
                  'Las probabilidades estimadas no garantizan aciertos; el corpus está en inglés.',
                  wraplength=680).pack(anchor='w', pady=10)

    def limpiar_resultados(self) -> None:
        for tabla in (self.tabla, self.distribucion):
            tabla.delete(*tabla.get_children())

    def mostrar_resultados(self, predicciones: list[Prediccion]) -> None:
        for p in predicciones:
            self.tabla.insert('', 'end', values=(p.modelo, p.configuracion,
                              p.categoria.capitalize(), f'{p.probabilidad:.1%}'))
        probabilidades = [dict(p.probabilidades) for p in predicciones]
        for categoria in CATEGORIAS:
            self.distribucion.insert('', 'end', values=(categoria.capitalize(),
                *(f'{p[categoria]:.1%}' for p in probabilidades)))

    def clasificar(self) -> None:
        texto = self.entrada.get('1.0', 'end').strip()
        self.limpiar_resultados()
        self.estado.set('')
        try:
            predicciones = self.clasificador.clasificar(texto)
        except ValueError as error:
            self.estado.set('No se generaron predicciones.')
            messagebox.showwarning('Requisito inválido', str(error))
            return
        self.mostrar_resultados(predicciones)
        if self.guardar is None:
            self.estado.set('Clasificación completada. Modo sin MySQL: consulta no guardada.')
            return
        try:
            self.guardar(texto, predicciones)
            self.estado.set('Clasificaciones guardadas en MySQL.')
        except ErrorPersistencia:
            self.estado.set('Se clasificó el texto, pero no se pudo guardar en MySQL.')

    def limpiar(self) -> None:
        self.entrada.delete('1.0', 'end')
        self.limpiar_resultados()
        self.estado.set(self.estado_inicial())
        self.entrada.focus_set()
