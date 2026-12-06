# Clasificador de requisitos

Proyecto de Inteligencia Artificial: clasificación supervisada de requisitos de software en cuatro categorías mediante Naive Bayes multinomial y Random Forest.

## Instalación (Windows / PowerShell)

Requisitos: Python 3.11 o 3.12 con Tkinter, MySQL Server 8 y, opcionalmente, MySQL Workbench. Desde la carpeta del proyecto:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

En MySQL Workbench, conectarse al servidor local, abrir `sql/esquema.sql` y ejecutar todo el script. Se puede usar una cuenta local que tenga permisos de SELECT e INSERT sobre las dos tablas (la creación de la base requiere una cuenta administrativa). Configurar la conexión en PowerShell:

```powershell
$env:MYSQL_HOST = 'localhost'
$env:MYSQL_PORT = '3306'
$env:MYSQL_USER = 'root' # Cambiar por la cuenta local de MySQL
$credencial = Read-Host 'Contraseña de MySQL' -AsSecureString
$env:MYSQL_PASSWORD = [System.Net.NetworkCredential]::new('', $credencial).Password
.\.venv\Scripts\python.exe principal.py importar
.\.venv\Scripts\python.exe principal.py evaluar
.\.venv\Scripts\python.exe principal.py interfaz
```

No se almacena la contraseña en el código. Las variables solo aplican a esa sesión de PowerShell. Para eliminarla al terminar: `Remove-Item Env:MYSQL_PASSWORD`.

`importar` carga los 160 registros iniciales. Si se repite, no duplica los requisitos con el mismo texto normalizado; conserva las etiquetas ya almacenadas. No borra registros existentes. La interfaz entrena ambos modelos con el dataset de MySQL y guarda dos predicciones por consulta, sin agregar predicciones al conjunto etiquetado. Si falla el guardado, lo indica.

## Evaluar sin MySQL y ejecutar pruebas

```powershell
.\.venv\Scripts\python.exe principal.py evaluar --csv
.\.venv\Scripts\python.exe -m unittest discover -s pruebas -v
```

El modo CSV es únicamente para evaluar y reproducir resultados sin configurar el servidor. Se generan tres gráficas en `resultados/` y el reporte por clase se imprime en consola. La interfaz sí requiere MySQL.

## Organización

- `clasificador/texto.py`: normalización y validación de entradas.
- `clasificador/dataset.py`: lectura y validación de los ejemplos etiquetados.
- `clasificador/modelos.py`: creación de los dos clasificadores con Bag of Words.
- `clasificador/evaluacion.py`: división estratificada, métricas y gráficas.
- `clasificador/servicio.py`: entrenamiento para uso interactivo y predicción.
- `clasificador/repositorio.py`: acceso a MySQL, consultas parametrizadas y transacciones.
- `clasificador/interfaz.py`: presentación de resultados con Tkinter.
- `principal.py`: punto de entrada y composición.
- `docs/fundamentacion.md`: relación con la asignatura, metodología y resultados.

## Demostración

1. Importar el dataset y ejecutar la evaluación.
2. Mostrar las matrices de confusión y comparar F1 macro.
3. Abrir la interfaz e ingresar requisitos nuevos de distintas categorías.
4. Consultar `SELECT * FROM clasificaciones ORDER BY id DESC;`.

Los datos iniciales son ejemplos sintéticos redactados para este prototipo, no una colección empírica de proyectos reales. Deben ser revisados por el equipo antes de la entrega. Los resultados no garantizan generalización a requisitos reales; las predicciones pueden equivocarse y las probabilidades no son garantías de acierto.
