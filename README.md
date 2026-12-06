# Clasificador de requisitos de software

Proyecto académico de Inteligencia Artificial, Universidad Veracruzana.
Clasificación supervisada multiclase de requisitos en inglés mediante
Multinomial Naive Bayes y Random Forest, con Bag of Words.


## Instalación y datos (Windows / PowerShell)

Python 3.11 o 3.12. Desde la raíz del proyecto:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

Obtener los archivos `nfr.txt` y `test.txt` del [Software Requirements Dataset](https://www.kaggle.com/datasets/iamsouvik/software-requirements-dataset)
y colocarlos en `datos/original/`. Consultar [la auditoría](docs/auditoria_dataset.md)
para verificar sus huellas SHA-256. La licencia de redistribución no está confirmada;
no publicar los originales ni sus derivados en Git.

```powershell
python auditar_dataset.py
python preparar_dataset.py
python -m unittest discover -s pruebas -v
```

La preparación genera `datos/procesados/requisitos.csv` con 400 registros
etiquetados. Las pruebas del núcleo usan datos artificiales controlados y no
requieren MySQL ni el corpus de Kaggle.

## Experimento

- Cinco categorías: funcional, seguridad, rendimiento, usabilidad y escalabilidad.
- Partición estratificada 80/20: 320 registros de entrenamiento y 80 de prueba.
- Validación cruzada estratificada de cinco folds (256/64); semilla 42.
- Ocho configuraciones predefinidas; selección por F1 macro medio de validación.
- Pipeline de normalización, Bag of Words y clasificador; el vocabulario se ajusta únicamente con los datos de ajuste de cada fold.
- Sin balanceo artificial inicial. El conjunto de prueba queda reservado para F04.

La orden `python principal.py evaluar --csv` es únicamente una validación
provisional de las dos configuraciones base E3 y E5, no el experimento
completo. No ejecutarla como sustituto de F03. Sus gráficas se generan en
`resultados/validacion_provisional/` y no se versionan.

La experimentación completa se ejecuta con `python ejecutar_experimentos.py`.
Conservar los cinco reportes en `resultados/experimentos/`; el comando no
sobrescribe ejecuciones anteriores. Ver [resultados de validación y protocolo](docs/experimentacion.md).
E1 y E4 fueron seleccionadas por F1 macro medio de validación. La evaluación
independiente se ejecuta con `python ejecutar_evaluacion_final.py` y conserva
los resultados en `resultados/evaluacion_final/`. No repetir la evaluación
para cambiar hiperparámetros. Ver [evaluación y análisis](docs/evaluacion_final.md).
El prototipo carga los Pipelines seleccionados desde
`datos/procesados/modelos.joblib` sin reentrenarlos. Solo cargar artefactos
generados por este proyecto y de confianza. Se comprueba su huella contra F04.

## Prototipo Funcional

`python principal.py interfaz --sin-mysql` permite clasificar sin persistencia.
`python principal.py interfaz` guarda ambas predicciones en MySQL si se ha
preparado el esquema v2. Ver [instalación y validación del prototipo](docs/prototipo.md).
La importación del corpus y la evaluación desde MySQL permanecen deshabilitadas:
la base de datos solo registra el historial de consultas. La validación en
Windows confirmó tres consultas, seis predicciones persistidas y cinco
probabilidades por registro. Ver las evidencias en `docs/prototipo.md`.

