"""Registro reproducible de la validación cruzada; no evalúa el hold-out."""
import csv
import hashlib
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import mean, pstdev
from tempfile import TemporaryDirectory

from clasificador.dataset import leer_dataset
from clasificador.entrenamiento import seleccionar_configuraciones, seleccionar_mejor
from clasificador.evaluacion import evaluar_configuraciones
from clasificador.modelos import CONFIGURACIONES, SEMILLA, crear_modelo
from clasificador.particiones import NUM_FOLDS, PROPORCION_PRUEBA, crear_folds, dividir_dataset
from clasificador.texto import CATEGORIAS


def sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest().upper()


def guardar_json(ruta: Path, contenido) -> None:
    ruta.write_text(json.dumps(contenido, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8')


def guardar_csv(ruta: Path, campos: list[str], filas: list[dict]) -> None:
    with ruta.open('w', encoding='utf-8', newline='') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(filas)


def describir_configuraciones() -> list[dict]:
    catalogo = []
    for c in CONFIGURACIONES:
        pipeline = crear_modelo(c)
        catalogo.append({'id': c.identificador, 'algoritmo': c.algoritmo,
                         'parametros': dict(c.parametros), 'stop_words': c.stop_words,
                         'parametros_clasificador': pipeline.named_steps['clasificador'].get_params(),
                         'parametros_vectorizador': {
                             k: (f'{v.__module__}.{v.__qualname__}' if callable(v) else v)
                             for k, v in pipeline.named_steps['vectorizador'].get_params().items()}})
    return catalogo


def describir_particiones(filas: list[tuple[str, str]]) -> dict:
    particiones = dividir_dataset(filas)
    indice = {fila: i for i, fila in enumerate(filas)}
    entrenamiento = particiones.entrenamiento
    folds = crear_folds(entrenamiento)
    # Todos los índices exportados son relativos al CSV, sin encabezado (base cero).
    return {
        'total': len(filas), 'categorias': list(CATEGORIAS),
        'distribucion': dict(Counter(c for _, c in filas)),
        'entrenamiento': {'total': len(entrenamiento),
                          'distribucion': dict(Counter(c for _, c in entrenamiento)),
                          'indices': [indice[f] for f in entrenamiento]},
        'prueba_reservada': {'total': len(particiones.prueba),
                             'distribucion': dict(Counter(c for _, c in particiones.prueba)),
                             'indices': [indice[f] for f in particiones.prueba]},
        'folds': [{'fold': n, 'ajuste': [indice[entrenamiento[i]] for i in ajuste],
                   'validacion': [indice[entrenamiento[i]] for i in validacion]}
                  for n, (ajuste, validacion) in enumerate(folds, 1)],
    }


def ejecutar_experimentos(ruta_dataset: Path, destino: Path, huella_esperada: str) -> dict:
    if destino.exists():
        raise FileExistsError(f'La carpeta de resultados ya existe: {destino}. No se sobrescribira.')
    huella = sha256(ruta_dataset)
    if huella != huella_esperada.upper():
        raise ValueError('La huella SHA-256 del CSV no coincide con la linea base.')
    filas = leer_dataset(ruta_dataset)
    if sha256(ruta_dataset) != huella:
        raise ValueError('El CSV cambio durante su lectura.')
    particiones = describir_particiones(filas)
    catalogo = describir_configuraciones()
    resultados = evaluar_configuraciones(filas)
    detalle, resumen = [], []
    for c in CONFIGURACIONES:
        r = resultados[c.identificador]
        accuracy, f1 = r['exactitudes_folds'], r['f1_macro_folds']
        if len(accuracy) != NUM_FOLDS or len(f1) != NUM_FOLDS:
            raise ValueError('Numero de folds incorrecto.')
        if not all(0 <= x <= 1 for x in [*accuracy, *f1]):
            raise ValueError('Metrica de validacion invalida.')
        if (abs(mean(f1) - r['f1_macro']) > 1e-12
                or abs(mean(accuracy) - r['exactitud']) > 1e-12):
            raise ValueError('Media de validacion inconsistente.')
        for n, (a, f) in enumerate(zip(accuracy, f1), 1):
            detalle.append({'id': c.identificador, 'algoritmo': c.algoritmo,
                            'fold': n, 'accuracy': a, 'f1_macro': f})
        resumen.append({'id': c.identificador, 'algoritmo': c.algoritmo,
                        'accuracy_media': r['exactitud'], 'accuracy_desv': pstdev(accuracy),
                        'f1_macro_media': r['f1_macro'], 'f1_macro_desv': pstdev(f1)})
    seleccion = {'criterio': 'F1 macro medio de validacion cruzada',
                 'desempate': 'primera configuracion del catalogo en empate exacto',
                 'por_algoritmo': {c.algoritmo: c.identificador for c in seleccionar_configuraciones(resultados)},
                 'mejor_global': seleccionar_mejor(resultados).identificador}
    metadata = {'fase': 'F03', 'dataset_sha256': huella,
                'python': platform.python_version(), 'plataforma': platform.platform(),
                'versiones': {p: version(p) for p in ('scikit-learn', 'numpy', 'scipy', 'joblib')},
                'semilla': SEMILLA, 'proporcion_prueba': PROPORCION_PRUEBA,
                'num_folds': NUM_FOLDS, 'balanceo': False,
                'desviacion_estandar': 'poblacional (ddof=0) entre folds',
                'indices': 'base cero respecto al orden del CSV sin encabezado',
                'particiones': particiones, 'prueba_final_evaluada': False}
    destino.parent.mkdir(parents=True, exist_ok=True)
    # Publicar juntos los cinco reportes; no sustituir ejecuciones anteriores.
    with TemporaryDirectory(dir=destino.parent) as temporal:
        carpeta = Path(temporal) / 'experimentos'
        carpeta.mkdir()
        guardar_json(carpeta / 'configuraciones.json', catalogo)
        guardar_csv(carpeta / 'metricas_folds.csv', list(detalle[0]), detalle)
        guardar_csv(carpeta / 'resumen.csv', list(resumen[0]), resumen)
        guardar_json(carpeta / 'reproducibilidad.json', metadata)
        guardar_json(carpeta / 'seleccion.json', seleccion)
        if destino.exists():
            raise FileExistsError(f'La carpeta de resultados ya existe: {destino}')
        carpeta.rename(destino)
    return seleccion
