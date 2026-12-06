"""Evaluacion independiente, sin modificar la seleccion de F03."""
import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from clasificador.dataset import leer_dataset
from clasificador.entrenamiento import entrenar_modelos, guardar_modelos, seleccionar_configuraciones, seleccionar_mejor
from clasificador.experimentacion import describir_configuraciones, describir_particiones, guardar_csv, guardar_json, sha256
from clasificador.modelos import CONFIGURACIONES, SEMILLA
from clasificador.particiones import dividir_dataset, NUM_FOLDS, PROPORCION_PRUEBA
from clasificador.texto import CATEGORIAS

REPORTES = ('configuraciones.json', 'metricas_folds.csv', 'reproducibilidad.json', 'resumen.csv', 'seleccion.json')


def leer_json(ruta):
    return json.loads(ruta.read_text(encoding='utf-8'))


def verificar_f03(dataset, experimentos, huella):
    if sha256(dataset) != huella.upper():
        raise ValueError('Huella del CSV distinta de la linea base.')
    filas = leer_dataset(dataset)
    if sha256(dataset) != huella.upper():
        raise ValueError('El CSV cambio durante la lectura.')
    huellas = {n: sha256(experimentos / n) for n in REPORTES}
    meta = leer_json(experimentos / 'reproducibilidad.json')
    versiones = {p: version(p) for p in ('scikit-learn', 'numpy', 'scipy', 'joblib')}
    if (meta['fase'] != 'F03' or meta['dataset_sha256'] != huella.upper()
            or meta['python'] != platform.python_version() or meta['versiones'] != versiones
            or meta['semilla'] != SEMILLA or meta['num_folds'] != NUM_FOLDS
            or meta['proporcion_prueba'] != PROPORCION_PRUEBA or meta['balanceo'] is not False
            or meta['prueba_final_evaluada'] is not False or meta['particiones'] != describir_particiones(filas)):
        raise ValueError('El protocolo actual no coincide con F03.')
    if leer_json(experimentos / 'configuraciones.json') != json.loads(json.dumps(describir_configuraciones())):
        raise ValueError('El catalogo actual no coincide con F03.')
    with (experimentos / 'resumen.csv').open(encoding='utf-8', newline='') as archivo:
        resumen = list(csv.DictReader(archivo))
    if [r['id'] for r in resumen] != [c.identificador for c in CONFIGURACIONES]:
        raise ValueError('Resumen de F03 incompleto o desordenado.')
    resultados = {r['id']: {'f1_macro': float(r['f1_macro_media'])} for r in resumen}
    seleccion = seleccionar_configuraciones(resultados)
    registro = leer_json(experimentos / 'seleccion.json')
    if (registro['criterio'] != 'F1 macro medio de validacion cruzada'
            or registro['desempate'] != 'primera configuracion del catalogo en empate exacto'
            or registro['por_algoritmo'] != {c.algoritmo: c.identificador for c in seleccion}
            or registro['mejor_global'] != seleccionar_mejor(resultados).identificador):
        raise ValueError('Seleccion inconsistente con F03.')
    if huellas != {n: sha256(experimentos / n) for n in REPORTES}:
        raise ValueError('Los reportes cambiaron durante la lectura.')
    return filas, seleccion, registro, meta, huellas


def guardar_matrices(carpeta, matrices):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    for identificador, matriz in matrices.items():
        fig, eje = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(matriz, display_labels=CATEGORIAS).plot(ax=eje, colorbar=False, xticks_rotation=25)
        eje.set(title=f'{identificador} - prueba independiente', xlabel='Predicción', ylabel='Categoría real')
        fig.tight_layout()
        fig.savefig(carpeta / f'matriz_{identificador}.png', dpi=160)
        plt.close(fig)


def ejecutar_evaluacion_final(dataset: Path, experimentos: Path, destino: Path,
                             ruta_modelos: Path, huella: str, esperada: tuple[str, ...] | None = None):
    if destino.exists() or ruta_modelos.exists():
        raise FileExistsError('Ya existen resultados finales o modelos; no se sobrescribiran.')
    filas, seleccion, registro, meta, huellas = verificar_f03(dataset, experimentos, huella)
    if esperada is not None and tuple(c.identificador for c in seleccion) != esperada:
        raise ValueError('Seleccion distinta de las configuraciones fijadas antes de F04.')
    p = dividir_dataset(filas)
    modelos = entrenar_modelos(p.entrenamiento, seleccion)
    textos, etiquetas = zip(*p.prueba)
    indices = meta['particiones']['prueba_reservada']['indices']
    resumen, clases, predicciones, matrices = [], [], [], {}
    for modelo in modelos:
        c = modelo.configuracion
        pred = modelo.pipeline.predict(textos)
        reporte = classification_report(etiquetas, pred, labels=CATEGORIAS, output_dict=True, zero_division=0)
        matrices[c.identificador] = confusion_matrix(etiquetas, pred, labels=CATEGORIAS)
        resumen.append({'id': c.identificador, 'algoritmo': c.algoritmo,
                        'accuracy': float(accuracy_score(etiquetas, pred)),
                        'f1_macro': float(f1_score(etiquetas, pred, labels=CATEGORIAS, average='macro', zero_division=0)),
                        'aciertos': int(sum(a == b for a, b in zip(etiquetas, pred))), 'total': len(etiquetas)})
        for categoria in CATEGORIAS:
            r = reporte[categoria]
            clases.append({'id': c.identificador, 'categoria': categoria, 'precision': r['precision'],
                           'recall': r['recall'], 'f1': r['f1-score'], 'support': int(r['support'])})
        # Solo indices y etiquetas, no textos del corpus.
        predicciones.extend({'id': c.identificador, 'indice_csv': i, 'real': real,
                             'predicha': str(predicha), 'acierto': int(real == predicha)}
                            for i, real, predicha in zip(indices, etiquetas, pred))
    destino.parent.mkdir(parents=True, exist_ok=True)
    ruta_modelos.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destino.parent) as temp, TemporaryDirectory(dir=ruta_modelos.parent) as temp_m:
        carpeta = Path(temp) / 'evaluacion_final'
        carpeta.mkdir()
        guardar_csv(carpeta / 'resumen.csv', list(resumen[0]), resumen)
        guardar_csv(carpeta / 'metricas_clases.csv', list(clases[0]), clases)
        guardar_csv(carpeta / 'predicciones.csv', list(predicciones[0]), predicciones)
        guardar_json(carpeta / 'matrices.json', {'categorias': list(CATEGORIAS), 'matrices': {k: v.tolist() for k, v in matrices.items()}})
        guardar_matrices(carpeta, matrices)
        temporal_modelos = Path(temp_m) / 'modelos.joblib'
        guardar_modelos(modelos, temporal_modelos)
        guardar_json(carpeta / 'reproducibilidad.json', {'fase': 'F04', 'dataset_sha256': meta['dataset_sha256'],
            'python': meta['python'], 'versiones': meta['versiones'], 'semilla': SEMILLA, 'f03_sha256': huellas,
            'seleccion_f03': registro, 'entrenamiento': meta['particiones']['entrenamiento'],
            'prueba': meta['particiones']['prueba_reservada'], 'prueba_final_evaluada': True,
            'modelos_sha256': sha256(temporal_modelos)})
        if destino.exists() or ruta_modelos.exists():
            raise FileExistsError('Ya existen resultados finales o modelos.')
        temporal_modelos.rename(ruta_modelos)
        try:
            carpeta.rename(destino)
        except OSError:
            ruta_modelos.unlink()
            raise
    return resumen
