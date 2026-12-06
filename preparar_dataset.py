import csv
from collections import Counter, defaultdict
from pathlib import Path

from auditar_dataset import leer_archivo
from clasificador.texto import normalizar_texto

RAIZ = Path(__file__).resolve().parent
RUTA_ORIGINAL = RAIZ / "datos" / "original" / "nfr.txt"
RUTA_PROCESADA = RAIZ / "datos" / "procesados" / "requisitos.csv"

CATEGORIAS = {
    "F": "funcional",
    "SE": "seguridad",
    "PE": "rendimiento",
    "US": "usabilidad",
    "SC": "escalabilidad",
}


def limpiar_registros(registros):
    grupos = defaultdict(list)

    for etiqueta, texto in registros:
        clave = normalizar_texto(texto)
        grupos[clave].append((etiqueta, texto))

    registros_limpios = []
    descartados = Counter()

    for grupo in grupos.values():
        etiquetas = {etiqueta for etiqueta, _ in grupo}

        if len(etiquetas) > 1:
            descartados["contradictorios"] += len(grupo)
            continue

        etiqueta, texto = grupo[0]

        descartados["duplicados"] += len(grupo) - 1

        if etiqueta not in CATEGORIAS:
            descartados["fuera_del_alcance"] += 1
            continue

        registros_limpios.append(
            (texto, CATEGORIAS[etiqueta])
        )

    return registros_limpios, descartados


def validar_registros(registros):
    distribucion = Counter(
        categoria for _, categoria in registros
    )

    if set(distribucion) != set(CATEGORIAS.values()):
        raise ValueError("Faltan categorias requeridas.")

    textos = [
        normalizar_texto(texto)
        for texto, _ in registros
    ]

    if len(textos) != len(set(textos)):
        raise ValueError("Persisten textos duplicados.")

    if any(not texto for texto in textos):
        raise ValueError("Existen textos vacios.")

    if any(len(texto) > 1000 for texto, _ in registros):
        raise ValueError("Existen requisitos demasiado largos.")


def guardar_dataset(registros, ruta):
    ruta.parent.mkdir(parents=True, exist_ok=True)

    with ruta.open(
        "w", encoding="utf-8", newline=""
    ) as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["texto", "categoria"])
        escritor.writerows(registros)


def mostrar_resultados(originales, limpios, descartados):
    distribucion = Counter(
        categoria for _, categoria in limpios
    )

    print("\n=== RESULTADOS DE LIMPIEZA ===")
    print(f"Registros originales: {len(originales)}")
    print(f"Duplicados descartados: {descartados['duplicados']}")
    print(f"Registros contradictorios: {descartados['contradictorios']}")
    print(f"Fuera del alcance: {descartados['fuera_del_alcance']}")
    print(f"Registros finales: {len(limpios)}")

    print("\nDistribucion final:")

    for categoria, cantidad in distribucion.most_common():
        porcentaje = cantidad / len(limpios) * 100
        print(f"{categoria:15} {cantidad:4} ({porcentaje:.2f}%)")


def main():
    originales = leer_archivo(RUTA_ORIGINAL)
    limpios, descartados = limpiar_registros(originales)

    validar_registros(limpios)

    if len(originales) != len(limpios) + sum(descartados.values()):
        raise ValueError("El conteo de registros no coincide.")

    guardar_dataset(limpios, RUTA_PROCESADA)
    mostrar_resultados(originales, limpios, descartados)

    print(f"\nDataset generado: {RUTA_PROCESADA}")
    print("Preparacion finalizada correctamente.")


if __name__ == "__main__":
    main()
