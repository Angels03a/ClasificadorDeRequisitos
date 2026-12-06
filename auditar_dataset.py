from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from clasificador.texto import normalizar_texto

RUTA_ORIGINAL = Path(__file__).resolve().parent / "datos" / "original"

ETIQUETAS_VALIDAS = {
    "F", "A", "FT", "L", "LF", "MN",
    "O", "PE", "PO", "SC", "SE", "US"
}

CATEGORIAS_CANDIDATAS = ("F", "SE", "PE", "US", "SC")


def leer_archivo(ruta):
    try:
        contenido = ruta.read_text(encoding="utf-8-sig")
        codificacion = "UTF-8"
    except UnicodeDecodeError:
        contenido = ruta.read_text(encoding="cp1252")
        codificacion = "CP1252"

    registros = []
    vacios = 0
    invalidos = []

    for numero, linea in enumerate(contenido.splitlines(), start=1):
        if not linea.strip():
            vacios += 1
            continue

        etiqueta, separador, texto = linea.partition(":")
        etiqueta = etiqueta.strip()
        texto = texto.strip()

        if (
            not separador
            or etiqueta not in ETIQUETAS_VALIDAS
            or not any(caracter.isalpha() for caracter in texto)
        ):
            invalidos.append(numero)
            continue

        registros.append((etiqueta, texto))

    print(f"\nArchivo: {ruta.name}")
    print(f"Codificacion: {codificacion}")
    print(f"Lineas totales: {len(contenido.splitlines())}")
    print(f"Lineas vacias: {vacios}")
    print(f"Lineas invalidas: {len(invalidos)}")
    print(f"Numeros de lineas invalidas: {invalidos}")
    print(f"Registros validos: {len(registros)}")

    return registros


def agrupar_textos(registros):
    grupos = defaultdict(list)

    for etiqueta, texto in registros:
        grupos[normalizar_texto(texto)].append(etiqueta)

    return grupos


def auditar_registros(registros):
    if not registros:
        print("No hay registros validos.")
        return

    distribucion = Counter(
        etiqueta for etiqueta, _ in registros
    )

    print("\nDistribucion de categorias:")

    for etiqueta, cantidad in distribucion.most_common():
        porcentaje = cantidad / len(registros) * 100
        print(f"{etiqueta:4} {cantidad:4} ({porcentaje:.2f}%)")

    grupos = agrupar_textos(registros)

    duplicados_exactos = (
        len(registros) - len(set(registros))
    )

    duplicados_normalizados = (
        len(registros) - len(grupos)
    )

    contradictorios = sum(
        len(set(etiquetas)) > 1
        for etiquetas in grupos.values()
    )

    longitudes = [
        len(texto) for _, texto in registros
    ]

    print(f"\nDuplicados exactos: {duplicados_exactos}")
    print(f"Repeticiones normalizadas: {duplicados_normalizados}")
    print(f"Textos con etiquetas contradictorias: {contradictorios}")

    print(f"Longitud minima: {min(longitudes)} caracteres")
    print(f"Longitud maxima: {max(longitudes)} caracteres")
    print(f"Longitud promedio: {mean(longitudes):.2f} caracteres")

    mayores = sum(longitud > 1000 for longitud in longitudes)
    print(f"Requisitos mayores de 1000 caracteres: {mayores}")

    print("\nCategorias candidatas:")

    for etiqueta in CATEGORIAS_CANDIDATAS:
        print(f"{etiqueta}: {distribucion[etiqueta]}")

    total = sum(
        distribucion[etiqueta]
        for etiqueta in CATEGORIAS_CANDIDATAS
    )

    print(f"Total de las cinco categorias: {total}")


def auditar_solapamiento(principal, prueba):
    grupos_principal = agrupar_textos(principal)
    grupos_prueba = agrupar_textos(prueba)

    comunes = grupos_principal.keys() & grupos_prueba.keys()

    contradictorios = sum(
        len(set(grupos_principal[texto] + grupos_prueba[texto])) > 1
        for texto in comunes
    )

    print("\n=== SOLAPAMIENTO ENTRE ARCHIVOS ===")
    print(f"Textos normalizados compartidos: {len(comunes)}")
    print(f"Textos compartidos con etiquetas distintas: {contradictorios}")


def main():
    print("=== AUDITORIA DEL DATASET ORIGINAL ===")

    principal = leer_archivo(RUTA_ORIGINAL / "nfr.txt")
    auditar_registros(principal)

    prueba = leer_archivo(RUTA_ORIGINAL / "test.txt")
    auditar_registros(prueba)

    auditar_solapamiento(principal, prueba)

    print("\n=== AUDITORIA FINALIZADA ===")


if __name__ == "__main__":
    main()
