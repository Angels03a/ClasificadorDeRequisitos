import re

MAPA_CATEGORIAS = {
    'F': 'funcional',
    'SE': 'seguridad',
    'PE': 'rendimiento',
    'US': 'usabilidad',
    'SC': 'escalabilidad',
}
CATEGORIAS = tuple(MAPA_CATEGORIAS.values())
LONGITUD_MAXIMA = 1000


def normalizar_texto(texto: str) -> str:
    texto = texto.lower().strip()
    texto = re.sub(r'[^\w\s]', ' ', texto)
    return ' '.join(texto.split())


def validar_requisito(texto: str) -> None:
    if len(texto) > LONGITUD_MAXIMA:
        raise ValueError('El requisito no debe superar 1000 caracteres.')
    if not any(caracter.isalpha() for caracter in texto):
        raise ValueError('Escribe un requisito que contenga palabras.')
