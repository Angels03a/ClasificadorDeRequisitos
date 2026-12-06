import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from auditar_dataset import leer_archivo
from preparar_dataset import limpiar_registros, validar_registros


class PruebasPreparacionDataset(unittest.TestCase):

    def test_elimina_duplicados_normalizados(self):
        registros = [
            ("F", "The system shall register users."),
            ("F", "THE SYSTEM SHALL REGISTER USERS!")
        ]

        limpios, descartados = limpiar_registros(registros)

        self.assertEqual(len(limpios), 1)
        self.assertEqual(descartados["duplicados"], 1)

    def test_elimina_etiquetas_contradictorias(self):
        registros = [
            ("F", "The system shall authenticate users."),
            ("SE", "The system shall authenticate users.")
        ]

        limpios, descartados = limpiar_registros(registros)

        self.assertEqual(limpios, [])
        self.assertEqual(descartados["contradictorios"], 2)

    def test_contradiccion_fuera_del_alcance(self):
        registros = [
            ("F", "The application shall be available."),
            ("A", "The application shall be available.")
        ]

        limpios, descartados = limpiar_registros(registros)

        self.assertEqual(limpios, [])
        self.assertEqual(descartados["contradictorios"], 2)

    def test_filtra_categorias_no_admitidas(self):
        registros = [
            ("F", "The system shall create reports."),
            ("LF", "The application shall use blue buttons."),
            ("SC", "The system shall support additional users.")
        ]

        limpios, descartados = limpiar_registros(registros)

        self.assertEqual(len(limpios), 2)
        self.assertEqual(descartados["fuera_del_alcance"], 1)
        self.assertEqual(limpios[0][1], "funcional")
        self.assertEqual(limpios[1][1], "escalabilidad")

    def test_conserva_dos_puntos_en_el_texto(self):
        with TemporaryDirectory() as directorio:
            ruta = Path(directorio) / "requisitos.txt"

            ruta.write_text(
                "PE:Response time: 2 seconds.",
                encoding="utf-8"
            )

            registros = leer_archivo(ruta)

        self.assertEqual(
            registros,
            [("PE", "Response time: 2 seconds.")]
        )

    def test_rechaza_dataset_incompleto(self):
        registros = [
            ("The system shall create reports.", "funcional")
        ]

        with self.assertRaises(ValueError):
            validar_registros(registros)


if __name__ == "__main__":
    unittest.main()
