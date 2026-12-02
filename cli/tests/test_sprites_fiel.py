"""Modo fiel de `assetgen sprites ensamblar` (`posproceso: {modo: fiel}`, redibujo_fiel.py): validacion del yaml, paleta comun, reduccion por area, limpieza suave."""
import os
import sys
import unittest

from assetgen_cli import sprites as S
from assetgen_cli import yamlmini

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(RAIZ, "blender", "pixelart"))
try:
    import numpy as np
    import redibujo_fiel as F
    import _comun as C
except ImportError:      # sin numpy: solo la validacion del yaml
    np = None

BASE = "personaje: p\nmodelo: m.glb\nconcepto: c.png\nacciones:\n  reposo: {poses_clave: 4}\n"


def _val(extra):
    return S.validar(yamlmini.yaml().safe_load(BASE + extra), "t.yaml")


class ValidarFiel(unittest.TestCase):
    def test_modo_y_opciones(self):
        c = _val("posproceso: {modo: fiel, fiel: {colores: 24, nitidez: 0.2, carpeta: prueba}}\n")
        self.assertEqual(c["posproceso"]["modo"], "fiel")
        self.assertEqual(c["posproceso"]["fiel"]["colores"], 24)

    def test_modo_invalido(self):
        with self.assertRaises(SystemExit):
            _val("posproceso: {modo: raro}\n")

    def test_clave_fiel_desconocida(self):
        with self.assertRaises(SystemExit):
            _val("posproceso: {modo: fiel, fiel: {inventada: 1}}\n")

    def test_sin_modo_es_actual(self):
        self.assertEqual(_val("")["posproceso"], {})


@unittest.skipIf(np is None, "sin numpy")
class NucleoFiel(unittest.TestCase):
    def setUp(self):
        self.args = F.construir_parser().parse_args(["--layout", "x"])

    def test_paleta_comun_conserva_el_raro(self):
        """Un color raro pero distinto (ojo turquesa) no lo traga el pelaje dominante."""
        rng = np.random.default_rng(1)
        a = np.full((60, 60, 3), (200, 100, 30), np.uint8)       # pelaje
        a[:5, :5] = (20, 20, 30)                                  # roseta
        a[10:12, 10:12] = (63, 193, 201)                          # ojo turquesa: 4 px de 3600
        bg = np.zeros((60, 60), bool)
        pal, info = F.construir_paleta([F.muestrear(a, bg, 1)] * 3, self.args)
        lab = C.srgb_a_oklab(pal)
        ojo = C.srgb_a_oklab(np.array([[63, 193, 201]]) / 255.0)[0]
        self.assertLess(np.sqrt(((lab - ojo) ** 2).sum(1)).min(), 0.04)
        self.assertLessEqual(len(pal), self.args.max_colores)

    def test_promedio_por_area(self):
        rgb = np.zeros((8, 8, 3), np.uint8)
        rgb[:, :4] = 255
        bg = np.zeros((8, 8), bool)
        bg[:, 6:] = True
        ex = np.array([0, 4, 8]); ey = np.array([0, 8])
        media, cov = F.promedio_area(rgb, bg, ex, ey)
        self.assertAlmostEqual(float(cov[0, 0]), 1.0)
        self.assertAlmostEqual(float(cov[0, 1]), 0.5)
        self.assertGreater(float(media[0, 0, 0]), 0.99)          # L del blanco
        self.assertLess(float(media[0, 1, 0]), 0.01)             # L del negro

    def test_racimos_absorbe_ruido_y_conserva_detalle(self):
        lab = C.srgb_a_oklab(np.array([[0.8, 0.4, 0.1], [0.78, 0.42, 0.1], [0.05, 0.05, 0.07]]))
        idx = np.zeros((9, 9), np.int16)
        idx[2, 2] = 1                                             # tono casi igual: ruido
        idx[6, 6] = 2                                             # negro sobre naranja: ojo/roseta
        out = F.racimos_suaves(idx, lab, 3, 0.07)
        self.assertEqual(int(out[2, 2]), 0)
        self.assertEqual(int(out[6, 6]), 2)

    def test_contorno_falta_no_duplica_borde_oscuro(self):
        lab = C.srgb_a_oklab(np.array([[0.05, 0.05, 0.07], [0.8, 0.4, 0.1]]))
        idx = np.full((7, 7), -1, np.int16)
        idx[2:5, 2:5] = 1
        idx[2, 2:5] = 0                                           # borde superior ya oscuro
        out = F.contorno_fiel(idx, lab, 0.45, "falta")
        self.assertEqual(int(out[1, 3]), -1)                      # sin segundo contorno arriba
        self.assertGreaterEqual(int(out[3, 1]), 0)                # contorno donde el borde es claro
        out2 = F.contorno_fiel(idx, lab, 0.45, "vecino")
        self.assertGreaterEqual(int(out2[1, 3]), 0)


if __name__ == "__main__":
    unittest.main()
