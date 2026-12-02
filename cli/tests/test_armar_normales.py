"""armar_normales.py (hito 5b de luz): normales `_n.png` desde el pase zn, sin tocar el color. Necesita numpy (python de Blender o python3.13 con numpy):
  python3.13 -m unittest tests.test_armar_normales"""
import json
import os
import sys
import tempfile
import unittest

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(RAIZ, "blender", "pixelart"))

try:
    import numpy as np
    import armar_normales as AN
    import _comun as C
except ImportError:
    np = None


def zn_plano(h, w, nx, ny, rect):
    """Celda zn con una region opaca de normal constante (nx, ny)."""
    z = np.zeros((h, w, 4), np.uint8)
    y0, y1, x0, x1 = rect
    z[y0:y1, x0:x1] = (0, round((nx * 0.5 + 0.5) * 255), round((ny * 0.5 + 0.5) * 255), 255)
    return z


@unittest.skipIf(np is None, "sin numpy")
class ArmarNormales(unittest.TestCase):
    def test_voltear_zn_niega_nx_y_voltea(self):
        z = zn_plano(6, 8, 0.6, 0.2, (1, 5, 1, 4))
        v = AN.voltear_zn(z)
        n0, v0 = AN.normales_de_zn(z)
        n1, v1 = AN.normales_de_zn(v)
        self.assertTrue(np.array_equal(v1, v0[:, ::-1]))
        m = v1
        self.assertTrue(np.allclose(n1[m][:, 0], -n0[v0][:, 0], atol=0.01))
        self.assertTrue(np.allclose(n1[m][:, 1], n0[v0][:, 1], atol=0.01))

    def test_nz_nunca_negativa_y_unitaria(self):
        z = zn_plano(4, 4, 0.9, 0.9, (0, 4, 0, 4))      # nx^2 + ny^2 > 1: se recorta, nz = 0
        n, v = AN.normales_de_zn(z)
        self.assertTrue((n[..., 2] >= 0).all())
        out = AN.empaquetar(n, np.full((4, 4), 255, np.uint8))
        self.assertTrue((out[..., 2] >= 127).all())

    def test_contorno_relleno_por_vecino_y_hacia_fuera(self):
        z = zn_plano(9, 9, 0.0, 0.0, (3, 6, 3, 6))
        n, val = AN.normales_de_zn(z)
        obj = np.zeros((9, 9), bool)
        obj[2:7, 2:7] = True                              # el color tiene 1 px mas que el 3D
        n2, puestos = AN.rellenar_contorno(n, val, obj)
        self.assertEqual(int(puestos.sum()), 25 - 9)
        self.assertTrue((n2[2, 4, 1] > 0.3))               # borde de arriba: ny > 0 (y arriba)
        self.assertTrue((n2[4, 6, 0] > 0.3))               # borde derecho: nx > 0
        self.assertTrue((n2[4, 2, 0] < -0.3))              # borde izquierdo: nx < 0
        self.assertTrue((n2[6, 4, 1] < -0.3))              # borde de abajo: ny < 0
        self.assertTrue((n2[..., 2] >= 0).all())

    def test_hoja_alfa_igual_al_color_y_espejo(self):
        W, H = 8, 8
        with tempfile.TemporaryDirectory() as d:
            for dd, nx in (("e", 0.5), ("se", 0.3)):
                os.makedirs(os.path.join(d, "zn"), exist_ok=True)
                C.escribir_png(os.path.join(d, "zn", f"x_{dd}_000.png"), zn_plano(H, W, nx, 0.1, (2, 6, 2, 6)))
            color = np.zeros((8 * H, W, 4), np.uint8)
            filas = {dd: i for i, dd in enumerate(["s", "se", "e", "ne", "n", "nw", "w", "sw"])}
            for dd in ("e", "se", "w", "sw"):
                color[filas[dd] * H + 1:filas[dd] * H + 7, 1:7] = (200, 100, 50, 255)
            a = {"filas": filas, "frames": 1}
            hoja, est, _emi = AN.hoja_normales(color, a, W, H, lambda dd, k: os.path.join(d, "zn", f"x_{dd}_{k:03d}.png"), True)
            self.assertTrue(np.array_equal(hoja[..., 3], color[..., 3]))
            self.assertEqual(est["espejadas"], 2)
            ne = hoja[filas["e"] * H + 4, 3, :3].astype(int)
            nw = hoja[filas["w"] * H + 4, 4, :3].astype(int)          # el volteo de la columna 3 es la 4
            self.assertGreater(ne[0], 128)                             # e: nx > 0
            self.assertLess(nw[0], 128)                                # w (espejada): nx < 0
            self.assertLessEqual(abs((ne[0] - 127.5) + (nw[0] - 127.5)), 2)
            self.assertEqual(ne[1], nw[1])                             # ny igual
            ang = hoja[filas["w"] * H + 0, 0]
            self.assertEqual(ang[3], 0)

    def test_sin_espejo_las_faltantes_quedan_sin_normal(self):
        W, H = 8, 8
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "zn"))
            C.escribir_png(os.path.join(d, "zn", "x_e_000.png"), zn_plano(H, W, 0.5, 0.1, (2, 6, 2, 6)))
            color = np.zeros((8 * H, W, 4), np.uint8)
            filas = {dd: i for i, dd in enumerate(["s", "se", "e", "ne", "n", "nw", "w", "sw"])}
            color[filas["w"] * H + 1:filas["w"] * H + 7, 1:7] = (1, 2, 3, 255)
            hoja, est, _emi = AN.hoja_normales(color, {"filas": filas, "frames": 1}, W, H, lambda dd, k: os.path.join(d, "zn", f"x_{dd}_{k:03d}.png"), False)
            self.assertEqual(est["sin_zn"], 1)
            self.assertEqual(int(hoja[..., 3].sum()), int(color[..., 3].sum()))

    def test_layout_fuerza_el_espejo_aunque_exista_el_zn_de_w(self):
        """Enemigos con redibujo: el color de w es el volteo del color de e, asi que la normal de w sigue a e (volteada) y no a su zn propio."""
        W, H = 8, 8
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "zn"))
            C.escribir_png(os.path.join(d, "zn", "x_e_000.png"), zn_plano(H, W, 0.5, 0.1, (2, 6, 2, 6)))
            C.escribir_png(os.path.join(d, "zn", "x_w_000.png"), zn_plano(H, W, 0.5, 0.1, (2, 6, 2, 6)))   # un w "real" con el MISMO signo: no debe usarse
            color = np.zeros((8 * H, W, 4), np.uint8)
            filas = {dd: i for i, dd in enumerate(["s", "se", "e", "ne", "n", "nw", "w", "sw"])}
            for dd in ("e", "w"):
                color[filas[dd] * H + 2:filas[dd] * H + 6, 2:6] = (1, 2, 3, 255)
            ruta = lambda dd, k: os.path.join(d, "zn", f"x_{dd}_{k:03d}.png")
            hoja, est, _ = AN.hoja_normales(color, {"filas": filas, "frames": 1}, W, H, ruta, True, ["s", "se", "e", "ne", "n"])
            self.assertEqual(est["espejadas"], 1)
            self.assertLess(int(hoja[filas["w"] * H + 3, 3, 0]), 128)          # w: nx < 0 (volteo de e)
            hoja2, est2, _ = AN.hoja_normales(color, {"filas": filas, "frames": 1}, W, H, ruta, True)
            self.assertGreater(int(hoja2[filas["w"] * H + 3, 3, 0]), 128)      # sin layout se usaria el zn de w

    def test_emision_zona_dilatada_y_solo_color_calido(self):
        W, H = 12, 12
        z = zn_plano(H, W, 0.0, 0.0, (2, 10, 2, 10))
        z[5:7, 5:7, 0] = 9 * 4 + 1                                   # zona 9 (ojo) 2x2
        color = np.zeros((H, W, 4), np.uint8)
        color[2:10, 2:10] = (60, 60, 100, 255)                       # piel fria
        color[5:7, 5:7] = (235, 185, 77, 255)                        # brasa
        color[5, 8] = (235, 185, 77, 255)                            # a 2 px de la zona: cuenta (deriva del redibujo)
        color[9, 9] = (235, 185, 77, 255)                            # lejos de la zona: no
        color[4, 4] = (220, 205, 180, 255)                           # hueso claro junto a la zona: no (no es calido vivo)
        e, n = AN.emision_celda(color, z, {9: 1.0}, 2)
        self.assertEqual(n, 5)
        self.assertEqual(int(e[5, 5, 3]), 255)
        self.assertEqual(tuple(e[5, 5, :3]), (235, 185, 77))
        self.assertEqual(int(e[9, 9, 3]), 0)
        self.assertEqual(int(e[4, 4, 3]), 0)
        e2, n2 = AN.emision_celda(color, z, {6: 1.0}, 2)             # otra zona: nada
        self.assertEqual(n2, 0)

    def test_emision_fria_solo_turquesa_en_zona_fria(self):
        W, H = 12, 12
        z = zn_plano(H, W, 0.0, 0.0, (2, 10, 2, 10))
        z[5:7, 5:7, 0] = 10 * 4 + 1                                  # zona 10 (joya) 2x2
        color = np.zeros((H, W, 4), np.uint8)
        color[2:10, 2:10] = (60, 60, 130, 255)                       # piel morada: no
        color[5:7, 5:7] = (70, 204, 207, 255)                        # turquesa vivo
        color[5, 4] = (235, 185, 77, 255)                            # calido junto a la joya: no (zona fria)
        em, fr = AN.leer_emisivo("9:1.0,10f:0.5")
        self.assertEqual(em, {9: 1.0, 10: 0.5})
        self.assertEqual(fr, {10})
        e, n = AN.emision_celda(color, z, em, 2, fr)
        self.assertEqual(n, 4)
        self.assertEqual(int(e[5, 5, 3]), round(0.5 * 255))
        self.assertEqual(int(e[5, 4, 3]), 0)
        self.assertEqual(int(e[3, 3, 3]), 0)
        e2, n2 = AN.emision_celda(color, z, {10: 0.5}, 2)            # sin `f`: la zona es calida; el turquesa no cuenta
        self.assertEqual(int(e2[5, 5, 3]), 0)
        self.assertEqual(n2, 1)                                      # solo el pixel calido junto a la joya


if __name__ == "__main__":
    unittest.main()
