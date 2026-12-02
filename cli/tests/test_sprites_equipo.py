"""`assetgen sprites`: equipo, capas de equipo y de cuerpo, exagerar, colores_zona, render.igual_que (lectura/validacion del yaml, sin Blender).
Las pruebas con numpy (colores fijos por zona, medicion de uniones) se saltan si el python no lo tiene; con el de Blender:
  <Blender>/Contents/Resources/5.3/python/bin/python3.13 -m unittest tests.test_sprites_equipo"""
import json
import os
import sys
import tempfile
import unittest

from assetgen_cli import sprites as S
from assetgen_cli import yamlmini

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PIX = os.path.join(RAIZ, "blender", "pixelart")
EJEMPLO = os.path.join(RAIZ, "cli", "ejemplos", "sprites_equipo.yaml")

BASE = """personaje: p
nivel: base
modelo: m.glb
acciones:
  reposo: {poses_clave: 4}
  caminar: {poses_clave: 6}
"""


def val(extra, nivel="base"):
    return S.validar(yamlmini.yaml().safe_load((BASE.replace("nivel: base", "nivel: " + nivel)) + extra), "t.yaml")


class TestEquipo(unittest.TestCase):
    def test_ejemplo(self):
        c = S.cargar_config(EJEMPLO)
        self.assertEqual(c["nivel"], "base")
        self.assertEqual([e["nombre"] for e in c["equipo"]], ["macana", "escudo"])
        self.assertEqual(c["equipo"][0]["hueso"], "mano_r")
        self.assertIs(c["equipo"][0]["capa"], True)
        self.assertEqual(c["capas_cuerpo"], ["piernas", "torso", "brazos", "cabeza"])          # orden de pila
        self.assertEqual(c["exagerar"], {"cabeza": 1.25, "manos": 1.1, "equipo": 1.3})
        self.assertTrue(all(v.startswith("#") and len(v) == 7 for v in c["colores_zona"].values()))
        self.assertNotIn("/Users/", open(EJEMPLO).read())

    def test_valores_por_defecto(self):
        c = val("equipo:\n  - {nombre: lanza, glb: l.glb, hueso: mano_r}\n")
        e = c["equipo"][0]
        self.assertEqual((e["offset"], e["rot"], e["escala"], e["capa"], e["color"]), ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0, False, None))
        self.assertEqual((c["exagerar"], c["colores_zona"], c["capas_cuerpo"]), ({}, {}, []))
        self.assertIsNone(c["paleta_colores_yaml"])

    def test_capa_y_color(self):
        c = val("equipo:\n  - {nombre: a, glb: a.glb, hueso: cabeza, capa: true, color: 'AABBCC', escala: 2, offset: [0, 1, 0.5], rot: [90, 0, 0]}\n")
        e = c["equipo"][0]
        self.assertTrue(e["capa"])
        self.assertEqual((e["color"], e["escala"], e["offset"], e["rot"]), ("#aabbcc", 2.0, [0.0, 1.0, 0.5], [90.0, 0.0, 0.0]))

    def test_errores_equipo(self):
        casos = {
            "no es lista": "equipo: {nombre: a}\n",
            "sin nombre": "equipo:\n  - {glb: a.glb, hueso: mano_r}\n",
            "nombre con guion bajo": "equipo:\n  - {nombre: mi_arma, glb: a.glb, hueso: mano_r}\n",
            "nombre repetido": "equipo:\n  - {nombre: a, glb: a.glb, hueso: mano_r}\n  - {nombre: a, glb: b.glb, hueso: mano_l}\n",
            "sin glb": "equipo:\n  - {nombre: a, hueso: mano_r}\n",
            "sin hueso": "equipo:\n  - {nombre: a, glb: a.glb}\n",
            "clave rara": "equipo:\n  - {nombre: a, glb: a.glb, hueso: mano_r, peso: 3}\n",
            "offset corto": "equipo:\n  - {nombre: a, glb: a.glb, hueso: mano_r, offset: [0, 1]}\n",
            "rot no numerica": "equipo:\n  - {nombre: a, glb: a.glb, hueso: mano_r, rot: [0, x, 0]}\n",
            "escala cero": "equipo:\n  - {nombre: a, glb: a.glb, hueso: mano_r, escala: 0}\n",
            "color malo": "equipo:\n  - {nombre: a, glb: a.glb, hueso: mano_r, color: rojo}\n",
            "nombre como capa de cuerpo": "equipo:\n  - {nombre: torso, glb: a.glb, hueso: mano_r}\n",
        }
        for nombre, txt in casos.items():
            with self.subTest(nombre):
                with self.assertRaises(SystemExit):
                    val(txt)


class TestExagerarColoresCapas(unittest.TestCase):
    def test_exagerar(self):
        self.assertEqual(val("exagerar: {cabeza: 1.25, equipo: 2}\n")["exagerar"], {"cabeza": 1.25, "equipo": 2.0})
        for malo in ("exagerar: {piernas: 1.2}\n", "exagerar: {cabeza: 9}\n", "exagerar: {cabeza: 0.1}\n", "exagerar: {cabeza: x}\n", "exagerar: [1, 2]\n"):
            with self.subTest(malo):
                with self.assertRaises(SystemExit):
                    val(malo)

    def test_colores_zona(self):
        c = val("colores_zona:\n  '3': '#101010'\n  cabeza: d98a2b\n  escudo: '#8a5a2b'\n")
        self.assertEqual(c["colores_zona"], {"3": "#101010", "cabeza": "#d98a2b", "escudo": "#8a5a2b"})
        for malo in ("colores_zona:\n  '3': azul\n", "colores_zona:\n  '3': '#12345'\n", "colores_zona: [1, 2]\n"):
            with self.subTest(malo):
                with self.assertRaises(SystemExit):
                    val(malo)

    def test_capas_cuerpo(self):
        self.assertEqual(val("capas_cuerpo: [cabeza, piernas]\n")["capas_cuerpo"], ["piernas", "cabeza"])
        self.assertEqual(val("capas_cuerpo: cabeza, torso\n")["capas_cuerpo"], ["torso", "cabeza"])       # tambien como texto con comas
        for malo in ("capas_cuerpo: [cabeza, cola]\n", "capas_cuerpo: [cabeza, cabeza]\n"):
            with self.subTest(malo):
                with self.assertRaises(SystemExit):
                    val(malo)

    def test_paleta_colores(self):
        self.assertEqual(val("paleta_colores: 40\n")["paleta_colores_yaml"], 40)
        for malo in ("paleta_colores: 2\n", "paleta_colores: muchos\n"):
            with self.subTest(malo):
                with self.assertRaises(SystemExit):
                    val(malo)

    def test_render_igual_que(self):
        self.assertEqual(val("render:\n  alto: 80\n  igual_que: otro/render/comun/meta.json\n")["render"]["igual_que"], "otro/render/comun/meta.json")

    def test_godot_con_otros_modelos(self):
        c = val("godot: {nombre: D, demo_mover: true, con: {B: ../otro/salida_b}}\n")
        self.assertEqual(c["godot"]["con"], {"B": "../otro/salida_b"})

    def _jefe(self, extra):
        return S.validar(yamlmini.yaml().safe_load(BASE.replace("nivel: base", "nivel: jefe").replace("acciones:", "concepto: c.png\nacciones:") + extra), "t.yaml")

    def test_jefe_admite_equipo_sin_capa_exagerar_y_colores(self):
        c = self._jefe("equipo:\n  - {nombre: chimalli, glb: a.glb, hueso: mano_l, capa: false}\n  - {nombre: macana, glb: b.glb, hueso: mano_r, color: '#b39061'}\n"
                       "exagerar: {cabeza: 1.25}\ncolores_zona: {'1': '#ffffff', chimalli: '#aa0000'}\nacciones_extra: []\n")
        self.assertEqual([e["nombre"] for e in c["equipo"]], ["chimalli", "macana"])
        self.assertFalse(any(e["capa"] for e in c["equipo"]))
        self.assertEqual(c["exagerar"], {"cabeza": 1.25})
        self.assertEqual(c["colores_zona"]["chimalli"], "#aa0000")
        self.assertTrue(S.hay_equipo(c))
        self.assertEqual(S.colores_fijos_jefe(c), {"macana": "#b39061", "1": "#ffffff", "chimalli": "#aa0000"})     # color de prop + colores_zona (este manda)

    def test_jefe_rechaza_capas(self):
        for extra in ("equipo:\n  - {nombre: a, glb: a.glb, hueso: mano_r, capa: true}\n", "equipo:\n  - {nombre: a, glb: a.glb, hueso: mano_r, capa: si}\n",
                      "capas_cuerpo: [torso]\n"):
            with self.subTest(extra):
                with self.assertRaises(SystemExit) as cm:
                    self._jefe(extra)
                self.assertIn("nivel: jefe", str(cm.exception))
                self.assertIn("capa", str(cm.exception))
        with self.assertRaises(SystemExit):         # colores fijos y un archivo de rampas ya hechas se pisarian
            self._jefe("colores_zona: {'1': '#ffffff'}\nrampas: r.json\n")

    def test_jefe_admite_igual_que(self):        # acciones nuevas de un personaje ya redibujado: misma celda, pivote y escala
        c = self._jefe("render:\n  igual_que: x.json\n")
        self.assertEqual(c["render"]["igual_que"], "x.json")

    def test_base_sigue_admitiendo_capas(self):
        c = val("capas_cuerpo: [torso]\nequipo:\n  - {nombre: a, glb: a.glb, hueso: mano_r, capa: true}\n")
        self.assertEqual(c["capas_cuerpo"], ["torso"])
        self.assertTrue(c["equipo"][0]["capa"])

    def test_espejo_con_equipo_asimetrico(self):
        asim = self._jefe("equipo:\n  - {nombre: a, glb: a.glb, hueso: mano_l}\n  - {nombre: b, glb: b.glb, hueso: mano_r}\n")
        sim = self._jefe("equipo:\n  - {nombre: cresta, glb: a.glb, hueso: cabeza}\n")
        self.assertTrue(S.equipo_asimetrico(asim))
        self.assertFalse(S.equipo_asimetrico(sim))
        self.assertFalse(S.equipo_asimetrico(self._jefe("")))
        self.assertFalse(S.resolver_espejo("auto", None, None, asimetrico=True))      # auto + props en las manos: 8 direcciones, sin necesitar el chequeo
        self.assertFalse(S.resolver_espejo("auto", "auto", None, asimetrico=True))
        self.assertTrue(S.resolver_espejo("auto", "si", None, asimetrico=True))       # el si explicito se respeta
        self.assertTrue(S.resolver_espejo("si", None, None, asimetrico=True))
        self.assertTrue(S.resolver_espejo("auto", None, True))                        # sin equipo: como siempre
        with self.assertRaises(SystemExit):
            S.resolver_espejo("auto", None, None)

    def test_hay_equipo_y_blend_final(self):
        self.assertFalse(S.hay_equipo(val("")))
        for extra in ("exagerar: {manos: 1.1}\n", "capas_cuerpo: [torso]\n", "equipo:\n  - {nombre: a, glb: a.glb, hueso: mano_r}\n"):
            self.assertTrue(S.hay_equipo(val(extra)), extra)


class TestFirmasYInvalidacion(unittest.TestCase):
    def _P(self):
        d = tempfile.mkdtemp()

        class P:
            out = d

            def p(self, *a):
                return os.path.join(d, *a)
        return P()

    def test_firma_equipo(self):
        P = self._P()
        self.assertTrue(S.firma(P, "equipo", {}))                # sin equipo y sin corrida previa: nada que invalidar
        self.assertFalse(S.firma(P, "equipo", {"a": 1}))         # aparece equipo: invalida
        self.assertTrue(S.firma(P, "equipo", {"a": 1}))
        self.assertFalse(S.firma(P, "equipo", {"a": 2}))
        self.assertFalse(S.firma(P, "equipo", {}))               # se quito el equipo: invalida

    def test_firma_otras_primera_vez_no_invalida(self):
        P = self._P()
        self.assertTrue(S.firma(P, "post", {"x": 1}))            # corridas anteriores sin firma se consideran buenas
        self.assertFalse(S.firma(P, "post", {"x": 2}))

    def test_cfg_equipo_rutas_absolutas_y_glb_inexistente(self):
        d = tempfile.mkdtemp()
        open(os.path.join(d, "a.glb"), "wb").write(b"glTF")
        y = os.path.join(d, "s.yaml")
        open(y, "w").write(BASE + "capas_cuerpo: [torso]\nexagerar: {cabeza: 1.2}\nequipo:\n  - {nombre: a, glb: a.glb, hueso: mano_r, capa: true}\n")
        c = S.cargar_config(y)

        class P:
            cfg = c
        cfg = S.cfg_equipo(P)
        self.assertEqual(cfg["equipo"][0]["glb"], os.path.join(d, "a.glb"))
        self.assertEqual((cfg["capas_cuerpo"], cfg["exagerar"]), (["torso"], {"cabeza": 1.2}))
        os.remove(os.path.join(d, "a.glb"))
        with self.assertRaises(SystemExit):
            S.cfg_equipo(P)


try:
    import numpy as np
except ImportError:          # el python del CLI no trae numpy: estas pruebas corren con el de Blender
    np = None


@unittest.skipIf(np is None, "sin numpy (correr con el python de Blender)")
class TestNumpy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, PIX)
        import dibujado as D
        import postproceso_sprites as PP
        import unir_capas as U
        cls.D, cls.PP, cls.U = D, PP, U

    ZONAS = [{"id": 0, "color": "#523420", "region": "pierna"}, {"id": 1, "color": "#251c19", "region": "brazo"},
             {"id": 2, "color": "#c4a269", "region": "equipo:escudo", "nombre": "escudo.borde"},
             {"id": 3, "color": "#ce5950", "region": "equipo:escudo", "nombre": "escudo.cara"}]

    def test_resolver_forzados(self):
        r = self.PP.resolver_forzados({"0": "#ffffff", "brazo": "#000000", "escudo": "#123456", "escudo.cara": "#abcdef"}, self.ZONAS)
        self.assertEqual(r[0], "#ffffff")
        self.assertEqual(r[1], "#000000")
        self.assertEqual(r[2], "#123456")
        self.assertEqual(r[3], "#abcdef")                           # la clave de prop y la de zona coinciden: gana la ultima del mapa
        with self.assertRaises(SystemExit):
            self.PP.resolver_forzados({"cola": "#000000"}, self.ZONAS)

    def test_rampa_forzada_ordena_luminosidad_y_conserva_base(self):
        base = np.array([0.7, 0.08, 0.1])
        s, b, l, o = self.D.rampa_forzada(base)
        self.assertTrue(np.allclose(b, base))
        self.assertLess(s[0], b[0])
        self.assertGreater(l[0], b[0])
        self.assertLess(o[0], s[0])

    def _par(self, desplazado):
        """Dos 'modelos' con torso arriba y piernas abajo; en B las piernas empiezan `desplazado` filas mas abajo (costura desplazada)."""
        def modelo(corte):
            torso = np.zeros((20, 20), bool)
            torso[2:corte, 5:15] = True
            piernas = np.zeros((20, 20), bool)
            piernas[corte:19, 6:14] = True
            return torso, piernas
        return modelo(10), modelo(10 + desplazado)

    def test_medicion_de_union(self):
        (tA, pA), (tB, pB) = self._par(0)
        d0 = self.U.union(tA, pA)
        self.assertTrue(d0.any())
        same = self.U.dist_cheb(np.argwhere(d0), np.argwhere(self.U.union(tB, pB)))
        self.assertEqual(float(same.max()), 0.0)
        (tA, pA), (tB, pB) = self._par(3)
        dd = self.U.dist_cheb(np.argwhere(self.U.union(tA, pA)), np.argwhere(self.U.union(tB, pB)))
        self.assertEqual(float(dd.max()), 3.0)

    def test_huecos_rodeados(self):
        opaco = np.zeros((12, 12), bool)
        opaco[2:5, 2:10] = True
        opaco[7:10, 2:10] = True
        vacio = ~opaco
        h = self.U.rodeado(vacio, opaco)
        self.assertTrue(h[5:7, 3:9].all())          # la rendija entre los dos bloques (2 px de alto) esta rodeada
        self.assertFalse(h[0, 0])
        self.assertFalse(h[11, 11])

    def test_veredicto(self):
        self.assertEqual(self.U.veredicto({"desplaz_medio": 0.5, "huecos_por_frame": 0.0}), "ok")
        self.assertEqual(self.U.veredicto({"desplaz_medio": 1.5, "huecos_por_frame": 2.0}), "justo")
        self.assertEqual(self.U.veredicto({"desplaz_medio": 3.0, "huecos_por_frame": 9.0}), "mal")


class TestGodotExport(unittest.TestCase):
    """godot_export.py es python puro: constantes de las ranuras y orden de teclas."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, PIX)
        import godot_export as G
        cls.G = G

    def _sh(self, nombres):
        return {"celda": [10, 10], "pivote": [5, 8], "capas_solo": True,
                "capas": [{"nombre": n, "carpeta": "capa_" + n, "orden": i} for i, n in enumerate(nombres)]}

    def test_teclas_y_pila(self):
        sh = self._sh(["piernas", "torso", "brazos", "cabeza", "macana", "escudo"])
        consts, hay, teclas = self.G.consts_capas({"A": sh, "B": sh})
        self.assertTrue(hay)
        self.assertEqual(teclas, ["cabeza", "torso", "brazos", "piernas", "macana", "escudo"])        # 1-6 como pide el juego
        self.assertIn('const SLOTS_Z := ["piernas", "torso", "brazos", "cabeza", "macana", "escudo"]', consts)
        self.assertIn('"torso": ["A", "B"]', consts)               # una ranura puede rotar entre modelos
        self.assertIn("const SOLO_CAPAS := true", consts)

    def test_sin_capas(self):
        consts, hay, teclas = self.G.consts_capas({"V": {"celda": [10, 10], "pivote": [5, 8]}})
        self.assertFalse(hay)
        self.assertEqual(teclas, [])
        self.assertIn("const SOLO_CAPAS := false", consts)

    def test_variantes_parciales(self):
        a = self._sh(["torso", "cabeza"])
        b = self._sh(["torso"])
        consts, _, _ = self.G.consts_capas({"A": a, "B": b})
        self.assertIn('"cabeza": ["A"]', consts)
        self.assertIn('"torso": ["A", "B"]', consts)

    def test_gdscript_sin_llaves_sin_cerrar(self):
        for plantilla in (self.G.SCRIPT, self.G.SCRIPT_MOVER):
            self.assertIn("{capas_consts}", plantilla)
            self.assertIn("{capas_funcs}", plantilla)


if __name__ == "__main__":
    unittest.main()
