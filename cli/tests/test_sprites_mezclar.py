"""Mezclar capas de modelos distintos: igualdad de celda/pivote/frames (`render.igual_que`), compat_hojas, `unir` por indice (con --base) y `mezclar`.
compat_hojas, la validacion del yaml y godot_export son python puro; unir y mezclar necesitan numpy (python de Blender):
  <Blender>/Contents/Resources/5.3/python/bin/python3.13 -m unittest tests.test_sprites_mezclar"""
import json
import os
import sys
import tempfile
import unittest

from assetgen_cli import sprites as S
from assetgen_cli import yamlmini

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PIX = os.path.join(RAIZ, "blender", "pixelart")
sys.path.insert(0, PIX)
import compat_hojas as CH  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None

DIRS = ["s", "se", "e", "ne", "n", "nw", "w", "sw"]
PILA = ["piernas", "torso", "brazos", "cabeza"]
FRAMES = {"reposo": 2, "caminar": 3}


def sheets(celda=(8, 10), pivote=(4, 8), frames=None, extra=None, capa=False):
    frames = frames or FRAMES
    acc = {}
    for a, n in frames.items():
        acc[a] = {"archivo": a + ".png", "frames": n, "ancho": celda[0] * n, "alto": celda[1] * 8, "filas": {d: i for i, d in enumerate(DIRS)},
                  "loop": True, "duracion": [1.0] * n}
    sh = {"celda": list(celda), "pivote": list(pivote), "direcciones": DIRS, "acciones": acc, "fps": 12.0}
    if not capa:
        sh["capas"] = [{"nombre": c, "carpeta": "capa_" + c, "orden": i} for i, c in enumerate(PILA)]
    sh.update(extra or {})
    return sh


def escribir_modelo(raiz, nombre, sh, lista_frames=None, celdas=None):
    """<raiz>/<nombre>/hojas_base con sheets.json (cuerpo + capas) y render/comun/meta.json; `celdas` = {capa: {accion: array bool (H*8, W*n)}} para los png."""
    salida = os.path.join(raiz, nombre)
    hojas = os.path.join(salida, "hojas_base")
    os.makedirs(hojas)
    json.dump(sh, open(os.path.join(hojas, "sheets.json"), "w"))
    for c in PILA:
        d = os.path.join(hojas, "capa_" + c)
        os.makedirs(d)
        shc = sheets(celda=sh["celda"], pivote=sh["pivote"], frames={a: v["frames"] for a, v in sh["acciones"].items()}, capa=True)
        json.dump(shc, open(os.path.join(d, "sheets.json"), "w"))
    if lista_frames is not None:
        os.makedirs(os.path.join(salida, "render", "comun"))
        json.dump({"acciones": {a: {"lista_frames": f} for a, f in lista_frames.items()}}, open(os.path.join(salida, "render", "comun", "meta.json"), "w"))
    return hojas


class TestCompat(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.r = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    n = 0

    def par(self, **b):
        TestCompat.n += 1
        a = escribir_modelo(self.r, "a%d" % self.n, sheets(), {"reposo": [0, 5], "caminar": [0, 3, 6]})
        sh_b = sheets(**{k: v for k, v in b.items() if k in ("celda", "pivote", "frames")})
        bb = escribir_modelo(self.r, "b%d" % self.n, sh_b, b.get("lista", {"reposo": [0, 5], "caminar": [0, 3, 6]}))
        return {"A": CH.cargar(a), "B": CH.cargar(bb)}

    def test_iguales(self):
        m = self.par()
        self.assertEqual(CH.problemas(m), [])
        CH.exigir({"A": m["A"]})          # un solo modelo: nada que comparar

    def test_pivote_1px_distinto_falla(self):
        m = self.par(pivote=(4, 9))          # el caso de ichcahuipilli: pivote [64,77] contra [64,76]
        p = CH.problemas(m)
        self.assertTrue(any("pivote" in x for x in p), p)
        with self.assertRaises(SystemExit):
            CH.exigir(m)

    def test_celda_distinta_falla(self):
        p = CH.problemas(self.par(celda=(7, 9), pivote=(3, 7)))        # el caso del aguila: celda y pivote menores
        self.assertTrue(any(x.startswith("celda") for x in p) and any(x.startswith("pivote") for x in p), p)

    def test_frames_distintos_en_cantidad_o_instante(self):
        self.assertTrue(CH.problemas(self.par(frames={"reposo": 2, "caminar": 4})))
        p = CH.problemas(self.par(lista={"reposo": [0, 5], "caminar": [0, 3, 7]}))        # mismo numero de frames pero otro instante del clip
        self.assertTrue(any("frames del clip" in x for x in p), p)

    def test_una_capa_con_otra_celda_falla(self):
        m = self.par()
        d = os.path.join(m["B"]["dir"], "capa_torso", "sheets.json")
        with open(d) as f:
            shc = json.load(f)
        shc["pivote"] = [4, 7]
        with open(d, "w") as f:
            json.dump(shc, f)
        p = CH.problemas({"A": m["A"], "B": CH.cargar(m["B"]["dir"])})
        self.assertTrue(any("capa_torso" in x and "pivote" in x for x in p), p)

    def test_comprobar_celda(self):
        CH.comprobar_celda(60, 60, 30, 70, (128, 106), (64, 76))              # cabe
        with self.assertRaises(SystemExit) as e:
            CH.comprobar_celda(60, 60, 30, 77.4, (128, 106), (64, 76))        # 1 px por arriba
        self.assertIn("TODOS", str(e.exception))

    def test_verificar_igual_que(self):
        a = escribir_modelo(self.r, "ref", sheets(), {"reposo": [0, 5], "caminar": [0, 3, 6]})
        b = escribir_modelo(self.r, "otro", sheets(pivote=(4, 9)), {"reposo": [0, 5], "caminar": [0, 3, 6]})

        class P:
            cfg = {"personaje": "otro"}
        meta = os.path.join(self.r, "ref", "render", "comun", "meta.json")
        with self.assertRaises(SystemExit):
            S.verificar_igual_que(P, meta, b)
        S.verificar_igual_que(P, meta, a)          # iguales: no falla

    def test_verificar_igual_que_jefe_con_acciones_nuevas(self):
        """nivel jefe: la referencia puede tener acciones que este personaje no tiene y viceversa; solo se exige igualdad de las comunes."""
        a = escribir_modelo(self.r, "ref", sheets(), {"reposo": [0, 5], "caminar": [0, 3, 6]})
        b = escribir_modelo(self.r, "otro", sheets(), {"reposo": [0, 5], "caminar": [0, 3, 6]})
        sh = os.path.join(b, "sheets.json")
        for h in (a, b):                          # un jefe no tiene capas apilables
            dd = json.load(open(os.path.join(h, "sheets.json")))
            dd.pop("capas", None)
            json.dump(dd, open(os.path.join(h, "sheets.json"), "w"))
        d = json.load(open(sh))
        d["acciones"] = {"caminar": d["acciones"]["caminar"], "golpe2": dict(d["acciones"]["caminar"])}      # sin reposo y con una accion nueva
        json.dump(d, open(sh, "w"))
        meta = os.path.join(self.r, "ref", "render", "comun", "meta.json")

        class P:
            cfg = {"personaje": "otro", "nivel": "jefe", "acciones": ["caminar", "golpe2"]}
        S.verificar_igual_que(P, meta, b)
        d["acciones"]["caminar"] = dict(d["acciones"]["caminar"], frames=99)      # una accion COMUN distinta si falla
        json.dump(d, open(sh, "w"))
        with self.assertRaises(SystemExit):
            S.verificar_igual_que(P, meta, b)


class TestYaml(unittest.TestCase):
    BASE = "personaje: p\nnivel: base\nmodelo: m.glb\nacciones:\n  reposo: {poses_clave: 4}\n"

    def val(self, extra):
        return S.validar(yamlmini.yaml().safe_load(self.BASE + extra), "t.yaml")

    def test_celda_y_pivote(self):
        r = self.val("render:\n  celda: [128, 108]\n  pivote_px: [64, 78]\n")["render"]
        self.assertEqual((r["celda"], r["pivote_px"]), ([128, 108], [64, 78]))
        self.assertEqual(S.flags(r), ["--celda", "128,108", "--pivote-px", "64,78"])
        for malo in ("render:\n  celda: [128, 108]\n", "render:\n  celda: [128]\n  pivote_px: [1, 1]\n", "render:\n  celda: [10, 10]\n  pivote_px: [10, 3]\n",
                     "render:\n  celda: [10, 10]\n  pivote_px: [5, 5]\n  igual_que: x.json\n"):
            with self.assertRaises(SystemExit):
                self.val(malo)

    def test_igual_que_impone_celda_y_pivote_de_la_referencia(self):
        """sprites.py arma `--celda/--pivote-px` con los de la referencia (texto del codigo: el render real necesita Blender)."""
        src = open(S.__file__).read()
        self.assertIn('celda=meta_ref["celda"], pivote_px=meta_ref["pivote"]', src)


@unittest.skipIf(np is None, "sin numpy (correr con el python de Blender)")
class TestUnirYMezclar(unittest.TestCase):
    """Modelos sinteticos de celda 12x10, pivote (6,8): torso (filas 2-5), piernas (6-8), brazos y cabeza; B tiene el torso/piernas 1 px mas abajo."""

    @classmethod
    def setUpClass(cls):
        import _comun as C
        import mezclar_capas as M
        import unir_capas as U
        cls.C, cls.M, cls.U = C, M, U

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.r = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def modelo(self, nombre, corte=6, pivote=(6, 8), color=(200, 0, 0)):
        W, H = 12, 10
        sh = sheets(celda=(W, H), pivote=pivote, frames={"caminar": 2})
        hojas = escribir_modelo(self.r, nombre, sh, {"caminar": [0, 4]})
        regiones = {"piernas": (corte, 9, 4, 8), "torso": (2, corte, 3, 9), "brazos": (3, 5, 1, 3), "cabeza": (0, 2, 4, 8)}
        total = np.zeros((H * 8, W * 2, 4), np.uint8)
        for capa, (y0, y1, x0, x1) in regiones.items():
            hoja = np.zeros_like(total)
            for fila in range(8):
                for f in range(2):
                    hoja[fila * H + y0:fila * H + y1, f * W + x0:f * W + x1] = color + (255,)
            self.C.escribir_png(os.path.join(hojas, "capa_" + capa, "caminar.png"), hoja)
            total[hoja[..., 3] > 0] = hoja[hoja[..., 3] > 0]
        self.C.escribir_png(os.path.join(hojas, "caminar.png"), total)
        return hojas

    def test_unir_por_indice_ok_y_falla_si_el_pivote_difiere(self):
        a, b = self.modelo("a"), self.modelo("b", corte=7)
        A, B = self.U.Modelo(a), self.U.Modelo(b)
        r = self.U.medir_par(A, B, "caminar", "torso", "piernas", range(8))
        self.assertEqual(r["desplaz_max"], 1.0)                 # el corte esta 1 px mas abajo en B
        m = {"A": CH.cargar(a), "B": CH.cargar(b)}
        CH.exigir(m, acciones=["caminar"])
        c = self.modelo("c", pivote=(6, 9))
        with self.assertRaises(SystemExit):
            CH.exigir({"A": CH.cargar(a), "C": CH.cargar(c)}, acciones=["caminar"])

    def test_base_tapa_los_huecos(self):
        """B tiene un agujero bajo el torso; el cuerpo base completo (hoja principal de A) lo tapa."""
        a = self.modelo("a")
        b = self.modelo("b")
        # abre un agujero en las piernas de B justo bajo el torso
        ruta = os.path.join(b, "capa_piernas", "caminar.png")
        im = self.C.leer_png(ruta)
        for fila in range(8):
            for f in range(2):
                im[fila * 10 + 6:fila * 10 + 8, f * 12 + 5:f * 12 + 7, 3] = 0       # agujero de 2x2 px en las piernas de B, bajo el torso
        self.C.escribir_png(ruta, im)
        A, B = self.U.Modelo(a), self.U.Modelo(b)
        base = self.U.Modelo(a)          # el cuerpo completo de A (hoja principal) cubre la rendija
        sin = self.U.medir_par(A, B, "caminar", "torso", "piernas", range(8))
        con = self.U.medir_par(A, B, "caminar", "torso", "piernas", range(8), base)
        self.assertGreater(sin["huecos_por_frame"], 0)
        self.assertEqual(con["huecos_por_frame"], 0)

    def test_mezclar_apila_por_indice(self):
        a = self.modelo("a", color=(200, 0, 0))
        b = self.modelo("b", color=(0, 0, 200))
        piezas = {"cabeza": a, "torso": b, "brazos": a, "piernas": b}
        img, ranuras, celda, nf, filas = self.M.componer(piezas, None, "caminar", fondo=(20, 22, 31), escala=2)
        self.assertEqual((ranuras, celda, nf, filas), (PILA, (12, 10), 2, 8))
        self.assertEqual(img.shape, (8 * 10 * 2, 2 * 12 * 2, 4))
        px = lambda x, y: tuple(int(v) for v in img[y * 2, x * 2, :3])      # pixel de la celda (0,0) a escala 2
        self.assertEqual(px(5, 3), (0, 0, 200))            # torso de B
        self.assertEqual(px(1, 3), (200, 0, 0))            # brazos de A (encima del torso)
        self.assertEqual(px(5, 0), (200, 0, 0))            # cabeza de A
        self.assertEqual(px(5, 7), (0, 0, 200))            # piernas de B
        self.assertEqual(px(0, 9), (20, 22, 31))           # fondo
        # con base: el cuerpo completo de A debajo; donde la pila no pinta se ve la base
        b2 = self.modelo("b2", color=(0, 0, 200))
        ruta = os.path.join(b2, "capa_torso", "caminar.png")
        im = self.C.leer_png(ruta)
        im[:, :, 3] = 0
        self.C.escribir_png(ruta, im)
        sin, *_ = self.M.componer({"cabeza": a, "torso": b2, "brazos": a, "piernas": a}, None, "caminar")
        con, *_ = self.M.componer({"cabeza": a, "torso": b2, "brazos": a, "piernas": a}, a, "caminar")
        self.assertEqual(tuple(sin[4 * 2, 5 * 2, :3]), (20, 22, 31))
        self.assertEqual(tuple(con[4 * 2, 5 * 2, :3]), (200, 0, 0))

    def test_mezclar_falla_con_pivote_distinto(self):
        a, c = self.modelo("a"), self.modelo("c", pivote=(6, 9))
        with self.assertRaises(SystemExit):
            self.M.componer({"cabeza": a, "torso": c, "brazos": a, "piernas": a}, None, "caminar")


class TestGodotBase(unittest.TestCase):
    def test_base_y_pivote_unico(self):
        import godot_export as G
        sh = sheets()
        consts, hay, _ = G.consts_capas({"A": sh, "B": sh}, "A")
        self.assertTrue(hay)
        self.assertIn('const BASE_PAL := "A"', consts)
        self.assertIn("const PIVOTE := [4, 8]", consts)
        self.assertIn('const BASE_PAL := ""', G.consts_capas({"A": sh})[0])
        with self.assertRaises(SystemExit):
            G.consts_capas({"A": sh}, "Z")


if __name__ == "__main__":
    unittest.main()
