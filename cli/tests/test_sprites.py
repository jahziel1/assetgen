"""`assetgen sprites`: yaml, espejo, ids del plan de redibujo, orden de etapas y nivel base (sin Blender, sin GPU, sin numpy)."""
import json
import os
import sys
import tempfile
import unittest

from assetgen_cli import sprites as S

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(RAIZ, "blender", "pixelart"))
import _layout as LY           # noqa: E402
import plan_redibujo as PR     # noqa: E402

EJEMPLO = os.path.join(RAIZ, "cli", "ejemplos", "sprites_boss.yaml")

BASE_YAML = """personaje: p
nivel: %s
modelo: m.glb
concepto: c.png
acciones:
  reposo: {poses_clave: 4}
  caminar: {poses_clave: 6}
"""


def _yaml(txt):
    d = tempfile.mkdtemp()
    p = os.path.join(d, "sprites.yaml")
    with open(p, "w") as f:
        f.write(txt)
    return p


def _val(txt):
    """validar() sobre un yaml en texto (con el lector del CLI)."""
    from assetgen_cli import yamlmini
    return S.validar(yamlmini.yaml().safe_load(txt), "t.yaml")


class TestConfig(unittest.TestCase):
    def test_ejemplo_boss(self):
        c = S.cargar_config(EJEMPLO)
        self.assertEqual(c["nivel"], "jefe")
        self.assertEqual(list(c["acciones"]), ["reposo", "caminar", "correr", "garra", "morir2"])
        self.assertEqual(c["ancla"], "caminar")
        self.assertEqual(c["acciones"]["garra"]["frames"], [0, 8, 12, 14, 24])
        self.assertEqual(c["acciones"]["garra"]["duraciones"], [2, 3, 1, 4, 3])
        self.assertEqual(c["acciones"]["morir2"]["pies"], [0, 1])
        self.assertEqual(c["acciones"]["reposo"]["pies"], True)
        self.assertEqual(c["acciones_extra"], ["garra", "morir2"])
        self.assertEqual(c["simplificar"]["zonas"], 16)
        # rutas relativas al propio yaml, sin rutas fijas
        self.assertEqual(S.ruta_rel(c, c["modelo"]), os.path.join(os.path.dirname(EJEMPLO), "modelos", "dragon_boss.glb"))
        self.assertNotIn("/Users/", open(EJEMPLO).read())

    def test_espejo_por_accion(self):
        c = S.cargar_config(EJEMPLO)
        self.assertEqual({n: a["espejo"] for n, a in c["acciones"].items()},
                         {"reposo": "no", "caminar": "no", "correr": "no", "garra": "si", "morir2": "si"})
        self.assertEqual(c["espejo"], "auto")

    def test_booleanos_yaml(self):
        for v, esperado in ((True, "si"), (False, "no"), ("si", "si"), ("no", "no"), ("auto", "auto"), (None, None)):
            self.assertEqual(S._tri(v, "x"), esperado)
        with self.assertRaises(SystemExit):
            S._tri("quizas", "x")

    def test_base_no_pide_concepto_ni_poses(self):
        c = _val("nivel: base\nmodelo: m.glb\nacciones:\n  reposo: {}\n  caminar: {}\n")
        self.assertEqual(c["nivel"], "base")
        self.assertIsNone(c["ancla"])

    def test_errores(self):
        casos = {
            "clave desconocida": BASE_YAML % "jefe" + "inventada: 1\n",
            "nivel": BASE_YAML % "dios",
            "sin modelo": "nivel: base\nacciones:\n  a: {}\n",
            "sin acciones": "nivel: base\nmodelo: m.glb\n",
            "accion con guion bajo": BASE_YAML % "jefe" + "  mi_accion: {poses_clave: 3}\n",
            "poses y frames": BASE_YAML % "jefe" + "  x: {poses_clave: 3, frames: [0, 1]}\n",
            "duraciones sin frames": BASE_YAML % "jefe" + "  x: {poses_clave: 3, duraciones: [1, 2]}\n",
            "duraciones distintas": BASE_YAML % "jefe" + "  x: {frames: [0, 1, 2], duraciones: [1, 2]}\n",
            "jefe sin poses": BASE_YAML % "jefe" + "  x: {}\n",
            "jefe sin concepto": "nivel: jefe\nmodelo: m.glb\nacciones:\n  a: {poses_clave: 2}\n",
            "ancla inexistente": BASE_YAML % "jefe" + "ancla: volar\n",
            "extra inexistente": BASE_YAML % "jefe" + "acciones_extra: [garra]\n",
            "bloque con clave rara": BASE_YAML % "jefe" + "render:\n  alto: 100\n  inventada: 1\n",
            "espejo invalido": BASE_YAML % "jefe" + "espejo: quizas\n",
            "k invalido": BASE_YAML % "jefe" + "  x: {poses_clave: 3, k: 0}\n",
        }
        for nombre, txt in casos.items():
            with self.subTest(nombre):
                with self.assertRaises(SystemExit):
                    _val(txt)

    def test_yaml_inexistente(self):
        with self.assertRaises(SystemExit):
            S.cargar_config("/no/existe/sprites.yaml")

    def test_ancla_por_defecto_y_ninguna(self):
        self.assertEqual(_val(BASE_YAML % "jefe")["ancla"], "caminar")
        self.assertEqual(_val(BASE_YAML % "jefe" + "ancla: reposo\n")["ancla"], "reposo")
        self.assertIsNone(_val(BASE_YAML % "jefe" + "ancla: ninguna\n")["ancla"])

    def test_secundario_false(self):
        self.assertIsNone(_val(BASE_YAML % "jefe" + "secundario: false\n")["secundario"])
        self.assertEqual(_val(BASE_YAML % "jefe")["secundario"], {})


class TestEspejo(unittest.TestCase):
    def test_mapeo(self):
        self.assertEqual(LY.ESPEJO, {"w": "e", "sw": "se", "nw": "ne"})

    def test_direcciones_reales(self):
        self.assertEqual(LY.direcciones_reales(True), ["s", "se", "e", "ne", "n"])
        self.assertEqual(LY.direcciones_reales(False), ["s", "se", "e", "ne", "n", "nw", "w", "sw"])

    def test_faltantes(self):
        self.assertEqual(LY.faltantes_por_espejo(LY.direcciones_reales(True)), {"w": "e", "sw": "se", "nw": "ne"})
        self.assertEqual(LY.faltantes_por_espejo(LY.direcciones_reales(False)), {})
        self.assertEqual(LY.faltantes_por_espejo(["s", "e"]), {"w": "e"})     # solo se espeja lo que tiene origen real

    def test_resolver(self):
        self.assertTrue(S.resolver_espejo("si", None))
        self.assertFalse(S.resolver_espejo("no", None))
        self.assertFalse(S.resolver_espejo("si", "no"))          # la accion manda sobre el global
        self.assertTrue(S.resolver_espejo("no", "si"))
        self.assertTrue(S.resolver_espejo("auto", None, True))   # auto = chequeo de simetria
        self.assertFalse(S.resolver_espejo("auto", "auto", False))
        self.assertTrue(S.resolver_espejo("auto", "si"))
        with self.assertRaises(SystemExit):
            S.resolver_espejo("auto", None, None)               # auto sin chequeo: falla en voz alta


def _layout(espejo_por_accion, frames=None):
    cfg = _val(BASE_YAML % "jefe" + "  garra: {frames: [0, 8, 12], pies: false}\n")
    frames = frames or {"reposo": 4, "caminar": 6, "garra": 3}
    return S.construir_layout(cfg, espejo_por_accion, frames)


class TestPlan(unittest.TestCase):
    def test_layout_direcciones_y_pies(self):
        L = _layout({"reposo": False, "caminar": True, "garra": True})
        self.assertEqual(len(L["acciones"]["reposo"]["direcciones"]), 8)
        self.assertEqual(L["acciones"]["caminar"]["direcciones"], ["s", "se", "e", "ne", "n"])
        self.assertIsNone(L["acciones"]["garra"]["pies"])                      # pies: false
        self.assertEqual(L["acciones"]["caminar"]["pies"], "ensamble/sprites_pies/caminar")
        self.assertEqual(L["comun"], "render/comun")

    def test_ids_solo_direcciones_reales(self):
        L = _layout({"reposo": True, "caminar": True, "garra": True})
        p = PR.generar(L, "refs/concepto.png", "same design", ancla="caminar")
        ids_a = [j["id"] for j in p["ancla"]["jobs"]]
        ids_r = [j["id"] for j in p["resto"]["jobs"]]
        self.assertEqual(len(ids_a), 5 * 6)                       # caminar: 5 direcciones x 6 frames
        self.assertEqual(len(ids_r), 5 * 4 + 5 * 3)               # reposo + garra
        self.assertIn("caminar_se_0_qp", ids_a)
        self.assertIn("garra_n_2_qp", ids_r)
        self.assertFalse([i for i in ids_a + ids_r if i.split("_")[1] in ("w", "sw", "nw")])
        self.assertEqual(len(set(ids_a + ids_r)), len(ids_a + ids_r))

    def test_ids_ocho_direcciones(self):
        L = _layout({"reposo": False, "caminar": False, "garra": False})
        p = PR.generar(L, "refs/concepto.png", "x", ancla="caminar")
        self.assertEqual(len(p["ancla"]["jobs"]), 8 * 6)
        self.assertIn("caminar_nw_5_qp", [j["id"] for j in p["ancla"]["jobs"]])

    def test_imagenes_y_anclas(self):
        L = _layout({"reposo": True, "caminar": True, "garra": True})
        p = PR.generar(L, "refs/concepto.png", "x", ancla="caminar")
        J = {j["id"]: j for j in p["ancla"]["jobs"] + p["resto"]["jobs"]}
        k0, k1 = J["caminar_e_0_qp"], J["caminar_e_1_qp"]
        self.assertEqual([i for i in k0["imagenes"]], [{"ref": "refs/concepto.png"}, {"ref": "guias/caminar/caminar_e_0_prof.png"}])
        self.assertEqual(k1["imagenes"][2], {"gen": "caminar_e_0_qp"})        # misma corrida: {"gen"}
        self.assertEqual(J["reposo_e_2_qp"]["imagenes"][2], {"ref": "redibujo/crudo/caminar_e_0_qp.png"})
        self.assertNotIn("Keep every design detail", k0["prompt"])
        self.assertIn("Keep every design detail", k1["prompt"])
        self.assertIn("standing idle", J["reposo_s_0_qp"]["prompt"])
        self.assertIn("faces to the right", J["reposo_e_0_qp"]["prompt"])
        self.assertIn("seen from behind, turned to the right", J["reposo_ne_0_qp"]["prompt"] if "reposo_ne_0_qp" in J else J["reposo_ne_1_qp"]["prompt"])
        self.assertEqual(p["ancla"]["width"], 1024)
        self.assertTrue(all(j["seed"] == 11 for j in J.values()))

    def test_reanudar_usa_ref_si_el_ancla_existe(self):
        L = _layout({"reposo": True, "caminar": True, "garra": True})
        p = PR.generar(L, "refs/concepto.png", "x", ancla="caminar", existe=lambda r: r.endswith("caminar_s_0_qp.png"))
        J = {j["id"]: j for j in p["ancla"]["jobs"]}
        self.assertEqual(J["caminar_s_1_qp"]["imagenes"][2], {"ref": "redibujo/crudo/caminar_s_0_qp.png"})
        self.assertEqual(J["caminar_e_1_qp"]["imagenes"][2], {"gen": "caminar_e_0_qp"})

    def test_sin_ancla(self):
        L = _layout({"reposo": True, "caminar": True, "garra": True})
        p = PR.generar(L, "refs/concepto.png", "x", ancla=None)
        self.assertIsNone(p["ancla"])
        self.assertTrue(all(len(j["imagenes"]) == 2 for j in p["resto"]["jobs"]))

    def test_ancla_inexistente_y_direccion_sin_ancla(self):
        L = _layout({"reposo": True, "caminar": True, "garra": True})
        with self.assertRaises(ValueError):
            PR.generar(L, "c.png", "x", ancla="volar")
        L["acciones"]["caminar"]["direcciones"] = ["s", "se"]          # el ancla no tiene la direccion e
        with self.assertRaises(ValueError):
            PR.generar(L, "c.png", "x", ancla="caminar")

    def test_frase_personalizada(self):
        L = _layout({"reposo": True, "caminar": True, "garra": True})
        p = PR.generar(L, "c.png", "x", ancla="caminar", frases={"garra": "The character bites."})
        J = {j["id"]: j for j in p["resto"]["jobs"]}
        self.assertIn("The character bites.", J["garra_s_0_qp"]["prompt"])

    def test_nombres(self):
        self.assertEqual(LY.nombre_sprite("garra", "se", 3), "garra_se_3_qp")
        self.assertEqual(LY.nombre_pose("garra", "se", 3), "garra_se_3")

    def test_poses_de_guia(self):
        self.assertEqual(S.poses_de_guia("garra", ["s", "se"], [0, 8]),
                         ["garra_s_0=garra:0:s", "garra_s_1=garra:8:s", "garra_se_0=garra:0:se", "garra_se_1=garra:8:se"])

    def test_faltan_crudos(self):
        d = tempfile.mkdtemp()
        L = _layout({"reposo": True, "caminar": True, "garra": True})
        self.assertEqual(len(S.faltan_crudos(L, d)), 5 * 4 + 5 * 6 + 5 * 3)
        os.makedirs(os.path.join(d, "redibujo", "crudo"))
        open(os.path.join(d, "redibujo", "crudo", "garra_n_2_qp.png"), "w").close()
        self.assertNotIn("garra_n_2_qp", S.faltan_crudos(L, d))

    def test_layout_cargar(self):
        d = tempfile.mkdtemp()
        L = _layout({"reposo": False, "caminar": True, "garra": True})
        with open(os.path.join(d, "layout.json"), "w") as f:
            json.dump(L, f)
        c = LY.cargar(os.path.join(d, "layout.json"))
        self.assertEqual(c["acciones"]["caminar"]["render"], os.path.join(d, "render", "caminar"))
        self.assertEqual(c["comun"], os.path.join(d, "render", "comun"))
        self.assertIsNone(c["acciones"]["garra"]["pies"])
        self.assertEqual(LY.carpeta_sprites(c["acciones"]["caminar"]), c["acciones"]["caminar"]["sprites"])   # la carpeta de pies aun no existe


class TestEtapas(unittest.TestCase):
    def test_orden(self):
        self.assertEqual(S.etapas_de("jefe"), ["preparar", "guias", "redibujar", "ensamblar"])
        self.assertEqual(S.etapas_de("jefe", "guias"), ["guias"])

    def test_base_sin_guias_ni_redibujo(self):
        self.assertEqual(S.etapas_de("base"), ["preparar", "ensamblar"])
        for e in ("guias", "redibujar"):
            with self.assertRaises(SystemExit):
                S.etapas_de("base", e)

    def test_etapa_desconocida(self):
        with self.assertRaises(SystemExit):
            S.etapas_de("jefe", "magia")


class _Falso(S.Proyecto):
    """Proyecto que no corre nada: anota los comandos."""
    def __init__(self, cfg, out):
        super().__init__(cfg, out)
        self._blender, self._py = "/falso/Blender", "/falso/python"
        self.cmds = []

    def correr(self, nombre, cmd, timeout=0, cwd=None):
        self.cmds.append((nombre, cmd))
        return 0


class TestPrepararBase(unittest.TestCase):
    def _proyecto(self, nivel):
        d = tempfile.mkdtemp()
        open(os.path.join(d, "m.glb"), "w").close()
        txt = ("nivel: %s\nmodelo: m.glb\nrender: {alto: 96}\nsimplificar: {zonas: 8}\nsecundario: {renombrar: 'Idle=reposo'}\n"
               "concepto: c.png\nacciones:\n  reposo: {poses_clave: 3}\n  caminar: {poses_clave: 4}\n") % nivel
        with open(os.path.join(d, "s.yaml"), "w") as f:
            f.write(txt)
        return _Falso(S.cargar_config(os.path.join(d, "s.yaml")), os.path.join(d, "out"))

    def test_base_solo_render_comun_y_base_dibujada(self):
        P = self._proyecto("base")
        S.etapa_preparar(P)
        nombres = [n for n, _ in P.cmds]
        self.assertEqual(nombres, ["simplificar", "secundario", "render_comun", "base_dibujada"])    # sin render por accion, sin guias
        render = dict(P.cmds)["render_comun"]
        self.assertIn("--poses-clave", render)
        self.assertEqual(render[render.index("--poses-clave") + 1], "reposo=3,caminar=4")
        self.assertEqual(render[render.index("--acciones") + 1], "reposo,caminar")
        self.assertIn("--pases", render)
        self.assertNotIn("--frames-clave", render)
        base = dict(P.cmds)["base_dibujada"]
        self.assertEqual(base[base.index("--estilo") + 1], "dibujado")
        simp = dict(P.cmds)["simplificar"]
        self.assertEqual(simp[simp.index("--zonas") + 1], "8")

    def test_base_ensamblar_no_exige_redibujos(self):
        P = self._proyecto("base")
        with self.assertRaises(SystemExit) as cm:       # sin preparar: avisa de hojas_base, nunca de layout/redibujos
            S.etapa_ensamblar(P)
        self.assertIn("hojas_base", str(cm.exception))
        os.makedirs(P.p("hojas_base"))
        with open(P.p("hojas_base", "sheets.json"), "w") as f:
            f.write("{}")
        S.etapa_ensamblar(P)
        self.assertEqual([n for n, _ in P.cmds], ["godot_export"])
        self.assertNotIn("--demo-mover", P.cmds[0][1])        # la demo con movimiento pide 5 acciones; este personaje tiene 2

    def test_base_redibujar_no_hace_nada(self):
        P = self._proyecto("base")
        S.etapa_redibujar(P)
        self.assertEqual(P.cmds, [])

    def test_jefe_ensamblar_exige_layout(self):
        P = self._proyecto("jefe")
        with self.assertRaises(SystemExit):
            S.etapa_ensamblar(P)


class TestAuxiliares(unittest.TestCase):
    def test_flags(self):
        self.assertEqual(S.flags({"zonas": 16, "zonas_rig": True, "crudo": False, "paleta": None, "luz": [30, 35]}),
                         ["--zonas", "16", "--zonas-rig", "--luz", "30,35"])

    def test_texto_por_accion(self):
        self.assertEqual(S.texto_por_accion({"garra": [0, 8], "morir2": [1]}), "garra=0,8;morir2=1")

    def test_claves(self):
        a = {"frames": [0, 8], "duraciones": [2, 3], "poses_clave": None}
        self.assertEqual(S._claves("garra", a), ["--frames-clave", "garra=0,8", "--duraciones", "garra=2,3"])
        self.assertEqual(S._claves("reposo", {"frames": None, "duraciones": None, "poses_clave": 4}), ["--poses-clave", "reposo=4"])


try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipUnless(np is not None, "necesita numpy (el python de Blender lo trae)")
class TestSimetria(unittest.TestCase):
    def test_simetrico_y_asimetrico(self):
        import chequeo_espejo as CE
        a = np.zeros((20, 20), bool)
        a[4:16, 2:8] = True
        z = np.where(a, 3, -1)
        iou, zon = CE.comparar(a[:, ::-1], z[:, ::-1], a, z)       # el espejo exacto: todo coincide
        self.assertAlmostEqual(iou, 1.0)
        self.assertAlmostEqual(zon, 1.0)
        b = a.copy()
        b[4:16, 10:14] = True                                      # un apendice de un solo lado (un arma)
        zb = np.where(b, 3, -1)
        iou2, _ = CE.comparar(a[:, ::-1], z[:, ::-1], b, zb)
        self.assertLess(iou2, 0.8)

    def test_pegar_rgba_recorta(self):
        import armar_hojas as AH
        dst = np.zeros((4, 4, 4), np.uint8)
        src = np.full((3, 3, 4), 255, np.uint8)
        AH.pegar_rgba(dst, src, 2, 2)                              # se sale por la derecha y abajo
        self.assertEqual(int(dst[..., 3].sum() // 255), 4)
        AH.pegar_rgba(dst, src, -5, -5)                            # totalmente fuera: no hace nada
        self.assertEqual(int(dst[..., 3].sum() // 255), 4)


if __name__ == "__main__":
    unittest.main()
