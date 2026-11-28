"""`assetgen sprites`: de un GLB riggeado a hojas de sprites pixel art isometricos (8 direcciones) y una demo en Godot.

Uso:  assetgen sprites <etapa> --config sprites.yaml [--out DIR] [--forzar] [--forzar-redibujo] [--dry-run] [opciones de pod]
Etapas (en este orden; `todo` las corre todas):
  preparar   simplificar -> movimiento secundario -> acciones extra -> render por accion (jefe) -> render comun -> base dibujada automatica
  guias      (jefe) chequeo de simetria (espejo: auto) + guias de profundidad por accion/direccion REAL + planes de redibujo
  redibujar  (jefe) `assetgen editar` (Qwen-Image-Edit-2511 en un pod) con los planes; respeta --dry-run y --presupuesto
  ensamblar  paleta -> rampas comunes -> posproceso con color por zona -> pies 3D -> colocacion -> hojas (espejo) -> proyecto Godot
  espejo     solo el chequeo de simetria (diagnostico)
Con `nivel: base` no hay guias ni redibujo: solo render + base dibujada + exportacion ($0 de GPU).
Rutas del yaml relativas al propio yaml; salidas en `<salida>/` (`--out` o `salida:`). No rehace lo que ya existe (--forzar rehace lo LOCAL;
--forzar-redibujo tambien repite las imagenes del pod, que cuestan). Todo lo que usa Blender se corre con `blender_exe()` (ver globalcfg)."""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from . import globalcfg, yamlmini
from .editar import cmd_editar
from .sesion import log

RAIZ_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PIXELART = os.path.join(RAIZ_REPO, "blender", "pixelart")
if PIXELART not in sys.path:
    sys.path.insert(0, PIXELART)
import _layout as LY          # noqa: E402  (tablas de direcciones/espejo y nombres: stdlib)
import plan_redibujo as PR    # noqa: E402  (planes de Qwen-Image-Edit: stdlib)

ETAPAS = ["preparar", "guias", "redibujar", "ensamblar"]
ETAPAS_BASE = ["preparar", "ensamblar"]
NIVELES = ("jefe", "base")
TIMEOUT_BLENDER_S = 900

# claves permitidas de cada bloque del yaml -> flag del script (guion bajo -> guion). bool = flag sin valor; lista = se une con comas
PERMITIDAS = {
    "simplificar": {"caras", "metodo", "colores", "paleta", "suavizado", "bloque", "bandas", "zonas", "zonas_suavizado", "zonas_isla", "zonas_rig", "crudo"},
    "secundario": {"amp_ala", "amp_cola", "amp_tela", "abrir_ala", "elevar_ala", "golpe", "frente", "no_traspasar", "renombrar"},
    "render": {"alto", "paso", "margen", "fps", "luz", "fuerza", "escala_desde", "relleno", "banda_min", "umbrales_luz"},
    "base_dibujada": {"colores", "paleta", "contorno_n", "color_contorno", "sin_contorno", "lin_prof", "lin_normal", "sin_lineas", "brillo",
                      "sin_negro_abajo", "contorno_8", "isla", "huerfanos", "oscurecer"},
    "posproceso": {"blanco", "peso_oscuro", "isla", "huerfanos", "oscurecer", "sin_contorno", "racimo", "suavizar", "margen", "familias_zona",
                   "min_familia", "sep_rampa", "l_max_rampa", "min_px_zona", "neutro_zonas", "neutro_canal", "rojo_extra", "rojo_brillo"},
    "godot": {"nombre", "escala", "vista", "tile", "demo_mover"},
    "redibujo": {"semilla", "pasos", "lado"},
}
CLAVES_ACCION = {"poses_clave", "frames", "duraciones", "k", "pies", "espejo", "frase"}
CLAVES_TOP = {"personaje", "nivel", "salida", "modelo", "blender", "python", "simplificar", "secundario", "acciones_extra", "acciones_extra_params",
              "render", "acciones", "espejo", "espejo_umbral", "ancla", "concepto", "descripcion", "orientaciones", "paleta", "paleta_colores", "rampas",
              "redibujos_previos", "base_dibujada", "posproceso", "redibujo", "godot", "res_guia"}


# ----------------------------------------------------------------------------- configuracion

def _tri(v, donde):
    """si/no/auto (el YAML 1.1 convierte `no` en False y `si`/`yes` segun el lector): devuelve 'si'|'no'|'auto'."""
    if v is None:
        return None
    if v is True or str(v).strip().lower() in ("si", "sí", "yes", "true", "1"):
        return "si"
    if v is False or str(v).strip().lower() in ("no", "false", "0"):
        return "no"
    if str(v).strip().lower() == "auto":
        return "auto"
    raise SystemExit(f"{donde}: se esperaba auto|si|no (recibido {v!r})")


def validar(cfg, ruta_yaml="sprites.yaml"):
    """Valida y normaliza el yaml de un personaje (dict ya leido). Devuelve un dict nuevo con todos los valores por defecto; falla en voz alta
    (SystemExit) con el nombre de la clave. No toca el disco."""
    if not isinstance(cfg, dict):
        raise SystemExit(f"{ruta_yaml}: se esperaba un mapa de claves")
    raros = sorted(set(cfg) - CLAVES_TOP)
    if raros:
        raise SystemExit(f"{ruta_yaml}: claves desconocidas: {', '.join(raros)}")
    out = {k: cfg.get(k) for k in CLAVES_TOP}
    out["nivel"] = str(cfg.get("nivel") or "jefe")
    if out["nivel"] not in NIVELES:
        raise SystemExit(f"{ruta_yaml}: nivel debe ser jefe|base (recibido {out['nivel']!r})")
    if not cfg.get("modelo"):
        raise SystemExit(f"{ruta_yaml}: falta 'modelo' (GLB riggeado de `assetgen construir`)")
    for bloque, ok in PERMITIDAS.items():
        v = cfg.get(bloque)
        if v is False and bloque == "secundario":     # `secundario: false` = omitir la etapa
            out[bloque] = None
            continue
        if v is None:
            out[bloque] = {}
            continue
        if not isinstance(v, dict):
            raise SystemExit(f"{ruta_yaml}: '{bloque}' debe ser un mapa")
        mal = sorted(set(v) - ok)
        if mal:
            raise SystemExit(f"{ruta_yaml}: '{bloque}' no admite: {', '.join(mal)} (validas: {', '.join(sorted(ok))})")
        out[bloque] = dict(v)
    acc = cfg.get("acciones")
    if not isinstance(acc, dict) or not acc:
        raise SystemExit(f"{ruta_yaml}: falta 'acciones' (mapa accion: opciones)")
    out["acciones"] = {}
    for nom, a in acc.items():
        nom = str(nom)
        if not re.fullmatch(r"[a-z][a-z0-9]*", nom):
            raise SystemExit(f"{ruta_yaml}: accion '{nom}': usa minusculas y digitos sin guiones bajos (el nombre forma parte de `<accion>_<dir>_<k>`)")
        a = {} if a is None else a
        if not isinstance(a, dict):
            raise SystemExit(f"{ruta_yaml}: accion '{nom}' debe ser un mapa")
        mal = sorted(set(a) - CLAVES_ACCION)
        if mal:
            raise SystemExit(f"{ruta_yaml}: accion '{nom}': claves desconocidas: {', '.join(mal)}")
        if a.get("poses_clave") is not None and a.get("frames") is not None:
            raise SystemExit(f"{ruta_yaml}: accion '{nom}': usa 'poses_clave' (N poses elegidas) o 'frames' (lista explicita), no ambos")
        if a.get("frames") is not None:
            if not isinstance(a["frames"], list) or not all(isinstance(x, int) for x in a["frames"]) or not a["frames"]:
                raise SystemExit(f"{ruta_yaml}: accion '{nom}': 'frames' debe ser una lista de enteros")
        if a.get("duraciones") is not None:
            if a.get("frames") is None or len(a["duraciones"]) != len(a["frames"]):
                raise SystemExit(f"{ruta_yaml}: accion '{nom}': 'duraciones' necesita 'frames' y la misma cantidad de valores")
        if a.get("poses_clave") is None and a.get("frames") is None and out["nivel"] == "jefe":
            raise SystemExit(f"{ruta_yaml}: accion '{nom}': un jefe necesita 'poses_clave' o 'frames' (las poses que se redibujan)")
        k = float(a.get("k", 4))
        if k <= 0:
            raise SystemExit(f"{ruta_yaml}: accion '{nom}': k debe ser > 0")
        pies = a.get("pies", True)
        if not (isinstance(pies, bool) or (isinstance(pies, list) and all(isinstance(x, int) for x in pies))):
            raise SystemExit(f"{ruta_yaml}: accion '{nom}': 'pies' debe ser true|false o una lista de frames")
        out["acciones"][nom] = {"poses_clave": a.get("poses_clave"), "frames": a.get("frames"), "duraciones": a.get("duraciones"), "k": k,
                                "pies": pies, "espejo": _tri(a.get("espejo"), f"accion '{nom}': espejo"), "frase": a.get("frase")}
    for ex in _lista(cfg.get("acciones_extra")):
        if ex not in out["acciones"]:
            raise SystemExit(f"{ruta_yaml}: 'acciones_extra' incluye '{ex}' pero no esta en 'acciones'")
    out["acciones_extra"] = _lista(cfg.get("acciones_extra"))
    out["espejo"] = _tri(cfg.get("espejo"), "espejo") or "auto"
    um = cfg.get("espejo_umbral") or {}
    if not isinstance(um, dict) or set(um) - {"silueta", "zonas"}:
        raise SystemExit(f"{ruta_yaml}: 'espejo_umbral' acepta solo silueta y zonas")
    out["espejo_umbral"] = {"silueta": float(um.get("silueta", 0.90)), "zonas": float(um.get("zonas", 0.85))}
    ancla = cfg.get("ancla")
    if out["nivel"] == "jefe":
        if ancla is None:
            ancla = "caminar" if "caminar" in out["acciones"] else next(iter(out["acciones"]))
        if str(ancla).lower() in ("ninguna", "no", "false") or ancla is False:
            ancla = None
        elif str(ancla) not in out["acciones"]:
            raise SystemExit(f"{ruta_yaml}: 'ancla' ({ancla}) no esta entre las acciones")
        if not cfg.get("concepto"):
            raise SystemExit(f"{ruta_yaml}: un jefe necesita 'concepto' (imagen pixel art del personaje: identidad y estilo del redibujo)")
    out["ancla"] = None if ancla is None else str(ancla)
    out["descripcion"] = str(cfg.get("descripcion") or "the same character design")
    out["paleta_colores"] = int(cfg.get("paleta_colores", 32))
    out["res_guia"] = int(cfg.get("res_guia", 1024))
    out["personaje"] = str(cfg.get("personaje") or "personaje")
    return out


def _lista(v):
    if v is None:
        return []
    if isinstance(v, str):
        return [x.strip() for x in v.split(",") if x.strip()]
    return [str(x) for x in v]


def cargar_config(ruta):
    """Lee y valida el yaml; devuelve la config normalizada con `_yaml` (ruta absoluta) y `_dir` (carpeta del yaml: base de las rutas relativas)."""
    ruta = os.path.abspath(ruta)
    if not os.path.exists(ruta):
        raise SystemExit(f"No existe el yaml: {ruta}")
    cfg = validar(yamlmini.leer(ruta) or {}, os.path.basename(ruta))
    cfg["_yaml"], cfg["_dir"] = ruta, os.path.dirname(ruta)
    return cfg


def ruta_rel(cfg, p):
    """Ruta del yaml (relativa al propio yaml) -> absoluta."""
    return None if p is None else os.path.abspath(os.path.join(cfg["_dir"], os.path.expanduser(str(p))))


def etapas_de(nivel, etapa="todo"):
    """Etapas a correr, en orden. `todo` en un personaje `base` salta guias y redibujo."""
    orden = ETAPAS_BASE if nivel == "base" else ETAPAS
    if etapa == "todo":
        return list(orden)
    if etapa in ETAPAS:
        if etapa not in orden:
            raise SystemExit(f"la etapa '{etapa}' no existe para nivel: {nivel} (sin guias ni redibujo)")
        return [etapa]
    raise SystemExit(f"etapa desconocida: {etapa}")


def resolver_espejo(global_, de_accion, chequeo=None):
    """True si la accion se redibuja con espejo (5 direcciones). de_accion: si|no|auto|None (hereda); global_: si|no|auto; chequeo: bool del chequeo de simetria."""
    v = de_accion if de_accion not in (None, "auto") else global_
    if v == "si":
        return True
    if v == "no":
        return False
    if chequeo is None:
        raise SystemExit("espejo: auto necesita el chequeo de simetria (corre `assetgen sprites guias` o `espejo` despues de `preparar`)")
    return bool(chequeo)


def flags(d, tabla=None):
    """{clave: valor} del yaml -> lista de argumentos `--clave valor` (guion bajo -> guion; true = flag sola; false/None = nada; lista = a,b,c)."""
    out = []
    for k, v in (d or {}).items():
        if v is None or v is False:
            continue
        f = "--" + k.replace("_", "-")
        if v is True:
            out.append(f)
        elif isinstance(v, (list, tuple)):
            out += [f, ",".join(str(x) for x in v)]
        else:
            out += [f, str(v)]
    return out


def texto_por_accion(acc, sep_valores=","):
    """{accion: [v..]} -> 'a=1,2;b=3' (formato de --frames-clave/--duraciones de render_sprites.py)."""
    return ";".join(f"{a}={sep_valores.join(str(x) for x in v)}" for a, v in acc.items())


def poses_de_guia(accion, dirs, frames):
    """Lista `nombre=ACCION:FRAME:DIR` de render_guias.py para las direcciones REALES y los frames de escena (lista_frames) de la accion."""
    return [f"{LY.nombre_pose(accion, d, k)}={accion}:{f}:{d}" for d in dirs for k, f in enumerate(frames)]


def construir_layout(cfg, espejos, frames_por_accion):
    """layout.json (ver `_layout.py`) de un jefe. espejos: {accion: bool}; frames_por_accion: {accion: n}."""
    acc = {}
    for nom, a in cfg["acciones"].items():
        pies = a["pies"]
        acc[nom] = {"render": f"render/{nom}", "guias": f"guias/{nom}", "crudo": "redibujo/crudo", "sprites": f"ensamble/sprites/{nom}",
                    "pies": f"ensamble/sprites_pies/{nom}" if pies else None, "pies_frames": pies if isinstance(pies, list) else None,
                    "direcciones": LY.direcciones_reales(espejos[nom]), "frames": int(frames_por_accion[nom])}
    return {"comun": "render/comun", "base": "hojas_base", "rampas": "ensamble/rampas.json", "acciones": acc}


# ----------------------------------------------------------------------------- ejecucion

class Proyecto:
    """Estado de una corrida: config, carpeta de salida, herramientas (Blender, python con numpy) y registro de tiempos."""

    def __init__(self, cfg, out, args=None):
        self.cfg, self.out, self.args = cfg, os.path.abspath(out), args
        self.forzar = bool(getattr(args, "forzar", False))
        self.dry = bool(getattr(args, "dry_run", False))
        self._blender = self._py = None
        self.tiempos = {}
        os.makedirs(os.path.join(self.out, "logs"), exist_ok=True)

    def p(self, *partes):
        return os.path.join(self.out, *partes)

    @property
    def blender(self):
        if self._blender is None:
            if self.cfg.get("blender"):
                self._blender = ruta_rel(self.cfg, self.cfg["blender"])
            else:
                self._blender = globalcfg.blender_exe()
        return self._blender

    @property
    def py(self):
        """Python con numpy para los scripts que no necesitan bpy: el de Blender (lo trae), `python:` del yaml o ASSETGEN_PYTHON."""
        if self._py is None:
            self._py = python_numpy(self.blender, self.cfg.get("python") and ruta_rel(self.cfg, self.cfg["python"]))
        return self._py

    def hecho(self, *rutas):
        return (not self.forzar) and all(os.path.exists(r) for r in rutas)

    def correr(self, nombre, cmd, timeout=TIMEOUT_BLENDER_S, cwd=None):
        """Corre un comando con la salida en logs/<nombre>.log; falla en voz alta con la cola del log. Devuelve segundos."""
        logf = self.p("logs", nombre + ".log")
        t0 = time.time()
        log(f"{nombre}: " + " ".join(os.path.basename(x) if os.path.isabs(x) and i == 0 else x for i, x in enumerate(cmd[:6])) + (" ..." if len(cmd) > 6 else ""))
        with open(logf, "w") as f:
            try:
                r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, cwd=cwd)
            except subprocess.TimeoutExpired:
                raise SystemExit(f"{nombre}: supero {timeout}s (log: {logf})")
        dt = time.time() - t0
        if r.returncode != 0:
            cola = "".join(open(logf, errors="replace").readlines()[-15:])
            raise SystemExit(f"{nombre}: fallo (rc={r.returncode}), log {logf}\n{cola}")
        log(f"{nombre}: ok en {dt:.0f}s")
        self.tiempos[nombre] = round(dt, 1)
        return dt

    def con_blender(self, nombre, script, args, **kw):
        return self.correr(nombre, [self.blender, "-b", "-P", os.path.join(PIXELART, script), "--"] + [str(a) for a in args], **kw)

    def con_python(self, nombre, script, args, **kw):
        return self.correr(nombre, [self.py, "-I", os.path.join(PIXELART, script)] + [str(a) for a in args], **kw)

    def guardar_tiempos(self):
        ruta = self.p("tiempos.json")
        previo = {}
        if os.path.exists(ruta):
            try:
                previo = json.load(open(ruta))
            except ValueError:
                previo = {}
        previo.update(self.tiempos)
        json.dump(previo, open(ruta, "w"), indent=1)

    def meta(self, *partes):
        return json.load(open(self.p(*partes, "meta.json")))


def python_numpy(blender_exe, explicito=None):
    """Python con numpy: `explicito`, ASSETGEN_PYTHON, el que trae Blender (Contents/Resources/<v>/python/bin en macOS, <v>/python/bin en Linux) o
    el del propio CLI si ya tiene numpy."""
    cand = [explicito, os.environ.get("ASSETGEN_PYTHON")]
    d = os.path.dirname(os.path.realpath(blender_exe))
    for patron in (os.path.join(d, "..", "Resources", "*", "python", "bin", "python3*"), os.path.join(d, "*", "python", "bin", "python3*"),
                   os.path.join(d, "..", "*", "python", "bin", "python3*")):
        cand += sorted(g for g in glob.glob(patron) if not g.endswith("-config"))
    cand.append(sys.executable)
    for c in cand:
        if c and os.path.exists(c) and subprocess.run([c, "-c", "import numpy"], capture_output=True).returncode == 0:
            return c
    raise SystemExit("No encuentro un python con numpy (Blender trae uno). Define `python:` en el yaml o la variable ASSETGEN_PYTHON.")


# ---- etapa preparar

def blend_final(P):
    """El .blend sobre el que se renderiza: base -> sec -> sec_extra segun lo que pida el yaml."""
    c = P.cfg
    if c["acciones_extra"]:
        return P.p("blend", "sec_extra.blend")
    if c["secundario"] is not None:
        return P.p("blend", "sec.blend")
    return P.p("blend", "base.blend")


def etapa_preparar(P):
    c = P.cfg
    modelo = ruta_rel(c, c["modelo"])
    if not os.path.exists(modelo):
        raise SystemExit(f"No existe el modelo: {modelo}")
    base, sec, extra = P.p("blend", "base.blend"), P.p("blend", "sec.blend"), P.p("blend", "sec_extra.blend")
    simp = dict(c["simplificar"])
    if "paleta" in simp:
        simp["paleta"] = ruta_rel(c, simp["paleta"])
    if not P.hecho(base):
        P.con_blender("simplificar", "simplificar.py", ["--entrada", modelo, "--salida", base] + flags(simp))
    if c["secundario"] is not None and not P.hecho(sec):
        P.con_blender("secundario", "secundario.py", ["--entrada", base, "--salida", sec] + flags(c["secundario"]))
    if c["acciones_extra"] and not P.hecho(extra):
        fuente = sec if c["secundario"] is not None else base
        a = ["--entrada", fuente, "--salida", extra, "--acciones", ",".join(c["acciones_extra"])]
        if c["acciones_extra_params"]:
            a += ["--params", json.dumps(c["acciones_extra_params"])]
        P.con_blender("acciones_extra", "acciones_extra.py", a)
    blend = blend_final(P)
    rd = dict(c["render"])
    rd.setdefault("alto", 128)
    rd.setdefault("escala_desde", "reposo" if "reposo" in c["acciones"] else None)
    if c["nivel"] == "jefe":
        rd.setdefault("paso", 1)       # los frames clave se eligen entre TODOS los frames
    acc = c["acciones"]
    if c["nivel"] == "jefe":    # render por accion: celda propia a medida; es la rejilla de las guias y de los redibujos
        for nom, a in acc.items():
            if P.hecho(P.p("render", nom, "meta.json")):
                continue
            P.con_blender(f"render_{nom}", "render_sprites.py", ["--entrada", blend, "--salida", P.p("render", nom), "--acciones", nom, "--pases"]
                          + _claves(nom, a) + flags(rd))
    comun = P.p("render", "comun")
    if not P.hecho(os.path.join(comun, "meta.json")):
        fr, du, pk = {}, {}, {}
        for nom, a in acc.items():
            if c["nivel"] == "jefe":
                fr[nom] = P.meta("render", nom)["acciones"][nom]["lista_frames"]
                if a["duraciones"]:
                    du[nom] = a["duraciones"]
            elif a["frames"]:
                fr[nom] = a["frames"]
                if a["duraciones"]:
                    du[nom] = a["duraciones"]
            elif a["poses_clave"]:
                pk[nom] = a["poses_clave"]
        args = ["--entrada", blend, "--salida", comun, "--acciones", ",".join(acc), "--pases"] + flags(rd)
        if fr:
            args += ["--frames-clave", texto_por_accion(fr)]
        if du:
            args += ["--duraciones", texto_por_accion(du)]
        if pk:
            args += ["--poses-clave", ",".join(f"{n}={v}" for n, v in pk.items())]
        P.con_blender("render_comun", "render_sprites.py", args)
    base_d = P.p("hojas_base")
    if not P.hecho(os.path.join(base_d, "sheets.json")):
        bd = dict(c["base_dibujada"])
        pal = bd.get("paleta") or c["paleta"]       # sin paleta: k-means sobre todos los frames (--colores)
        if pal:
            bd["paleta"] = ruta_rel(c, pal)
        P.con_python("base_dibujada", "postproceso_sprites.py", ["--entrada", comun, "--salida", base_d, "--estilo", "dibujado"] + flags(bd))


def _claves(nom, a):
    """Argumentos de poses clave de una accion para render_sprites.py (--poses-clave A=N | --frames-clave A=f,f [--duraciones A=d,d])."""
    if a["frames"]:
        r = ["--frames-clave", texto_por_accion({nom: a["frames"]})]
        if a["duraciones"]:
            r += ["--duraciones", texto_por_accion({nom: a["duraciones"]})]
        return r
    if a["poses_clave"]:
        return ["--poses-clave", f"{nom}={a['poses_clave']}"]
    return []


# ---- etapa espejo / guias

def etapa_espejo(P):
    """chequeo de simetria del render comun -> espejo.json (se hace una vez; --forzar lo repite)."""
    ruta = P.p("espejo.json")
    if not P.hecho(ruta):
        u = P.cfg["espejo_umbral"]
        P.con_python("espejo", "chequeo_espejo.py", ["--render", P.p("render", "comun"), "--salida", ruta, "--umbral-silueta", u["silueta"], "--umbral-zonas", u["zonas"]])
    r = json.load(open(ruta))
    log(f"espejo: silueta minima {r['minimo']['silueta']} (umbral {r['umbral_silueta']}), zonas {r['minimo']['zonas']} (umbral {r['umbral_zonas']}) -> "
        + ("simetrico: 5 direcciones" if r["espejo"] else "NO simetrico: 8 direcciones"))
    return r["espejo"]


def espejos_por_accion(P):
    """{accion: bool}. Corre el chequeo solo si alguna accion lo necesita (espejo: auto)."""
    c = P.cfg
    necesita = any((a["espejo"] in (None, "auto")) and c["espejo"] == "auto" for a in c["acciones"].values())
    chequeo = etapa_espejo(P) if necesita else None
    return {n: resolver_espejo(c["espejo"], a["espejo"], chequeo) for n, a in c["acciones"].items()}


def etapa_guias(P):
    c = P.cfg
    if c["nivel"] != "jefe":
        raise SystemExit("guias: solo para nivel jefe")
    esp = espejos_por_accion(P)
    blend = blend_final(P)
    n_frames = {}
    for nom, a in c["acciones"].items():
        meta = P.meta("render", nom)["acciones"][nom]
        n_frames[nom] = meta["frames"]
        dirs = LY.direcciones_reales(esp[nom])
        gj = P.p("guias", nom, "guias.json")
        log(f"guias {nom}: {len(dirs)} direcciones x {meta['frames']} frames ({'espejo' if esp[nom] else 'sin espejo'}), k={a['k']}")
        if P.hecho(gj) and _guias_completas(P, nom, dirs, meta["frames"]):
            continue
        P.con_blender(f"guias_{nom}", "render_guias.py", ["--entrada", blend, "--meta", P.p("render", nom, "meta.json"), "--salida", P.p("guias", nom),
                                                        "--k", a["k"], "--res", c["res_guia"], "--poses", ",".join(poses_de_guia(nom, dirs, meta["lista_frames"]))])
    layout = construir_layout(c, esp, n_frames)
    json.dump(layout, open(P.p("layout.json"), "w"), indent=1)
    concepto = ruta_rel(c, c["concepto"])
    if not os.path.exists(concepto):
        raise SystemExit(f"No existe el concepto: {concepto}")
    os.makedirs(P.p("refs"), exist_ok=True)
    shutil.copyfile(concepto, P.p("refs", "concepto.png"))
    escribir_planes(P, layout)


def _guias_completas(P, nom, dirs, n):
    return all(os.path.exists(P.p("guias", nom, f"{LY.nombre_pose(nom, d, k)}_prof.png")) for d in dirs for k in range(n))


def escribir_planes(P, layout=None):
    """plan/plan_ancla.json y plan/plan_resto.json (rutas `ref` relativas a la carpeta de salida = --entrada de `assetgen editar`)."""
    c = P.cfg
    layout = layout or json.load(open(P.p("layout.json")))
    r = c["redibujo"]
    frases = {n: a["frase"] for n, a in c["acciones"].items() if a["frase"]}
    planes = PR.generar(layout, "refs/concepto.png", c["descripcion"], c["ancla"], frases=frases, orientaciones=_orientaciones(c),
                        semilla=int(r.get("semilla", 11)), pasos=int(r.get("pasos", 8)), lado=int(r.get("lado", 1024)),
                        existe=lambda ref: os.path.exists(P.p(ref)))
    os.makedirs(P.p("plan"), exist_ok=True)
    for k, plan in planes.items():
        ruta = P.p("plan", f"plan_{k}.json")
        if plan:
            json.dump(plan, open(ruta, "w"), indent=1, ensure_ascii=False)
            log(f"plan {k}: {len(plan['jobs'])} trabajos -> {os.path.relpath(ruta, P.out)}")
        elif os.path.exists(ruta):
            os.remove(ruta)
    return planes


def _orientaciones(c):
    o = c.get("orientaciones")
    return dict(PR.ORIENTACION, **o) if isinstance(o, dict) else None


# ---- etapa redibujar

def etapa_redibujar(P):
    c = P.cfg
    if c["nivel"] != "jefe":
        log("redibujar: nivel base, sin redibujo")
        return
    layout_p = P.p("layout.json")
    if not os.path.exists(layout_p):
        raise SystemExit("redibujar: falta layout.json (corre `assetgen sprites guias`)")
    layout = json.load(open(layout_p))
    crudo = P.p("redibujo", "crudo")
    os.makedirs(crudo, exist_ok=True)
    if c["redibujos_previos"]:
        previos = ruta_rel(c, c["redibujos_previos"])
        n = 0
        for f in sorted(glob.glob(os.path.join(previos, "*_qp.png"))):
            dst = os.path.join(crudo, os.path.basename(f))
            if not os.path.exists(dst):
                shutil.copyfile(f, dst)
                n += 1
        log(f"redibujos previos: {n} copiados de {previos}")
    pendientes = faltan_crudos(layout, P.out)
    log(f"redibujar: {len(pendientes)} imagen(es) por generar de {sum(a['frames'] * len(a['direcciones']) for a in layout['acciones'].values())}")
    if not pendientes and not getattr(P.args, "forzar_redibujo", False):
        log("redibujar: nada que generar")
        return
    for k in ("ancla", "resto"):
        planes = escribir_planes(P, layout)          # recalcula: tras el plan ancla, el resto lo usa como {ref}
        plan = planes[k]
        if not plan:
            continue
        ruta = P.p("plan", f"plan_{k}.json")
        if k == "resto" and P.dry:
            ancla_ok = all(os.path.exists(P.p(j["imagenes"][2]["ref"])) for j in plan["jobs"] if len(j["imagenes"]) > 2 and "ref" in j["imagenes"][2])
            if not ancla_ok:
                log("dry-run: el plan 'resto' depende de los redibujos de la accion ancla, que aun no existen (se validara despues de generarlos)")
                continue
        a = argparse.Namespace(**vars(P.args))
        a.plan, a.entrada, a.out = ruta, P.out, crudo
        a.forzar = bool(getattr(P.args, "forzar_redibujo", False))
        log(f"redibujar: plan {k}")
        cmd_editar(a)


def faltan_crudos(layout, raiz):
    """Ids `<accion>_<dir>_<k>_qp` de las poses reales sin redibujo en disco."""
    out = []
    for nom, a in layout["acciones"].items():
        for d in a["direcciones"]:
            for k in range(a["frames"]):
                i = LY.nombre_sprite(nom, d, k)
                if not os.path.exists(os.path.join(raiz, a["crudo"], i + ".png")):
                    out.append(i)
    return out


# ---- etapa ensamblar

def etapa_ensamblar(P):
    c = P.cfg
    gd = dict(c["godot"])
    if c["nivel"] == "base":
        hojas = P.p("hojas_base")
        if not os.path.exists(os.path.join(hojas, "sheets.json")):
            raise SystemExit("ensamblar: falta hojas_base (corre `assetgen sprites preparar`)")
    else:
        hojas = ensamblar_jefe(P)
    proyecto = P.p("godot")
    if not P.hecho(os.path.join(proyecto, "project.godot")):
        args = ["--hojas", f"V={hojas}", "--proyecto", proyecto, "--nombre", gd.get("nombre", "Demo" + c["personaje"].capitalize())]
        for k in ("escala", "vista", "tile"):
            if gd.get(k) is not None:
                args += ["--" + k, gd[k]]
        if gd.get("demo_mover", len(c["acciones"]) == 5):     # la demo con movimiento de godot_export.py pide exactamente 5 acciones
            args.append("--demo-mover")
        P.correr("godot_export", [sys.executable, os.path.join(PIXELART, "godot_export.py")] + [str(a) for a in args], timeout=300)


def ensamblar_jefe(P):
    c = P.cfg
    layout_p = P.p("layout.json")
    if not os.path.exists(layout_p):
        raise SystemExit("ensamblar: falta layout.json (corre `assetgen sprites guias`)")
    layout = json.load(open(layout_p))
    faltan = faltan_crudos(layout, P.out)
    if faltan:
        raise SystemExit(f"ensamblar: faltan {len(faltan)} redibujo(s) en redibujo/crudo (p. ej. {', '.join(faltan[:4])}); corre `assetgen sprites redibujar`")
    acc = layout["acciones"]
    ens = P.p("ensamble")
    # 1. paleta: la del yaml o extraida de los redibujos (silueta = guia de profundidad de cada pose, no el relleno por saturacion)
    pal = P.p("ensamble", "paleta.txt")
    if c["paleta"]:
        pal_yaml = ruta_rel(c, c["paleta"])
        if not os.path.exists(pal_yaml):
            raise SystemExit(f"No existe la paleta: {pal_yaml}")
        os.makedirs(ens, exist_ok=True)
        shutil.copyfile(pal_yaml, pal)
    elif not P.hecho(pal):
        imgs, masc = [], []
        for nom, a in acc.items():
            for d in a["direcciones"]:
                for k in range(a["frames"]):
                    imgs.append(P.p(a["crudo"], LY.nombre_sprite(nom, d, k) + ".png"))
                    masc.append(P.p(a["guias"], LY.nombre_pose(nom, d, k) + "_prof.png"))
        P.con_python("paleta", "extraer_paleta.py", ["--imagenes"] + imgs + ["--mascaras"] + masc + ["--salida", pal, "--colores", c["paleta_colores"]])
    # 2. rampas comunes de todas las acciones
    opciones = ["--mascara-guia", "--reduccion", "media"] + flags(c["posproceso"])
    rampas = P.p("ensamble", "rampas.json")
    if c["rampas"]:      # rampas ya hechas (p. ej. de otro personaje o de una corrida anterior): no se recalculan
        r_yaml = ruta_rel(c, c["rampas"])
        if not os.path.exists(r_yaml):
            raise SystemExit(f"No existe el archivo de rampas: {r_yaml}")
        os.makedirs(ens, exist_ok=True)
        shutil.copyfile(r_yaml, rampas)
    elif not P.hecho(rampas):
        conj = [f"{n}={P.p(a['guias'], 'guias.json')}:{P.p(a['crudo'])}:{P.p(a['render'])}" for n, a in acc.items()]
        P.con_python("rampas", "rampas_comunes.py", ["--paleta", pal, "--salida", rampas] + conj + ["--opciones"] + opciones, timeout=1800)
    # 3. posproceso por accion (color fijo por zona), en paralelo
    def post(nom):
        a = acc[nom]
        sal = P.p(a["sprites"])
        if P.hecho(*[os.path.join(sal, LY.nombre_sprite(nom, d, k) + ".png") for d in a["direcciones"] for k in range(a["frames"])]):
            return 0
        return P.con_python(f"post_{nom}", "redibujo_post.py",
                            ["--guias", P.p(a["guias"], "guias.json"), "--paleta", pal, "--imagenes", P.p(a["crudo"]), "--salida", sal, "--color-zona", P.p(a["render"]),
                             "--igualar-L", "--rampas-zona", rampas] + opciones, timeout=1800)
    with ThreadPoolExecutor(max_workers=max(1, min(len(acc), os.cpu_count() or 1, 5))) as ex:
        list(ex.map(post, list(acc)))
    # 4. pies 3D, 5. colocacion, 6. hojas
    if any(a["pies"] for a in acc.values()) and not P.hecho(*[P.p(a["pies"], LY.nombre_sprite(n, a["direcciones"][-1], a["frames"] - 1) + ".png") for n, a in acc.items() if a["pies"]]):
        P.con_python("pies", "pies_3d.py", ["--layout", layout_p], timeout=1800)
    col = P.p("ensamble", "colocacion.json")
    if not P.hecho(col):
        P.con_python("colocacion", "colocacion.py", ["--layout", layout_p, "--salida", col], timeout=3600)
    hojas = P.p("hojas")
    P.con_python("hojas", "armar_hojas.py", ["--layout", layout_p, "--destino", hojas, "--anclar", col, "--espejo"])   # rapido: siempre se rehace
    return hojas


# ----------------------------------------------------------------------------- comando

def cmd_sprites(args):
    cfg = cargar_config(args.config)
    out = args.out or ruta_rel(cfg, cfg["salida"] or (os.path.splitext(os.path.basename(cfg["_yaml"]))[0] + "_salida"))
    P = Proyecto(cfg, out, args)
    funciones = {"preparar": etapa_preparar, "guias": etapa_guias, "redibujar": etapa_redibujar, "ensamblar": etapa_ensamblar}
    if args.etapa == "espejo":
        etapa_espejo(P)
        return 0
    etapas = etapas_de(cfg["nivel"], args.etapa)
    log(f"sprites '{cfg['personaje']}' (nivel {cfg['nivel']}): etapas {', '.join(etapas)} -> {out}")
    t0 = time.time()
    for e in etapas:
        t1 = time.time()
        log(f"== etapa {e}")
        funciones[e](P)
        P.tiempos["etapa_" + e] = round(time.time() - t1, 1)
        log(f"== etapa {e} lista en {time.time() - t1:.0f}s")
        if P.dry and e == "redibujar" and etapas[-1] != e:
            log("dry-run: se detiene despues de redibujar (no hay imagenes nuevas para ensamblar)")
            break
    P.guardar_tiempos()
    log(f"sprites: listo en {time.time() - t0:.0f}s")
    return 0
