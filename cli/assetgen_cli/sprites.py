"""`assetgen sprites`: de un GLB riggeado a hojas de sprites pixel art isometricos (8 direcciones) y una demo en Godot.

Uso:  assetgen sprites <etapa> --config sprites.yaml [--out DIR] [--forzar] [--forzar-redibujo] [--dry-run] [opciones de pod]
Etapas (en este orden; `todo` las corre todas):
  preparar   simplificar -> movimiento secundario -> acciones extra -> render por accion (jefe) -> render comun -> base dibujada automatica
  guias      (jefe) chequeo de simetria (espejo: auto) + guias de profundidad por accion/direccion REAL + planes de redibujo
  redibujar  (jefe) `assetgen editar` (Qwen-Image-Edit-2511 en un pod) con los planes; respeta --dry-run y --presupuesto
  ensamblar  paleta -> rampas comunes -> posproceso con color por zona -> pies 3D -> colocacion -> hojas (espejo) -> proyecto Godot
  espejo     solo el chequeo de simetria (diagnostico)
  unir       (nivel base con capas_cuerpo) --con OTRO.yaml [--base CUERPO.yaml]: mide el desajuste en px de las uniones al mezclar capas de cuerpo de dos
             modelos apilando por indice de celda (falla si celda/pivote/frames difieren); con --base, los huecos con ese cuerpo completo debajo
  mezclar    --piezas cabeza=a.yaml,torso=b.yaml,brazos=a.yaml,piernas=c.yaml [--base c.yaml] --accion caminar --out mezcla.png: hoja de vista previa
             (8 direcciones x frames, fondo #14161f, x2) de la mezcla apilada por indice (sin --config)
  zonas      (tras preparar) lista las zonas de color del render comun (id, region, color, nombre): las claves de `colores_zona`
Con `nivel: base` no hay guias ni redibujo: solo render + base dibujada + exportacion ($0 de GPU).
Equipo: `equipo:` pega props GLB a huesos (nivel base: con `capa: true` cada prop sale en su propia hoja apilable), `exagerar:` escala
cabeza/manos/equipo en pose y `colores_zona:` fija el color de zonas (ver cli/README.md y ejemplos/sprites_equipo.yaml). Con nivel jefe: solo equipo
sin capas, exagerar y colores_zona (sin capas_cuerpo; `render.igual_que` si, para acciones nuevas de un personaje ya redibujado); con equipo en las manos el espejo auto = 8 direcciones.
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
TIMEOUT_BLENDER_S = int(os.environ.get("ASSETGEN_TIMEOUT_BLENDER", "900"))    # s por paso de Blender; subir con la maquina cargada (p. ej. render comun de muchas acciones x 4 capas)

# claves permitidas de cada bloque del yaml -> flag del script (guion bajo -> guion). bool = flag sin valor; lista = se une con comas
PERMITIDAS = {
    "simplificar": {"caras", "metodo", "colores", "paleta", "suavizado", "bloque", "bandas", "zonas", "zonas_suavizado", "zonas_isla", "zonas_rig", "zonas_pintadas", "zonas_colores", "crudo"},
    "secundario": {"amp_ala", "amp_cola", "amp_tela", "abrir_ala", "elevar_ala", "golpe", "frente", "no_traspasar", "renombrar"},
    "render": {"alto", "paso", "margen", "fps", "luz", "fuerza", "escala_desde", "relleno", "banda_min", "umbrales_luz", "igual_que", "celda", "pivote_px"},
    "base_dibujada": {"colores", "paleta", "contorno_n", "color_contorno", "sin_contorno", "lin_prof", "lin_normal", "sin_lineas", "brillo",
                      "sin_negro_abajo", "contorno_8", "isla", "huerfanos", "oscurecer"},
    "posproceso": {"blanco", "peso_oscuro", "isla", "huerfanos", "oscurecer", "sin_contorno", "racimo", "suavizar", "margen", "familias_zona",
                   "min_familia", "sep_rampa", "l_max_rampa", "min_px_zona", "neutro_zonas", "neutro_canal", "rojo_extra", "rojo_brillo", "modo", "fiel"},
    "godot": {"nombre", "escala", "vista", "tile", "demo_mover", "con", "base"},
    "redibujo": {"semilla", "pasos", "lado"},
}
# posproceso.modo: fiel -> reduccion fiel al dibujo de la IA (`redibujo_fiel.py`); `posproceso.fiel` = sus opciones (clave -> flag; `carpeta`: sufijo de ensamble_<c>/ y hojas_<c>/)
MODOS_POSPROCESO = ("actual", "fiel")
CLAVES_FIEL = {"carpeta", "colores", "max_colores", "peso_paleta", "sep_paleta", "sin_acentos", "radio_acento", "min_acento", "sep_acento", "cobertura", "nitidez",
               "racimo", "umbral_racimo", "contorno", "estabilizar", "estab_max", "isla", "huerfanos", "oscurecer", "sin_contorno", "blanco", "margen"}
CLAVES_ACCION = {"poses_clave", "frames", "duraciones", "k", "pies", "espejo", "frase"}
CLAVES_EQUIPO = {"nombre", "glb", "hueso", "offset", "rot", "escala", "capa", "color"}
CLAVES_EXAGERAR = {"cabeza", "manos", "equipo"}
CAPAS_CUERPO = ("cabeza", "torso", "brazos", "piernas")      # orden de las teclas de ranura
PILA_CUERPO = ("piernas", "torso", "brazos", "cabeza")        # orden de pila, de abajo arriba
CLAVES_TOP = {"capas_cuerpo", "equipo", "exagerar", "colores_zona", "personaje", "nivel", "salida", "modelo", "blender", "python", "simplificar", "secundario", "acciones_extra", "acciones_extra_params", "acciones_extra_script",
              "render", "acciones", "espejo", "espejo_umbral", "ancla", "concepto", "descripcion", "orientaciones", "paleta", "paleta_colores", "rampas",
              "redibujos_previos", "base_dibujada", "posproceso", "redibujo", "godot", "res_guia", "rampa_fija"}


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
    pp_ = out.get("posproceso") or {}
    if pp_.get("modo") is not None and str(pp_["modo"]) not in MODOS_POSPROCESO:
        raise SystemExit(f"{ruta_yaml}: 'posproceso.modo' debe ser {'|'.join(MODOS_POSPROCESO)} (recibido {pp_['modo']!r})")
    if pp_.get("fiel") is not None:
        if not isinstance(pp_["fiel"], dict):
            raise SystemExit(f"{ruta_yaml}: 'posproceso.fiel' debe ser un mapa")
        mal_ = sorted(set(pp_["fiel"]) - CLAVES_FIEL)
        if mal_:
            raise SystemExit(f"{ruta_yaml}: 'posproceso.fiel' no admite: {', '.join(mal_)} (validas: {', '.join(sorted(CLAVES_FIEL))})")
    rd_ = out.get("render") or {}
    if ("celda" in rd_) != ("pivote_px" in rd_):
        raise SystemExit(f"{ruta_yaml}: 'render.celda' y 'render.pivote_px' van juntos")
    for k_ in ("celda", "pivote_px"):
        if k_ in rd_ and not (isinstance(rd_[k_], list) and len(rd_[k_]) == 2 and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in rd_[k_])):
            raise SystemExit(f"{ruta_yaml}: 'render.{k_}' debe ser una lista de dos enteros > 0 (recibido {rd_[k_]!r})")
    if "celda" in rd_ and not (0 < rd_["pivote_px"][0] < rd_["celda"][0] and 0 < rd_["pivote_px"][1] < rd_["celda"][1]):
        raise SystemExit(f"{ruta_yaml}: 'render.pivote_px' {rd_['pivote_px']} cae fuera de 'render.celda' {rd_['celda']}")
    if "celda" in rd_ and rd_.get("igual_que"):
        raise SystemExit(f"{ruta_yaml}: 'render.celda' no se combina con 'render.igual_que' (la celda y el pivote salen de la referencia: ponlos en su yaml)")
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
    out["equipo"] = _validar_equipo(cfg.get("equipo"), ruta_yaml)
    out["exagerar"] = _validar_exagerar(cfg.get("exagerar"), ruta_yaml)
    out["colores_zona"] = _validar_colores_zona(cfg.get("colores_zona"), ruta_yaml)
    rf = cfg.get("rampa_fija") or {}
    if not isinstance(rf, dict) or set(rf) - {"giro", "oscuro"}:
        raise SystemExit(f"{ruta_yaml}: 'rampa_fija' debe ser {{giro: grados, oscuro: factor}} (tonos de las rampas de colores_zona)")
    out["rampa_fija"] = {k: float(v) for k, v in rf.items()}
    cc = _lista(cfg.get("capas_cuerpo")) if not isinstance(cfg.get("capas_cuerpo"), bool) else []
    mal = [x for x in cc if x not in CAPAS_CUERPO]
    if mal or len(set(cc)) != len(cc):
        raise SystemExit(f"{ruta_yaml}: 'capas_cuerpo' admite {', '.join(CAPAS_CUERPO)} sin repetir (recibido {cc})")
    out["capas_cuerpo"] = [c for c in PILA_CUERPO if c in cc]        # orden de pila
    choque = sorted({it["nombre"] for it in out["equipo"]} & set(CAPAS_CUERPO))
    if choque:
        raise SystemExit(f"{ruta_yaml}: el nombre de equipo {choque} choca con una capa de cuerpo ({', '.join(CAPAS_CUERPO)})")
    if out["nivel"] == "jefe":
        # el redibujo con IA parte del render 3D completo: el equipo va PEGADO al personaje (sin capas) en todos los pases (color, zonas,
        # profundidad, pies); las capas apilables y el alineado con otro render no pasan por ese redibujo
        con_capa = [it["nombre"] for it in out["equipo"] if it["capa"]]
        if out["capas_cuerpo"] or con_capa:        # `render.igual_que` SI se admite en jefe: acciones nuevas de un personaje ya redibujado (misma celda, pivote y escala)
            raise SystemExit(f"{ruta_yaml}: con nivel: jefe el equipo va pegado al personaje (capa: false) y no se admiten 'capas_cuerpo' "
                             f"(recibido {out['capas_cuerpo'] or 'no'}) ni props con 'capa: true' (recibido {con_capa or 'ninguno'}): "
                             "las capas apilables son del nivel base (el jefe se redibuja entero con IA a partir del concepto). "
                             "'equipo' (capa: false), 'exagerar' y 'colores_zona' si se admiten.")
        if out["colores_zona"] and cfg.get("rampas"):
            raise SystemExit(f"{ruta_yaml}: 'colores_zona' y 'rampas' (archivo de rampas ya hechas) son incompatibles: las rampas fijas se añaden al calcular las rampas comunes")
    pc = cfg.get("paleta_colores")
    if pc is not None and (isinstance(pc, bool) or not isinstance(pc, int) or pc < 4):
        raise SystemExit(f"{ruta_yaml}: 'paleta_colores' debe ser un entero >= 4 (recibido {pc!r})")
    out["paleta_colores_yaml"] = pc          # None = el defecto de cada nivel (jefe 32, base 24 del posproceso)
    out["descripcion"] = str(cfg.get("descripcion") or "the same character design")
    out["paleta_colores"] = int(cfg.get("paleta_colores", 32))
    out["res_guia"] = int(cfg.get("res_guia", 1024))
    out["personaje"] = str(cfg.get("personaje") or "personaje")
    return out


HEX = re.compile(r"#?[0-9a-fA-F]{6}")


def _hex(v, donde):
    if not isinstance(v, str) or not HEX.fullmatch(v.strip()):
        raise SystemExit(f"{donde}: se esperaba un color #rrggbb (recibido {v!r})")
    return "#" + v.strip().lstrip("#").lower()


def _vec3(v, donde, defecto):
    if v is None:
        return list(defecto)
    if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        raise SystemExit(f"{donde}: se esperaba una lista de 3 numeros [x, y, z] (recibido {v!r})")
    return [float(x) for x in v]


def _validar_equipo(v, ruta_yaml):
    """equipo: lista de {nombre, glb, hueso, offset, rot, escala, capa, color} -> lista normalizada (glb sin resolver)."""
    if v is None:
        return []
    if not isinstance(v, list):
        raise SystemExit(f"{ruta_yaml}: 'equipo' debe ser una lista de props")
    out, vistos = [], set()
    for i, it in enumerate(v):
        d = f"{ruta_yaml}: equipo[{i}]"
        if not isinstance(it, dict):
            raise SystemExit(f"{d} debe ser un mapa")
        mal = sorted(set(it) - CLAVES_EQUIPO)
        if mal:
            raise SystemExit(f"{d}: claves desconocidas: {', '.join(mal)} (validas: {', '.join(sorted(CLAVES_EQUIPO))})")
        nom = str(it.get("nombre") or "")
        if not re.fullmatch(r"[a-z][a-z0-9]*", nom):
            raise SystemExit(f"{d}: 'nombre' obligatorio, en minusculas y digitos sin guiones (da nombre a la capa y a las carpetas; recibido {it.get('nombre')!r})")
        if nom in vistos:
            raise SystemExit(f"{d}: nombre '{nom}' repetido")
        vistos.add(nom)
        if not it.get("glb"):
            raise SystemExit(f"{d} ({nom}): falta 'glb' (ruta relativa al yaml)")
        if not it.get("hueso") or not isinstance(it["hueso"], str):
            raise SystemExit(f"{d} ({nom}): falta 'hueso' (mano_r | mano_l | cabeza | nombre exacto de un hueso)")
        esc = it.get("escala", 1.0)
        if isinstance(esc, bool) or not isinstance(esc, (int, float)) or not 0.01 <= esc <= 100:
            raise SystemExit(f"{d} ({nom}): 'escala' debe ser un numero entre 0.01 y 100 (recibido {esc!r})")
        capa = it.get("capa", False)
        if not isinstance(capa, bool):
            capa = _tri(capa, f"{d} ({nom}): capa") == "si"
        out.append({"nombre": nom, "glb": str(it["glb"]), "hueso": str(it["hueso"]), "offset": _vec3(it.get("offset"), f"{d} ({nom}): offset", (0, 0, 0)),
                    "rot": _vec3(it.get("rot"), f"{d} ({nom}): rot", (0, 0, 0)), "escala": float(esc), "capa": capa,
                    "color": _hex(it["color"], f"{d} ({nom}): color") if it.get("color") else None})
    return out


def _validar_exagerar(v, ruta_yaml):
    """exagerar: {cabeza, manos, equipo} -> {clave: factor} (solo las dadas; 0.3..4)."""
    if v is None:
        return {}
    if not isinstance(v, dict):
        raise SystemExit(f"{ruta_yaml}: 'exagerar' debe ser un mapa {{cabeza: 1.25, manos: 1.1, equipo: 1.3}}")
    mal = sorted(set(v) - CLAVES_EXAGERAR)
    if mal:
        raise SystemExit(f"{ruta_yaml}: 'exagerar' no admite: {', '.join(mal)} (validas: {', '.join(sorted(CLAVES_EXAGERAR))})")
    out = {}
    for k, f in v.items():
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not 0.3 <= f <= 4:
            raise SystemExit(f"{ruta_yaml}: exagerar.{k} debe ser un factor entre 0.3 y 4 (recibido {f!r})")
        out[k] = float(f)
    return out


def _validar_colores_zona(v, ruta_yaml):
    """colores_zona: {zona|region|prop: '#hex'} -> {str: '#rrggbb'}."""
    if v is None:
        return {}
    if not isinstance(v, dict):
        raise SystemExit(f"{ruta_yaml}: 'colores_zona' debe ser un mapa {{zona: \"#rrggbb\"}}")
    return {str(k): _hex(c, f"{ruta_yaml}: colores_zona.{k}") for k, c in v.items()}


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


def equipo_asimetrico(c):
    """True si el equipo rompe la simetria izquierda/derecha: algun prop va en un hueso que no es `cabeza` (escudo en una mano, arma en la otra)."""
    return any(it["hueso"] != "cabeza" for it in c.get("equipo") or [])


def resolver_espejo(global_, de_accion, chequeo=None, asimetrico=False):
    """True si la accion se redibuja con espejo (5 direcciones). de_accion: si|no|auto|None (hereda); global_: si|no|auto; chequeo: bool del chequeo de simetria;
    asimetrico: el equipo es asimetrico (props en manos): `auto` resuelve a 8 direcciones reales sin necesitar el chequeo (`si` explicito se respeta)."""
    v = de_accion if de_accion not in (None, "auto") else global_
    if v == "si":
        return True
    if v == "no":
        return False
    if asimetrico:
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
    if hay_equipo(c):
        return P.p("blend", "equipo.blend")
    if c["acciones_extra"]:
        return P.p("blend", "sec_extra.blend")
    if c["secundario"] is not None:
        return P.p("blend", "sec.blend")
    return P.p("blend", "base.blend")


def hay_equipo(c):
    """Hay que correr equipo.py (props pegados a huesos y/o proporciones exageradas)."""
    return bool(c["equipo"] or c["exagerar"] or c["capas_cuerpo"])


def firma(P, nombre, datos):
    """Compara `datos` (JSON) con los de la corrida anterior (firmas/<nombre>.json) y los guarda. True = iguales (o primera vez con `datos` vacio)."""
    ruta = P.p("firmas", nombre + ".json")
    nuevo = json.dumps(datos, sort_keys=True, ensure_ascii=False)
    previo = open(ruta).read() if os.path.exists(ruta) else json.dumps({} if nombre in ("equipo", "godot", "zonas_jefe") else datos, sort_keys=True, ensure_ascii=False)
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    open(ruta, "w").write(nuevo)
    return nuevo == previo


def _invalidar(P, *rutas):
    for r in rutas:
        if os.path.isdir(r):
            shutil.rmtree(r)
        elif os.path.exists(r):
            os.remove(r)


def cfg_equipo(P):
    """equipo_cfg.json: equipo con las rutas de GLB absolutas + exagerar (lo lee equipo.py)."""
    c = P.cfg
    items = []
    for it in c["equipo"]:
        glb = ruta_rel(c, it["glb"])
        if not os.path.exists(glb):
            raise SystemExit(f"equipo '{it['nombre']}': no existe el GLB {glb}")
        items.append(dict(it, glb=glb))
    return {"equipo": items, "exagerar": c["exagerar"], "capas_cuerpo": c["capas_cuerpo"]}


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
        script_extra = c.get("acciones_extra_script") or "acciones_extra.py"      # p.ej. acciones_cuadrupedo.py (perros, lobos...); por defecto el de bipedos/criaturas
        if script_extra not in ("acciones_extra.py", "acciones_cuadrupedo.py"):
            raise SystemExit(f"'acciones_extra_script' debe ser acciones_extra.py o acciones_cuadrupedo.py (no {script_extra!r})")
        P.con_blender("acciones_extra", script_extra, a)
    if hay_equipo(c) or os.path.exists(P.p("firmas", "equipo.json")):
        cfg_eq = cfg_equipo(P) if hay_equipo(c) else {}
        sello = dict(cfg_eq, _fuente=[os.path.getmtime(f) for f in (sec if c["secundario"] is not None else base,) if os.path.exists(f)],
                     _glb=[[os.path.getmtime(it["glb"]), os.path.getsize(it["glb"])] for it in cfg_eq.get("equipo", [])]) if cfg_eq else {}
        if not firma(P, "equipo", sello):
            log("equipo/exagerar cambiaron: se rehacen equipo.blend, el render comun y las hojas")
            _invalidar(P, P.p("blend", "equipo.blend"), P.p("render", "comun"), P.p("hojas_base"), P.p("godot", "project.godot"))
        if cfg_eq and not P.hecho(P.p("blend", "equipo.blend")):
            fuente = extra if c["acciones_extra"] else (sec if c["secundario"] is not None else base)
            cfg_json = P.p("blend", "equipo_cfg.json")
            json.dump(cfg_eq, open(cfg_json, "w"), indent=1)
            P.con_blender("equipo", "equipo.py", ["--entrada", fuente, "--salida", P.p("blend", "equipo.blend"), "--config", cfg_json])
    blend = blend_final(P)
    rd = dict(c["render"])
    igual = rd.pop("igual_que", None)
    meta_ref = None
    if igual:       # mismas escala, pivote de mundo, frames y duraciones que otro render (mezclar capas de modelos distintos con el mismo esqueleto)
        ruta_ref = ruta_rel(c, igual)
        if os.path.isdir(ruta_ref):
            ruta_ref = os.path.join(ruta_ref, "meta.json")
        if not os.path.exists(ruta_ref):
            raise SystemExit(f"render.igual_que: no existe {ruta_ref} (meta.json del render comun del otro personaje: <salida>/render/comun/meta.json)")
        meta_ref = json.load(open(ruta_ref))
    sello_render = {"rd": rd, "ref": meta_ref}
    if meta_ref:
        sello_render["celda_igual"] = 1      # con igual_que la celda y el pivote se IMPONEN (la ref manda): rehace los renders hechos antes sin esto
    if not firma(P, "render", sello_render):
        log("render cambio: se rehacen el render comun y las hojas")
        _invalidar(P, P.p("render", "comun"), P.p("hojas_base"), P.p("godot", "project.godot"))
        if c["nivel"] == "jefe":     # el render por accion (rejilla de las guias) tambien depende de render.alto/escala: se rehace con sus guias
            _invalidar(P, *[P.p(d, nom) for nom in c["acciones"] for d in ("render", "guias")])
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
        if meta_ref:
            for nom in acc:
                ma = (meta_ref.get("acciones") or {}).get(nom)
                if not ma and c["nivel"] == "jefe":
                    continue        # accion NUEVA de un personaje ya redibujado: usa sus propios frames/duraciones (celda, pivote y escala si vienen de la referencia)
                if not ma:
                    raise SystemExit(f"render.igual_que: el otro render no tiene la accion '{nom}'")
                fr[nom], du[nom] = ma["lista_frames"], ma.get("duracion") or []
                if not du[nom]:
                    del du[nom]
                pk.pop(nom, None)
            rd = dict(rd, escala_px=meta_ref["px_por_unidad"], fps=meta_ref["fps"], celda=meta_ref["celda"], pivote_px=meta_ref["pivote"])
        args = ["--entrada", blend, "--salida", comun, "--acciones", ",".join(acc), "--pases"] + flags(rd)
        if meta_ref:        # con `=`: un valor que empieza por `-` (coordenada negativa) no se confunde con una opcion
            args.append("--pivote-mundo=" + ",".join(repr(float(x)) for x in meta_ref["pivote_mundo"]))
        if fr:
            args += ["--frames-clave", texto_por_accion(fr)]
        if du:
            args += ["--duraciones", texto_por_accion(du)]
        if pk:
            args += ["--poses-clave", ",".join(f"{n}={v}" for n, v in pk.items())]
        P.con_blender("render_comun", "render_sprites.py", args)
    base_d = P.p("hojas_base")
    bd = dict(c["base_dibujada"])
    if c["paleta_colores_yaml"] and "colores" not in bd:
        bd["colores"] = c["paleta_colores_yaml"]         # `paleta_colores:` del personaje (colores del k-means de la base dibujada)
    if c["colores_zona"]:
        bd["colores_zona"] = P.p("blend", "colores_zona.json")
    sello_post = {"bd": {k: v for k, v in bd.items() if k != "colores_zona"}, "zonas": c["colores_zona"], "paleta": c["paleta"]}
    if not firma(P, "post", sello_post):
        log("paleta/colores_zona cambiaron: se rehacen las hojas base")
        _invalidar(P, base_d, P.p("godot", "project.godot"))
    if not P.hecho(os.path.join(base_d, "sheets.json")):
        pal = bd.get("paleta") or c["paleta"]       # sin paleta: k-means sobre todos los frames (--colores)
        if pal:
            bd["paleta"] = ruta_rel(c, pal)
        if c["colores_zona"]:
            json.dump(c["colores_zona"], open(bd["colores_zona"], "w"), indent=1)
        P.con_python("base_dibujada", "postproceso_sprites.py", ["--entrada", comun, "--salida", base_d, "--estilo", "dibujado"] + flags(bd))
    if meta_ref:        # las hojas de TODAS las capas y acciones deben coincidir con las de la referencia (Godot apila por indice de celda)
        verificar_igual_que(P, ruta_ref, base_d)


def verificar_igual_que(P, ruta_meta_ref, hojas):
    """Con render.igual_que: celda, pivote, direcciones, acciones, frames (y su instante del clip) y duraciones de las hojas, del cuerpo y de cada capa,
    iguales a las de la referencia. Si la referencia aun no tiene hojas, solo se avisa."""
    import compat_hojas as CH
    ref_hojas = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(ruta_meta_ref))), "hojas_base")
    if not os.path.exists(os.path.join(ref_hojas, "sheets.json")):
        log(f"igual_que: la referencia no tiene {ref_hojas}/sheets.json: no se comprueba la igualdad de hojas (corre `preparar` de ella)")
        return
    ref_m, mio = CH.cargar(ref_hojas), CH.cargar(hojas)
    if P.cfg.get("nivel") == "jefe":   # acciones nuevas respecto a la referencia: solo se exige la igualdad de las acciones que tienen las dos (mismo orden)
        comunes = [a for a in ref_m["sh"]["acciones"] if a in mio["sh"]["acciones"]]
        ref_m["sh"] = dict(ref_m["sh"], acciones={a: ref_m["sh"]["acciones"][a] for a in comunes})
        mio["sh"] = dict(mio["sh"], acciones={a: mio["sh"]["acciones"][a] for a in comunes})
        nuevas = [a for a in mio["sh"]["acciones"] if a not in comunes]
        if nuevas:
            log("igual_que: acciones nuevas respecto a la referencia (solo celda, pivote y escala iguales): " + ", ".join(nuevas))
    CH.exigir({"ref": ref_m, P.cfg["personaje"]: mio})
    sh = json.load(open(os.path.join(hojas, "sheets.json")))
    log(f"igual_que: hojas iguales a la referencia (celda {sh['celda']}, pivote {sh['pivote']}, frames "
        + ", ".join(f"{a} {v['frames']}" for a, v in sh["acciones"].items()) + ")")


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
    """{accion: bool}. Corre el chequeo solo si alguna accion lo necesita (espejo: auto). Con equipo asimetrico (props en manos) `auto` = 8 direcciones reales
    (el escudo y el arma cambiarian de mano al voltear); `espejo: si` se respeta pero avisa."""
    c = P.cfg
    asim = equipo_asimetrico(c)
    auto = [(a["espejo"] in (None, "auto")) and c["espejo"] == "auto" for a in c["acciones"].values()]
    if asim:
        if any(auto):
            log("espejo: auto con equipo en las manos (" + ", ".join(it["nombre"] for it in c["equipo"] if it["hueso"] != "cabeza") + ") -> 8 direcciones reales, sin voltear")
        forzadas = [n for n, a in c["acciones"].items() if (a["espejo"] if a["espejo"] not in (None, "auto") else c["espejo"]) == "si"]
        if forzadas:
            log("AVISO: espejo: si con equipo asimetrico en " + ", ".join(forzadas) + ": las direcciones volteadas cambian el escudo y el arma de mano")
    chequeo = etapa_espejo(P) if any(auto) and not asim else None
    return {n: resolver_espejo(c["espejo"], a["espejo"], chequeo, asim) for n, a in c["acciones"].items()}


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
    # El plan usa refs/concepto.png (copiado en `guias`): si el yaml cambio de concepto despues, el redibujo usaria el viejo sin avisar.
    concepto, copia = ruta_rel(c, c["concepto"]), P.p("refs", "concepto.png")
    if os.path.exists(concepto) and (not os.path.exists(copia) or open(concepto, "rb").read() != open(copia, "rb").read()):
        log(f"redibujar: el concepto cambio ({c['concepto']}): se actualiza refs/concepto.png")
        os.makedirs(P.p("refs"), exist_ok=True)
        shutil.copyfile(concepto, copia)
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
        if k == "resto" and getattr(P.args, "solo_ancla", False):
            log("redibujar: --solo-ancla, el resto queda para otra corrida (revisa primero el ancla)")
            break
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
        if modo_posproceso(P) == "fiel":      # modo fiel: solo hojas_<carpeta>/ (revision); no toca godot/ ni hojas/
            return
    proyecto = P.p("godot")
    sello_g = {"gd": gd, "hojas": [os.path.getmtime(os.path.join(hojas, "sheets.json"))] + [
        os.path.getmtime(p) for p in (os.path.join(r, "sheets.json") for r in [
            (lambda r: r if os.path.exists(os.path.join(r, "sheets.json")) else os.path.join(r, "hojas_base"))(ruta_rel(c, v)) for v in (gd.get("con") or {}).values()])
        if os.path.exists(p)]}
    if not firma(P, "godot", sello_g):
        _invalidar(P, os.path.join(proyecto, "project.godot"))
    if not P.hecho(os.path.join(proyecto, "project.godot")):
        args = ["--hojas", f"V={hojas}"]
        for nombre, ruta in (gd.get("con") or {}).items():     # otros modelos (juegos de armadura) para mezclar capas en la demo: godot: {con: {B: ../otro/salida_b}}
            r = ruta_rel(c, ruta)
            r = r if os.path.exists(os.path.join(r, "sheets.json")) else os.path.join(r, "hojas_base")
            if not os.path.exists(os.path.join(r, "sheets.json")):
                raise SystemExit(f"godot.con.{nombre}: no encuentro sheets.json en {r} (corre `preparar` de ese modelo)")
            args.append(f"{nombre}={r}")
        if gd.get("base"):      # cuerpo completo de ese modelo (`V` = este personaje o un nombre de `con`) debajo de la pila de capas
            if str(gd["base"]) not in ["V"] + list((gd.get("con") or {})):
                raise SystemExit(f"godot.base: '{gd['base']}' no es V (este personaje) ni uno de godot.con ({', '.join((gd.get('con') or {})) or 'vacio'})")
            args += ["--base", str(gd["base"])]
        args += ["--proyecto", proyecto, "--nombre", gd.get("nombre", "Demo" + c["personaje"].capitalize())]
        for k in ("escala", "vista", "tile"):
            if gd.get(k) is not None:
                args += ["--" + k, gd[k]]
        gexe = globalcfg.godot_exe()
        if gexe:
            args += ["--godot", gexe]
        if gd.get("demo_mover", len(c["acciones"]) == 5):     # la demo con movimiento de godot_export.py pide exactamente 5 acciones
            args.append("--demo-mover")
        P.correr("godot_export", [sys.executable, os.path.join(PIXELART, "godot_export.py")] + [str(a) for a in args], timeout=300)


def colores_fijos_jefe(c):
    """{clave de zona: '#rrggbb'} de un jefe: `color` de cada prop (todas sus zonas) y `colores_zona` (manda). Los props sin `color` conservan los colores de la IA."""
    fijos = {it["nombre"]: it["color"] for it in c["equipo"] if it["color"]}
    fijos.update(c["colores_zona"])
    return fijos


def modo_posproceso(P):
    """'actual' (rampas por zona) o 'fiel' (reduccion fiel al dibujo): `--posproceso` de la linea de comandos manda sobre `posproceso.modo` del yaml."""
    return str(getattr(P.args, "modo_posproceso", None) or P.cfg["posproceso"].get("modo") or "actual")


def ensamblar_jefe_fiel(P, layout):
    """Modo fiel: paleta comun del personaje (k-means OKLab sobre TODOS sus crudos) -> reduccion por area -> limpieza suave -> contorno -> colocacion -> hojas.
    Escribe en ensamble_<c>/ y hojas_<c>/ (c = `posproceso.fiel.carpeta`, defecto `fiel`): NO toca ensamble/, hojas/ ni godot/. Sin pies 3D ni lineas 3D."""
    c = P.cfg
    fc = dict(c["posproceso"].get("fiel") or {})
    carpeta = str(fc.pop("carpeta", "fiel"))
    ens, hojas = P.p("ensamble_" + carpeta), P.p("hojas_" + carpeta)
    comunes_ = {k: v for k, v in c["posproceso"].items() if k in ("blanco", "isla", "huerfanos", "oscurecer", "sin_contorno", "margen")}
    opciones = flags({**comunes_, **fc})
    layout_p = P.p("layout.json")
    crudos = [os.path.getmtime(f) for f in glob.glob(P.p("redibujo", "crudo", "*_qp.png"))]
    if not firma(P, "fiel_" + carpeta, {"opciones": opciones, "paleta": c["paleta"], "crudos": [len(crudos), max(crudos or [0])]}):
        log("opciones del modo fiel o crudos cambiaron: se rehacen paleta, sprites y hojas fieles")
        _invalidar(P, ens, hojas)
    os.makedirs(ens, exist_ok=True)
    pal = os.path.join(ens, "paleta.txt")
    if c["paleta"]:
        pal_yaml = ruta_rel(c, c["paleta"])
        if not os.path.exists(pal_yaml):
            raise SystemExit(f"No existe la paleta: {pal_yaml}")
        shutil.copyfile(pal_yaml, pal)
    elif not P.hecho(pal):
        P.con_python("fiel_paleta", "redibujo_fiel.py", ["--layout", layout_p, "--paleta-salida", pal, "--solo-paleta"] + opciones, timeout=1800)
    lay = json.load(open(layout_p))
    for nom, a in lay["acciones"].items():      # layout propio: sprites en ensamble_<c>/, sin pies 3D
        a["sprites"], a["pies"], a["pies_frames"] = f"ensamble_{carpeta}/sprites/{nom}", None, None
    layout_f = P.p(f"layout_{carpeta}.json")
    json.dump(lay, open(layout_f, "w"), indent=1)
    acc = lay["acciones"]

    def post(nom):
        a = acc[nom]
        sal = P.p(a["sprites"])
        if P.hecho(*[os.path.join(sal, LY.nombre_sprite(nom, d, k) + ".png") for d in a["direcciones"] for k in range(a["frames"])]):
            return 0
        return P.con_python(f"fiel_{nom}", "redibujo_fiel.py", ["--layout", layout_p, "--paleta", pal, "--sprites-raiz", os.path.join(ens, "sprites"), "--acciones", nom] + opciones, timeout=1800)
    with ThreadPoolExecutor(max_workers=max(1, min(len(acc), os.cpu_count() or 1, 5))) as ex:
        list(ex.map(post, list(acc)))
    col = os.path.join(ens, "colocacion.json")
    if not P.hecho(col):
        P.con_python("fiel_colocacion", "colocacion.py", ["--layout", layout_f, "--salida", col], timeout=3600)
    P.con_python("fiel_hojas", "armar_hojas.py", ["--layout", layout_f, "--destino", hojas, "--anclar", col, "--espejo", "--sin-pies"])
    return hojas


def ensamblar_jefe(P):
    c = P.cfg
    layout_p = P.p("layout.json")
    if not os.path.exists(layout_p):
        raise SystemExit("ensamblar: falta layout.json (corre `assetgen sprites guias`)")
    layout = json.load(open(layout_p))
    faltan = faltan_crudos(layout, P.out)
    if faltan:
        raise SystemExit(f"ensamblar: faltan {len(faltan)} redibujo(s) en redibujo/crudo (p. ej. {', '.join(faltan[:4])}); corre `assetgen sprites redibujar`")
    if modo_posproceso(P) == "fiel":
        return ensamblar_jefe_fiel(P, layout)
    acc = layout["acciones"]
    ens = P.p("ensamble")
    os.makedirs(ens, exist_ok=True)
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
    opciones = ["--mascara-guia", "--reduccion", "media"] + flags({k: v for k, v in c["posproceso"].items() if k not in ("modo", "fiel")})
    rampas = P.p("ensamble", "rampas.json")
    pal_zonas = P.p("ensamble", "paleta_zonas.txt")
    if c["rampas"]:      # rampas ya hechas (p. ej. de otro personaje o de una corrida anterior): no se recalculan
        r_yaml = ruta_rel(c, c["rampas"])
        if not os.path.exists(r_yaml):
            raise SystemExit(f"No existe el archivo de rampas: {r_yaml}")
        os.makedirs(ens, exist_ok=True)
        shutil.copyfile(r_yaml, rampas)
    else:
        # colores fijos por zona (`colores_zona` + `color` de cada prop): la IA aporta luz y detalle, el color sale de una rampa propia de la zona
        fijos = colores_fijos_jefe(c)
        if not firma(P, "zonas_jefe", ({"fijos": fijos, "rampa_fija": c["rampa_fija"]} if c["rampa_fija"] else fijos)):
            log("colores_zona cambiaron: se rehacen rampas, sprites, pies y hojas")
            _invalidar(P, rampas, pal_zonas, P.p("ensamble", "colocacion.json"), P.p("hojas"), P.p("godot", "project.godot"),
                       *[P.p(a[k]) for a in acc.values() for k in ("sprites", "pies") if a.get(k)])
        if not P.hecho(rampas):
            conj = [f"{n}={P.p(a['guias'], 'guias.json')}:{P.p(a['crudo'])}:{P.p(a['render'])}" for n, a in acc.items()]
            extra = []
            if fijos:
                os.makedirs(ens, exist_ok=True)
                json.dump(fijos, open(P.p("ensamble", "colores_zona.json"), "w"), indent=1)
                extra = ["--colores-zona", P.p("ensamble", "colores_zona.json"), "--paleta-salida", pal_zonas]
                if "giro" in c["rampa_fija"]:
                    extra += ["--giro-fijo", str(c["rampa_fija"]["giro"])]
                if "oscuro" in c["rampa_fija"]:
                    extra += ["--oscuro-fijo", str(c["rampa_fija"]["oscuro"])]
            P.con_python("rampas", "rampas_comunes.py", ["--paleta", pal, "--salida", rampas] + conj + extra + ["--opciones"] + opciones, timeout=1800)
    if os.path.exists(pal_zonas) and not c["rampas"]:
        pal = pal_zonas          # paleta + los tonos de las rampas fijas (indices de la original intactos): la que usan el posproceso y las rampas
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

def etapa_normales(P):
    """Hito 5b de luz: arma SOLO las hojas de normales `<accion>_n.png` desde el pase `zn` del render comun, junto a las hojas ya hechas (no toca el color ni llama a
    ningun pod). Nivel base: `hojas_base/capa_<x>/<accion>_n.png` por capa; jefe: las hojas del cuerpo (`hojas_base` o `hojas`). `--espejo` va siempre (solo actua si falta un zn).
    `--posproceso fiel` (enemigos con redibujo de la IA, etapa 2b): escribe junto a `hojas_<carpeta>/<accion>.png` (la hoja que usa el juego), con `layout_<carpeta>.json`: las
    direcciones reales son las del layout y las espejadas siguen al color (voltear celda y negar nx). `--emisivo zona:fuerza,...` escribe ademas `<accion>_e.png` (emision)."""
    render = P.p("render", "comun")
    if not os.path.exists(os.path.join(render, "meta.json")):
        raise SystemExit("normales: falta render/comun (corre `assetgen sprites preparar`)")
    args = ["--render", render, "--espejo"]
    if modo_posproceso(P) == "fiel":
        carpeta = str((P.cfg["posproceso"].get("fiel") or {}).get("carpeta", "fiel"))
        destino, layout = P.p("hojas_" + carpeta), P.p(f"layout_{carpeta}.json")
        if not os.path.exists(os.path.join(destino, "sheets.json")) or not os.path.exists(layout):
            raise SystemExit(f"normales: faltan hojas_{carpeta}/sheets.json o layout_{carpeta}.json (corre `assetgen sprites ensamblar --posproceso fiel`)")
        args += ["--layout", layout]
    else:
        destino = P.p("hojas_base")
        if not os.path.exists(os.path.join(destino, "sheets.json")):
            raise SystemExit("normales: falta hojas_base/sheets.json (corre `assetgen sprites preparar`)")
    emisivo = getattr(P.args, "emisivo", None)
    if emisivo:
        args += ["--emisivo", emisivo]
    P.con_python("normales", "armar_normales.py", ["--hojas", destino] + args)
    print(open(P.p("logs", "normales.log")).read())
    return 0


def etapa_zonas(P):
    """Lista las zonas de color del render comun (meta.json): id, region, color, nombre; son las claves de `colores_zona`."""
    ruta = P.p("render", "comun", "meta.json")
    if not os.path.exists(ruta):
        raise SystemExit("zonas: falta render/comun/meta.json (corre `assetgen sprites preparar`)")
    for z in json.load(open(ruta)).get("zonas") or []:
        print("zona %2d  %-14s %s  %5d vert  %s" % (z["id"], z.get("region", "?"), z["color"], z.get("vertices", 0), z.get("nombre", "")))
    return 0


def _hojas_de_yaml(ruta_yaml, quien):
    """Carpeta hojas_base de la salida de OTRO yaml (ruta del yaml: absoluta o relativa al directorio actual)."""
    cfg = cargar_config(ruta_yaml)
    out = ruta_rel(cfg, cfg["salida"] or (os.path.splitext(os.path.basename(cfg["_yaml"]))[0] + "_salida"))
    d = os.path.join(out, "hojas_base")
    if not os.path.exists(os.path.join(d, "sheets.json")):
        raise SystemExit(f"{quien}: falta {d}/sheets.json (corre `assetgen sprites preparar --config {ruta_yaml}`)")
    return cfg, d


def etapa_unir(P, otro_yaml, base_yaml=None):
    """Mide el desajuste de uniones entre las capas de cuerpo de este personaje y las de OTRO (`--con otro.yaml`), apilando por indice de celda sin realinear
    (falla si celda/pivote/frames difieren). `--base cuerpo.yaml`: los huecos se miden con ese cuerpo completo debajo. Informe en <salida>/unir_<otro>[_base].json."""
    if not otro_yaml:
        raise SystemExit("unir: falta --con OTRO.yaml (el otro modelo, ya con `preparar`)")
    otro, b = _hojas_de_yaml(otro_yaml, "unir")
    a = P.p("hojas_base")
    if not os.path.exists(os.path.join(a, "sheets.json")):
        raise SystemExit(f"unir: falta {a}/sheets.json (corre `assetgen sprites preparar`)")
    args = ["--a", a, "--b", b]
    sufijo = ""
    if base_yaml:
        cb, hb = _hojas_de_yaml(base_yaml, "unir --base")
        args += ["--base", hb]
        sufijo = "_base"
    informe = P.p(f"unir_{otro['personaje']}{sufijo}.json")
    P.con_python("unir", "unir_capas.py", args + ["--salida", informe])
    print(open(P.p("logs", "unir.log")).read())
    return 0


def etapa_mezclar(args):
    """Vista previa de una mezcla de piezas de armadura de modelos distintos: `--piezas cabeza=a.yaml,torso=b.yaml,... [--base c.yaml] --accion caminar --out x.png`.
    Apila por indice de celda como Godot (falla si las hojas no comparten celda/pivote/frames)."""
    if not args.piezas:
        raise SystemExit("mezclar: falta --piezas ranura=<yaml>,ranura=<yaml> (ranuras: cabeza, torso, brazos, piernas)")
    if not args.out:
        raise SystemExit("mezclar: falta --out <png> (la hoja de vista previa)")
    piezas = {}
    for it in args.piezas.split(","):
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit(f"mezclar: --piezas espera ranura=<yaml> (recibido {it!r})")
        if k.strip() not in CAPAS_CUERPO:
            raise SystemExit(f"mezclar: ranura '{k}' desconocida (validas: {', '.join(CAPAS_CUERPO)})")
        piezas[k.strip()] = _hojas_de_yaml(v.strip(), f"mezclar {k}")[1]
    py = python_numpy(globalcfg.blender_exe())
    cmd = [py, "-I", os.path.join(PIXELART, "mezclar_capas.py"), "--piezas", ",".join(f"{k}={v}" for k, v in piezas.items()),
           "--accion", args.accion or "caminar", "--salida", os.path.abspath(args.out)]
    if args.base:
        cmd += ["--base", _hojas_de_yaml(args.base, "mezclar --base")[1]]
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    if r.returncode:
        raise SystemExit(f"mezclar fallo:\n{(r.stderr or r.stdout)[-1500:]}")
    return 0


def cmd_sprites(args):
    if args.etapa == "mezclar":
        return etapa_mezclar(args)
    if not args.config:
        raise SystemExit(f"sprites {args.etapa}: falta --config sprites.yaml")
    cfg = cargar_config(args.config)
    out = args.out or ruta_rel(cfg, cfg["salida"] or (os.path.splitext(os.path.basename(cfg["_yaml"]))[0] + "_salida"))
    P = Proyecto(cfg, out, args)
    funciones = {"preparar": etapa_preparar, "guias": etapa_guias, "redibujar": etapa_redibujar, "ensamblar": etapa_ensamblar}
    if args.etapa == "espejo":
        etapa_espejo(P)
        return 0
    if args.etapa == "zonas":
        return etapa_zonas(P)
    if args.etapa == "normales":
        return etapa_normales(P)
    if args.etapa == "unir":
        return etapa_unir(P, getattr(args, "con", None), getattr(args, "base", None))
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
