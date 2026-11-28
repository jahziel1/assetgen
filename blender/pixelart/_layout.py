"""Manifiesto de un proyecto de sprites (`<salida>/layout.json`): el UNICO lugar donde se dice que acciones hay, donde esta el render, las guias,
los redibujos y los sprites de cada una, y que direcciones son reales (el resto sale por espejo). Lo escribe `assetgen sprites` y lo leen
`colocacion.py`, `pies_3d.py` y `armar_hojas.py` (sin tablas de acciones en constantes). Solo libreria estandar: no es un script ejecutable.

Formato (las rutas son relativas a la carpeta del propio layout.json):
  {"comun":  "render/comun",             render comun de todas las acciones (celda y pivote comunes; meta.json, frames/, zn/)
   "base":   "hojas_base",               hojas automaticas del render comun (sheets.json + <accion>.png): base del armado
   "rampas": "ensamble/rampas.json",     rampas de color por zona comunes (las usa pies_3d.py)
   "acciones": {"<accion>": {
        "render":   "render/<accion>",   render con pases de la accion (rejilla de las guias y de los redibujos)
        "guias":    "guias/<accion>",    guias.json + <pose>_prof.png ... (poses `<accion>_<dir>_<k>`)
        "crudo":    "redibujo/crudo",    redibujos de la IA `<accion>_<dir>_<k>_qp.png` (pueden estar mezclados con otras acciones)
        "sprites":  "ensamble/sprites/<accion>",        redibujos pixelados (redibujo_post.py)
        "pies":     "ensamble/sprites_pies/<accion>",   mismos con los pies del 3D (pies_3d.py), o null si la accion no los usa
        "pies_frames": null | [0, 1],    solo esos frames reciben los pies (el resto se copia igual); null = todos
        "direcciones": ["s","se","e","ne","n"],          direcciones REALES (redibujadas); las demas de ESPEJO se obtienen volteando
        "frames": 5}}}
"""
import json
import os

DIRS = ["s", "se", "e", "ne", "n", "nw", "w", "sw"]
ESPEJO = {"w": "e", "sw": "se", "nw": "ne"}   # direccion espejada -> direccion real de la que sale (volteo horizontal de la celda)
DIRS_ESPEJO = ["s", "se", "e", "ne", "n"]     # las 5 direcciones reales cuando el personaje es simetrico


def direcciones_reales(espejo):
    """Direcciones a redibujar: 5 con espejo, 8 sin el."""
    return list(DIRS_ESPEJO) if espejo else list(DIRS)


def faltantes_por_espejo(reales):
    """{dir_espejada: dir_real} de las direcciones que NO son reales pero salen de una real."""
    return {d: o for d, o in ESPEJO.items() if d not in reales and o in reales}


def nombre_sprite(accion, d, k):
    """Nombre (sin .png) de un redibujo/sprite: `<accion>_<dir>_<k>_qp`."""
    return "%s_%s_%d_qp" % (accion, d, k)


def nombre_pose(accion, d, k):
    """Nombre de una pose de guia: `<accion>_<dir>_<k>` (clave de guias.json)."""
    return "%s_%s_%d" % (accion, d, k)


def cargar(ruta):
    """Lee layout.json y devuelve un dict con `raiz` y todas las rutas absolutas (comun, base, rampas, y por accion render/guias/crudo/sprites/pies)."""
    ruta = os.path.abspath(ruta)
    raiz = os.path.dirname(ruta)
    with open(ruta, encoding="utf-8") as f:
        L = json.load(f)

    def ab(p):
        return os.path.join(raiz, p) if p else None

    out = {"raiz": raiz, "comun": ab(L["comun"]), "base": ab(L.get("base")), "rampas": ab(L.get("rampas")), "acciones": {}}
    for nom, a in L["acciones"].items():
        out["acciones"][nom] = {
            "render": ab(a["render"]), "guias": ab(a.get("guias")), "crudo": ab(a.get("crudo")), "sprites": ab(a.get("sprites")),
            "pies": ab(a.get("pies")), "pies_frames": a.get("pies_frames"), "frames": int(a["frames"]),
            "direcciones": list(a.get("direcciones") or DIRS)}
    return out


def carpeta_sprites(a, usar_pies=True):
    """Carpeta de los sprites finales de una accion: la de pies si existe y la accion los usa; si no, la de sprites."""
    if usar_pies and a.get("pies") and os.path.isdir(a["pies"]):
        return a["pies"]
    return a["sprites"]
