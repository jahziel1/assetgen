"""Vista previa de una MEZCLA de piezas de armadura de modelos distintos (revision humana, sin Godot).

Uso (python con numpy; el de Blender sirve):
  python mezclar_capas.py --piezas cabeza=<hojas_A>,torso=<hojas_B>,brazos=<hojas_A>,piernas=<hojas_C> [--base <hojas_C>] --accion caminar --salida mezcla.png
         [--escala 2] [--fondo 14161f]

<hojas_X> = carpeta de hojas de un modelo (`<salida>/hojas_base` de `assetgen sprites`). Cada ranura (cabeza, torso, brazos, piernas, props...) toma la capa
`capa_<ranura>` del modelo indicado. Se APILAN POR INDICE de celda, exactamente como lo hace Godot (sin realinear por pivote): primero el cuerpo
completo de --base si lo hay, luego las capas en orden de pila (piernas < torso < brazos < cabeza < props). Si las hojas no comparten celda, pivote,
direcciones, frames y duraciones falla (ver compat_hojas.py).
Salida: una hoja de 8 direcciones (filas) x frames de la accion (columnas) sobre fondo plano, ampliada con nearest (defecto x2), con una rejilla
tenue entre celdas y una marca en el pivote.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C
import compat_hojas as CH

PILA = ("piernas", "torso", "brazos", "cabeza")


def hex_rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def pegar(dst, src):
    """Pone sobre dst (alfa binario: solo donde src tiene alfa > 0)."""
    m = src[..., 3] > 0
    dst[m] = src[m]


def componer(piezas, base, accion, fondo=(20, 22, 31), escala=2):
    """piezas = {ranura: carpeta}, base = carpeta|None. Devuelve el array RGBA (alto, ancho, 4)."""
    carpetas = dict(piezas)
    modelos = {n: CH.cargar(d) for n, d in {**{"pieza_" + k: v for k, v in carpetas.items()}, **({"base": base} if base else {})}.items()}
    # hojas apilables por indice (celda, pivote, direcciones, frames, duraciones) o falla
    CH.exigir(modelos, acciones=[accion])
    cache = {}

    def sheets(d):
        if d not in cache:
            cache[d] = CH.cargar(d)
        return cache[d]

    ref = next(iter(modelos.values()))["sh"]
    if accion not in ref["acciones"]:
        raise SystemExit("la accion %s no existe (hay: %s)" % (accion, ", ".join(ref["acciones"])))
    W, H = ref["celda"]
    info = ref["acciones"][accion]
    nf, filas = info["frames"], len(ref["direcciones"])
    # orden de pila: el de la propia capa en su modelo (piernas 0 .. cabeza 3, props encima)
    def orden(rank):
        m = sheets(carpetas[rank])
        return m["orden"].get(rank, PILA.index(rank) if rank in PILA else 99)
    ranuras = sorted(carpetas, key=lambda r: (orden(r), r))
    for r in ranuras:
        if r not in sheets(carpetas[r])["capas"]:
            raise SystemExit("el modelo %s no tiene la capa '%s'" % (carpetas[r], r))
    hojas = {}
    if base:
        hojas["_base"] = C.leer_png(os.path.join(base, sheets(base)["sh"]["acciones"][accion]["archivo"]))
    for r in ranuras:
        m = sheets(carpetas[r])
        carp = next(c["carpeta"] for c in m["sh"]["capas"] if c["nombre"] == r)
        hojas[r] = C.leer_png(os.path.join(carpetas[r], carp, m["capas"][r]["acciones"][accion]["archivo"]))
    lienzo = np.zeros((filas * H, nf * W, 4), np.uint8)
    lienzo[..., :3] = fondo
    lienzo[..., 3] = 255
    for orden_k in (["_base"] if base else []) + ranuras:
        pegar(lienzo, hojas[orden_k])
    out = np.repeat(np.repeat(lienzo, escala, 0), escala, 1)
    # rejilla tenue entre celdas y marca en el pivote
    rej = np.array([min(255, c + 10) for c in fondo] + [255], np.uint8)
    for i in range(1, filas):
        out[i * H * escala - 1:i * H * escala + 1, :] = rej
    for j in range(1, nf):
        out[:, j * W * escala - 1:j * W * escala + 1] = rej
    px, py = ref["pivote"]
    marca = np.array([min(255, c + 70) for c in fondo] + [255], np.uint8)
    for i in range(filas):
        for j in range(nf):
            x, y = (j * W + px) * escala, (i * H + py) * escala
            out[y:y + escala, x - escala:x + 2 * escala] = marca
    return out, ranuras, (W, H), nf, filas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--piezas", required=True, help="ranura=<hojas>,ranura=<hojas>,...")
    ap.add_argument("--base", default=None)
    ap.add_argument("--accion", default="caminar")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--escala", type=int, default=2)
    ap.add_argument("--fondo", default="14161f")
    a = C.args_tras_guiones(ap)
    piezas = {}
    for it in a.piezas.split(","):
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit("--piezas: se esperaba ranura=carpeta (recibido %r)" % it)
        piezas[k.strip()] = v.strip()
    img, ranuras, celda, nf, filas = componer(piezas, a.base, a.accion, tuple(hex_rgb(a.fondo)), a.escala)
    C.escribir_png(a.salida, img)
    print("mezcla %s: pila %s%s | celda %dx%d | %d frames x %d direcciones | x%d -> %s (%dx%d px)" % (
        a.accion, "base + " if a.base else "", " < ".join(ranuras), celda[0], celda[1], nf, filas, a.escala, a.salida, img.shape[1], img.shape[0]))


if __name__ == "__main__":
    main()
