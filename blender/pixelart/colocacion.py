"""Paso previo de armar_hojas.py --anclar: calcula DONDE va cada frame redibujado en la celda comun para que sus pies coincidan con los del
render 3D comun (el de `render.comun` del layout, que comparte mundo con las hojas 3D base).

Problema que corrige: pegar cada celda de accion alineando el PIVOTE de celda deja los frames desplazados, porque el pivote de cada render por accion
cae en un punto de mundo distinto (pivote_mundo: x,y = centro de las poses de esa accion; z = punto mas bajo de ellas): hasta ~8 px en vertical y
sin un valor unico (depende de la direccion).

Pasos (python con numpy; sin bpy):
  1. por (accion, direccion real): desplazamiento entero (dx,dy) celda de accion -> celda comun que maximiza el solape del render 3D de la accion
     con el 3D comun (todos los frames; deberia dar solape ~1.0). La busqueda parte del alineado por pivote (+-`--rango-x`, +-14 en y) y se
     ensancha de 8 en 8 px si el mejor valor cae en el borde (poses tendidas, como una muerte, cuyo centro queda lejos del pivote);
  2. residuo vertical por frame: fila opaca mas baja del redibujo (con ese desplazamiento) vs la del 3D comun del mismo frame
     (fila baja = ultima fila con >= 2 px opacos); se corrige el redibujo r filas (r = 3D - redibujo, |r| <= --max-ajuste).
Las acciones y direcciones salen del layout.json (`_layout.py`), no de constantes.
Salida: --salida colocacion.json  {accion: {dir: {"dx","dy","iou","frames":[{"r":..,"antes":..}]}}}  y un resumen del error de contacto.
Uso: PY -I colocacion.py --layout <salida>/layout.json [--salida colocacion.json] [--acciones a,b]"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C
import _layout as LY


def baja(op, minpx=2):
    ys = np.nonzero(op.sum(1) >= minpx)[0]
    return int(ys[-1]) if len(ys) else -1


def pegar(op, W, H, dx, dy):
    out = np.zeros((H, W), bool)
    h, w = op.shape
    xs, ys = max(0, dx), max(0, dy)
    xe, ye = min(W, dx + w), min(H, dy + h)
    if xe > xs and ye > ys:
        out[ys:ye, xs:xe] = op[ys - dy:ye - dy, xs - dx:xe - dx]
    return out


def mejor_desplazamiento(t3, c3, W, H, dx0, dy0, rx, ry=14, paso_ensanche=8, rx_max=60):
    """(iou, dx, dy) que maximiza el solape medio de las siluetas t3[k] (render de la accion) con c3[k] (render comun)."""
    n = len(t3)
    cache = {}

    def iou(dx, dy):
        if (dx, dy) not in cache:
            s = 0.0
            for k in range(n):
                p = pegar(t3[k], W, H, dx, dy)
                s += (p & c3[k]).sum() / max(1, (p | c3[k]).sum())
            cache[(dx, dy)] = s / n
        return cache[(dx, dy)]

    while True:
        mejor = (-1.0, 0, 0)
        for dx in range(dx0 - rx, dx0 + rx + 1):
            for dy in range(dy0 - ry, dy0 + ry + 1):
                s = iou(dx, dy)
                if s > mejor[0]:
                    mejor = (s, dx, dy)
        borde = abs(mejor[1] - dx0) == rx or abs(mejor[2] - dy0) == ry
        if not borde or rx >= rx_max:
            return mejor
        rx += paso_ensanche
        ry += paso_ensanche // 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", required=True, help="layout.json del proyecto")
    ap.add_argument("--salida", help="colocacion.json (defecto <carpeta del layout>/ensamble/colocacion.json)")
    ap.add_argument("--acciones", help="solo estas acciones (separadas por coma); defecto todas las del layout que esten en el render comun")
    ap.add_argument("--rango-x", type=int, default=10, help="rango inicial de busqueda en x alrededor del alineado por pivote (se ensancha solo)")
    ap.add_argument("--max-ajuste", type=int, default=4)
    ap.add_argument("--contorno-3d", type=int, default=1, help="las hojas 3D finales llevan 1 px de contorno que el render crudo no tiene: objetivo = fila baja cruda + este valor")
    a = C.args_tras_guiones(ap)
    L = LY.cargar(a.layout)
    salida = a.salida or os.path.join(L["raiz"], "ensamble", "colocacion.json")
    com = json.load(open(os.path.join(L["comun"], "meta.json")))
    W, H = com["celda"]
    pc = com["pivote"]
    solo = set(a.acciones.split(",")) if a.acciones else None
    res, resumen = {}, []
    for acc, A in L["acciones"].items():
        if acc not in com["acciones"] or (solo and acc not in solo):
            continue
        meta = json.load(open(os.path.join(A["render"], "meta.json")))
        n = meta["acciones"][acc]["frames"]
        pa = meta["pivote"]
        dx0, dy0 = pc[0] - pa[0], pc[1] - pa[1]
        res[acc] = {}
        e_antes, e_desp = [], []
        dirs = A["direcciones"]
        for d in dirs:
            t3 = [C.leer_png(os.path.join(A["render"], "frames", f"{acc}_{d}_{k:03d}.png"))[..., 3] > 127 for k in range(n)]
            c3 = [C.leer_png(os.path.join(L["comun"], "frames", f"{acc}_{d}_{k:03d}.png"))[..., 3] > 127 for k in range(n)]
            iou, dx, dy = mejor_desplazamiento(t3, c3, W, H, dx0, dy0, a.rango_x)
            frames = []
            for k in range(n):
                b3 = baja(c3[k]) + a.contorno_3d
                red = C.leer_png(os.path.join(A["sprites"], LY.nombre_sprite(acc, d, k) + ".png"))[..., 3] > 127
                b_old = baja(pegar(red, W, H, dx0, dy0))
                b_new = baja(pegar(red, W, H, dx, dy))
                r = int(np.clip(b3 - b_new, -a.max_ajuste, a.max_ajuste))
                frames.append({"r": r, "antes": b_old - b3, "colocado": b_new - b3, "despues": b_new + r - b3})
                e_antes.append(b_old - b3)
                e_desp.append(b_new + r - b3)
            res[acc][d] = {"dx": dx, "dy": dy, "dx_antiguo": dx0, "dy_antiguo": dy0, "iou": round(float(iou), 4), "frames": frames}
        ea, ed = np.array(e_antes), np.array(e_desp)
        resumen.append(f"{acc:8s} n={len(ea):2d}  ANTES (alinear pivote): media {ea.mean():+.2f} |e| {np.abs(ea).mean():.2f} max {np.abs(ea).max()}"
                       f"   DESPUES: media {ed.mean():+.2f} |e| {np.abs(ed).mean():.2f} max {np.abs(ed).max()}   iou min {min(v['iou'] for v in res[acc].values())}"
                       f"   dy por dir {[res[acc][d]['dy'] for d in dirs]} dx-dx_antiguo {[res[acc][d]['dx'] - res[acc][d]['dx_antiguo'] for d in dirs]}")
    os.makedirs(os.path.dirname(os.path.abspath(salida)), exist_ok=True)
    json.dump(res, open(salida, "w"))
    print("\n".join(resumen))
    print("colocacion ->", salida)


if __name__ == "__main__":
    main()
