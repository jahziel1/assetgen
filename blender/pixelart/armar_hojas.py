"""Arma las hojas de sprites de un personaje con los redibujos pixelados (generico: las acciones salen del layout.json de `assetgen sprites`).
Copia las hojas automaticas de base (`base` del layout: sheets.json + <accion>.png del render comun) y reemplaza <accion>.png de cada accion del
layout con sus redibujos, pegando cada frame en la celda comun.

Uso (python con numpy, p. ej. el de Blender; sin PIL):
  PY armar_hojas.py --layout <salida>/layout.json --destino <hojas> [--anclar [colocacion.json]] [--espejo] [--sin-pies]
  --anclar [JSON]: coloca cada frame con la colocacion de colocacion.py (desplazamiento por accion y DIRECCION calculado contra el 3D comun +
            residuo vertical por frame para que la fila baja coincida con la del 3D); sin esta opcion se alinea el pivote de celda (que deja los
            frames hasta ~10 px fuera del 3D, porque el pivote_mundo de cada render por accion es distinto). Con --anclar escribe tambien
            `pivote_suelo` en sheets.json: misma columna que `pivote`, fila subida al plano de los pies (z = 0) para usarla de origen/sombra.
  --espejo: las direcciones que NO son reales en una accion (layout: `direcciones`) y salen de una real (w<-e, sw<-se, nw<-ne) se obtienen
            volteando horizontalmente la celda entera (la celda comun tiene el pivote en x = ancho/2, asi que voltear la celda conserva el
            pivote). Las direcciones reales nunca se espejan. Sin --espejo, las direcciones que faltan quedan vacias (se avisa).
  --sin-pies: usa los sprites sin la variante de pies del 3D (`sprites` en vez de `pies` del layout).
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C
import _layout as LY


def pegar_rgba(dst, src, x, y):
    """Pega src (h,w,4) sobre dst (H,W,4) en (x,y) recortando lo que se salga; solo los pixeles con alfa > 0 (pixel art de alfa binario)."""
    H, W = dst.shape[:2]
    h, w = src.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    m = s[..., 3] > 0
    d = dst[y0:y1, x0:x1]
    d[m] = s[m]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--destino", required=True)
    ap.add_argument("--espejo", action="store_true")
    ap.add_argument("--anclar", nargs="?", const="", default=None, help="colocacion.json (sin valor: <carpeta del layout>/ensamble/colocacion.json)")
    ap.add_argument("--sin-pies", action="store_true")
    args = C.args_tras_guiones(ap)
    L = LY.cargar(args.layout)
    COL = None
    if args.anclar is not None:
        COL = json.load(open(args.anclar or os.path.join(L["raiz"], "ensamble", "colocacion.json")))
    DST = os.path.abspath(args.destino)
    if os.path.exists(DST):
        shutil.rmtree(DST)
    shutil.copytree(L["base"], DST)
    sh = json.load(open(os.path.join(DST, "sheets.json")))
    W, H = sh["celda"]
    if COL:
        # el pivote comun cae en z ~ 0 si el punto mas bajo de las acciones es el plano de los pies; pivote_suelo corrige lo que falte
        com = json.load(open(os.path.join(L["comun"], "meta.json")))
        dz = 0.0 - com["pivote_mundo"][2]
        sh["pivote_suelo"] = [sh["pivote"][0], sh["pivote"][1] - int(round(dz * com["px_por_unidad"] * 0.8660254))]
        json.dump(sh, open(os.path.join(DST, "sheets.json"), "w"), indent=1)
        print("pivote_suelo", sh["pivote_suelo"], "(pivote", sh["pivote"], ")")
    for acc, A in L["acciones"].items():
        if acc not in sh["acciones"]:
            print(acc, "no esta en las hojas base: se omite")
            continue
        viejo = json.load(open(os.path.join(A["render"], "meta.json")))
        dx, dy = sh["pivote"][0] - viejo["pivote"][0], sh["pivote"][1] - viejo["pivote"][1]
        a = sh["acciones"][acc]
        hoja = np.zeros((a["alto"], a["ancho"], 4), np.uint8)
        carp = LY.carpeta_sprites(A, usar_pies=not args.sin_pies)
        reales = A["direcciones"]
        espejos = LY.faltantes_por_espejo(reales) if args.espejo else {}
        if espejos and sh["pivote"][0] * 2 != W:
            raise SystemExit(f"{acc}: el espejo exige el pivote en el centro de la celda (pivote {sh['pivote']}, celda {W}x{H})")
        faltan = 0
        celdas = {}
        for d in reales:
            for k in range(a["frames"]):
                p = os.path.join(carp, LY.nombre_sprite(acc, d, k) + ".png")
                if not os.path.exists(p):
                    faltan += 1
                    continue
                celda = np.zeros((H, W, 4), np.uint8)
                im = C.leer_png(p)
                if COL:
                    c = COL[acc][d]
                    pegar_rgba(celda, im, c["dx"], c["dy"] + c["frames"][k]["r"])
                else:
                    pegar_rgba(celda, im, dx, dy)
                celdas[(d, k)] = celda
        sin_fila = []
        for d, fila in a["filas"].items():
            for k in range(a["frames"]):
                if d in reales:
                    c = celdas.get((d, k))
                elif d in espejos:
                    o = celdas.get((espejos[d], k))
                    c = None if o is None else np.ascontiguousarray(o[:, ::-1])
                else:
                    c = None
                    if k == 0:
                        sin_fila.append(d)
                if c is not None:
                    hoja[fila * H:(fila + 1) * H, k * W:(k + 1) * W] = c
        C.escribir_png(os.path.join(DST, a["archivo"]), hoja)
        print(acc, (a["ancho"], a["alto"]), "celda", (W, H), "desplazamiento pivote", (dx, dy), "faltan", faltan,
              "espejo " + ",".join(f"{d}<-{o}" for d, o in espejos.items()) if espejos else "reales", "anclado" if COL else "pivote",
              ("SIN DIRECCION: " + ",".join(sin_fila)) if sin_fila else "")


if __name__ == "__main__":
    main()
