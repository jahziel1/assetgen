"""Lineas interiores de 1 px sacadas del render 3D del MISMO frame (pases zn/ y prof/ de render_sprites.py --pases), para pintarlas
sobre un sprite redibujado con IA (que no trae lineas que separen brazo / pecho / armadura).

Marca donde cambia la zona de color o hay un salto de profundidad (logica de dibujado.lineas_interiores SIN las de normal), adelgaza a
1 px pixel-perfect y pinta con el tono oscuro de la paleta del color que hay debajo (contorno local, factor L de OKLab --oscurecer).
Los pases ya estan en la rejilla del sprite (misma celda y pivote), no hay que alinear nada.

Uso suelto (python de Blender, con numpy):
  PY=<python de Blender, con numpy>
  $PY lineas3d.py --sprites sprites_caminar --pases render/caminar --paleta paleta.txt --salida prueba_lineas
     [--accion caminar] [--oscurecer 0.6] [--lin-prof 6] [--k 0]    # nombres <prefijo>_<dir>_<k>_<sufijo>.png; k = indice del frame en el render
En redibujo_post.py se activa con --pases DIR (usa guias.json para saber accion/dir/frame de cada pose).
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C
import dibujado as D


def mascara_lineas(dir_pases, meta, accion, dirn, k, lin_prof=6.0):
    """(H,W) bool: pixeles de linea interior de 1 px del frame k de <accion>_<dirn>."""
    nom = "%s_%s_%03d.png" % (accion, dirn, k)
    zn = C.leer_png(os.path.join(dir_pases, "zn", nom))
    pr = C.leer_png(os.path.join(dir_pases, "prof", nom))
    zona, banda, _nrm, dp, op = D.decodificar(zn, pr, meta["profundidad"])
    nz = max(int(zona.max()) + 1, len(meta["zonas"]))
    L = np.zeros(nz)
    for z in meta["zonas"]:
        h = z["color"].lstrip("#")
        rgb = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)]], np.float64) / 255.0
        L[z["id"]] = C.srgb_a_oklab(rgb)[0, 0]
    nrm = np.zeros(zona.shape + (3,))
    nrm[..., 2] = 1.0                                   # normal constante: sin lineas por giro de normal
    um = lin_prof / meta["profundidad"]["px_por_unidad"]
    marca = D.lineas_interiores(zona, banda, nrm, dp, op, L, um, 180.0)
    return D.adelgazar(marca)


def tabla_oscuro(pal_lab, factor):
    obj = pal_lab.copy()
    obj[:, 0] *= factor
    return C.asignar(obj, pal_lab)


def pintar(idx, marca, pal_lab, factor):
    """Pinta `marca` sobre el sprite de indices (idx<0 = transparente): tono oscuro del color de debajo. Devuelve (idx nuevo, n px pintados)."""
    m = marca & (idx >= 0)
    out = idx.copy()
    out[m] = tabla_oscuro(pal_lab, factor)[idx[m]]
    return out, int(m.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sprites", required=True)
    ap.add_argument("--pases", required=True, help="carpeta de render_sprites.py --pases (meta.json, zn/, prof/)")
    ap.add_argument("--paleta", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--accion", default="caminar")
    ap.add_argument("--oscurecer", type=float, default=0.6)
    ap.add_argument("--lin-prof", type=float, default=6.0)
    args = C.args_tras_guiones(ap)
    meta = json.load(open(os.path.join(args.pases, "meta.json")))
    pal_rgb = C.cargar_paleta(args.paleta)
    pal_lab = C.srgb_a_oklab(pal_rgb)
    os.makedirs(args.salida, exist_ok=True)
    from redibujo_post import a_rgba, cuantizar
    for f in sorted(os.listdir(args.sprites)):
        m = re.match(r"^[a-z]+_([a-z]+)_(\d+)_.*\.png$", f)
        if not m:
            continue
        im = C.leer_png(os.path.join(args.sprites, f))
        idx = cuantizar(im[..., :3], pal_lab)
        idx = np.where(im[..., 3] >= 128, idx, -1).astype(np.int16)
        marca = mascara_lineas(args.pases, meta, args.accion, m.group(1), int(m.group(2)), args.lin_prof)
        out, n = pintar(idx, marca, pal_lab, args.oscurecer)
        C.escribir_png(os.path.join(args.salida, f), a_rgba(out, pal_rgb))
        print(f, "lineas", int(marca.sum()), "pintados", n)


if __name__ == "__main__":
    main()
