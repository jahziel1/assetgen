"""Rampas de color por zona COMUNES a varias acciones: pasada 1 (sin recolorear) de todos los frames de todas las acciones,
histograma color-de-paleta x zona sumado, y calcular_rampas una sola vez -> json (mismo formato que redibujo_post --rampas-zona).
Asi todas las acciones de un personaje usan los mismos colores por zona.

Uso (python con numpy, p. ej. el de Blender):
  PY rampas_comunes.py --paleta paleta.txt --salida rampas.json  ACCION=guias.json:carpeta_imagenes:render_dir [...] \
        [--opciones --mascara-guia --reduccion media ...]
  p. ej. caminar=guias/caminar/guias.json:redibujo/crudo:render/caminar
`carpeta_imagenes` puede tener imagenes de varias acciones (solo cuentan las que casan con una pose de ese guias.json).
Las opciones de redibujo_post (--mascara-guia --reduccion media ...) se pasan tras `--opciones`."""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import redibujo_post as RP
C = RP.C

ap = argparse.ArgumentParser()
ap.add_argument("--paleta", required=True)
ap.add_argument("--salida", required=True)
ap.add_argument("conjuntos", nargs="+", help="NOMBRE=guias.json:carpeta_imagenes:render_dir")
ap.add_argument("--opciones", nargs=argparse.REMAINDER, default=[])
a0 = ap.parse_args()
args = RP.construir_parser().parse_args(["--guias", "x", "--paleta", a0.paleta, "--salida", "x"] + a0.opciones)
pal_rgb = C.cargar_paleta(a0.paleta)
pal_lab = C.srgb_a_oklab(pal_rgb)
K = len(pal_lab)
hist = None
t0 = time.time()
n_tot = 0
for c in a0.conjuntos:
    nombre, resto = c.split("=", 1)
    gj, carp, rdir = resto.split(":")
    G = json.load(open(gj))
    base = os.path.dirname(os.path.abspath(gj))
    meta = json.load(open(os.path.join(rdir, "meta.json")))
    if hist is None:
        nz = len(meta["zonas"])
        hist = np.zeros((nz, K))
        zn_meta = meta["zonas"]
    for f in sorted(os.listdir(carp)):
        if not f.endswith(".png"):
            continue
        pose = next((p for p in sorted(G["poses"], key=len, reverse=True) if f.startswith(p + "_") or f == p + ".png"), None)
        if pose is None:
            continue
        g = dict(G["poses"][pose]); g["_celda"] = G["celda"]
        im = C.leer_png(os.path.join(carp, f))
        rgb = im[..., :3].copy(); rgb[im[..., 3] < 128] = 255
        if args.mascara_guia:
            pr = C.leer_png(os.path.join(base, pose + "_prof.png"))[..., 0] > 8
            m = pr.copy()
            for _ in range(args.margen):
                m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
            rgb[~m] = 255
        zona = RP.leer_zona(rdir, g["sprite"], G["celda"])
        out, info = RP.procesar(rgb, g, pal_rgb, pal_lab, args, lineas=None, zctx={"zona": zona, "rampas": None})
        mm = (out >= 0) & (zona >= 0)
        hist += np.bincount(zona[mm] * K + out[mm], minlength=nz * K).reshape(nz, K)
        n_tot += 1
    print(nombre, "acumulado", n_tot, "frames  %.0fs" % (time.time() - t0), flush=True)
rampas = RP.calcular_rampas(hist, pal_lab, args, RP.zonas_armadura(args, zn_meta))
regs = {z["id"]: z["region"] for z in zn_meta}
os.makedirs(os.path.dirname(os.path.abspath(a0.salida)), exist_ok=True)
json.dump({"paleta": os.path.abspath(a0.paleta), "frames": n_tot, "conjuntos": [c.split("=")[0] for c in a0.conjuntos],
           "zonas": {str(z): {"region": regs.get(z), "pixeles": int(hist[z].sum()),
                              "familias": [{"familia": RP.NOM_FAM[f["familia"]], "peso": round(f["peso"], 3),
                                            "colores": [C.rgb_a_hex(pal_rgb[i]) for i in f["idx"]],
                                            "L": [round(float(pal_lab[i, 0]), 3) for i in f["idx"]]} for f in rampas[z]]}
                     for z in range(nz)},
           "zonas_rampas": [[{"familia": f["familia"], "peso": f["peso"], "colores": [C.rgb_a_hex(pal_rgb[i]) for i in f["idx"]]}
                             for f in zona] for zona in rampas]}, open(a0.salida, "w"), indent=1)
print("rampas ->", a0.salida, n_tot, "frames")
