"""Paleta global desde uno o varios conceptos en pixel art (las imagenes del LoRA de pixel art que eligio el usuario).

Uso (python con numpy; el de Blender sirve):
  python3.13 extraer_paleta.py --imagenes a.png b.png ... --salida paleta.txt [--colores 16] [--distancia 0.06] [--mascaras m1.png m2.png ...] [--fondo silueta|saturacion]

Que hace: quita el fondo por SILUETA (no por saturacion, asi los grises plateados de dentro de la figura se quedan): alfa si la
imagen lo trae; si no, relleno desde el borde de los pixeles casi blancos; o la mascara dada con --mascaras (una por imagen, p. ej. las
guias <pose>_prof.png). --fondo saturacion vuelve al filtro viejo (descarta claros poco saturados). Agrupa el resto con k-means en
OKLab (3x mas grupos que --colores), y elige por frecuencia los colores que esten a mas de --distancia (OKLab) de los ya
elegidos, hasta --colores. Escribe un hex por linea (de oscuro a claro: el primero sirve de contorno) y <salida>.png
con las muestras."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _comun import args_tras_guiones, asignar, escribir_png, kmeans, oklab_a_srgb, pixeles_concepto, pixeles_figura, rgb_a_hex, srgb_a_oklab  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--imagenes", nargs="+", required=True)
ap.add_argument("--salida", required=True)
ap.add_argument("--colores", type=int, default=16)
ap.add_argument("--distancia", type=float, default=0.06, help="distancia minima OKLab entre colores elegidos")
ap.add_argument("--lado", type=int, default=256, help="se reduce cada imagen a este lado (vecino mas cercano) antes de contar")
ap.add_argument("--mascaras", nargs="+", help="una mascara PNG por imagen (opaco/claro = figura); sin ella, silueta por alfa o relleno desde el borde")
ap.add_argument("--fondo", choices=["silueta", "saturacion"], default="silueta", help="como quitar el fondo (defecto silueta)")
a = args_tras_guiones(ap)
if a.mascaras and len(a.mascaras) != len(a.imagenes):
    raise SystemExit("--mascaras debe traer una ruta por imagen")

rgb = pixeles_concepto(a.imagenes, a.lado) if a.fondo == "saturacion" else pixeles_figura(a.imagenes, a.lado, a.mascaras)
if len(rgb) < a.colores * 10:
    raise SystemExit("muy pocos pixeles de figura: revisa las imagenes o las mascaras")
lab = srgb_a_oklab(rgb)
cen = kmeans(lab, a.colores * 3)
cuenta = np.bincount(asignar(lab, cen), minlength=len(cen))
elegidos = []
for i in np.argsort(-cuenta):
    if cuenta[i] == 0:
        break
    if all(np.linalg.norm(cen[i] - cen[j]) > a.distancia for j in elegidos):
        elegidos.append(i)
    if len(elegidos) == a.colores:
        break
sel = cen[elegidos]
sel = sel[np.argsort(sel[:, 0])]                             # por luminosidad L de OKLab: oscuro -> claro
hexs = [rgb_a_hex(c) for c in np.clip(oklab_a_srgb(sel), 0, 1)]
with open(a.salida, "w") as f:
    f.write("\n".join(hexs) + "\n")
mues = np.zeros((32, 32 * len(hexs), 3), np.uint8)
for i, h in enumerate(hexs):
    mues[:, i * 32:(i + 1) * 32] = [int(h[k:k + 2], 16) for k in (1, 3, 5)]
escribir_png(os.path.splitext(a.salida)[0] + ".png", mues)
print(f"{len(hexs)} colores ({len(rgb)} pixeles de {len(a.imagenes)} imagenes) -> {a.salida}")
print(" ".join(hexs))
