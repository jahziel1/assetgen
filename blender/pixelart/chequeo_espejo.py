"""Chequeo de simetria de un personaje: decide si basta redibujar 5 direcciones (s, se, e, ne, n) y voltear w<-e, sw<-se, nw<-ne.

Compara, sobre el render 3D comun (render_sprites.py --pases: frames/ y zn/), cada frame de la direccion espejada (w, sw, nw) con el
frame de la direccion real volteado horizontalmente (e, se, ne) de la MISMA accion y frame:
  * silueta: IoU del alfa (se prueba un desplazamiento de -1..1 px en x: la celda par voltea el pivote medio pixel);
  * zonas de color: fraccion de pixeles opacos en ambos con la misma zona (pase zn: id = R // 4).
El personaje es simetrico si, en TODAS las acciones y direcciones, la media de la IoU >= --umbral-silueta y la media de coincidencia de zonas >=
--umbral-zonas. Un arma o un escudo de un solo lado, o una animacion asimetrica, bajan los valores.
Salida (--salida json): {"espejo": bool, "umbral_silueta", "umbral_zonas", "pares": {"<accion>:<dir>": {"silueta": media, "silueta_min", "zonas", "frames"}}, "minimo": {...}}
Uso (python con numpy): PY chequeo_espejo.py --render <render_comun> --salida espejo.json [--umbral-silueta 0.90] [--umbral-zonas 0.85]"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C
import _layout as LY


def comparar(a_w, z_w, a_e, z_e):
    """(iou, zonas) entre el frame espejado (a_w alfa bool, z_w zonas int, -1 = fondo) y el real volteado (a_e, z_e); mejor de 3 desplazamientos en x."""
    ef, zf = a_e[:, ::-1], z_e[:, ::-1]
    mejor = (-1.0, 0.0)
    for s in (-1, 0, 1):
        e2, z2 = np.roll(ef, s, 1), np.roll(zf, s, 1)
        uni = (a_w | e2).sum()
        iou = (a_w & e2).sum() / uni if uni else 1.0
        amb = a_w & e2
        zon = (z_w[amb] == z2[amb]).mean() if amb.any() else 1.0
        if iou > mejor[0]:
            mejor = (float(iou), float(zon))
    return mejor


def cargar(render, acc, d, k):
    nom = "%s_%s_%03d.png" % (acc, d, k)
    col = C.leer_png(os.path.join(render, "frames", nom))
    zn = C.leer_png(os.path.join(render, "zn", nom))
    alfa = col[..., 3] > 127
    return alfa, np.where(alfa, zn[..., 0].astype(np.int32) // 4, -1)


def chequear(render, umbral_sil, umbral_zon):
    meta = json.load(open(os.path.join(render, "meta.json")))
    pares, sil_min, zon_min = {}, 1.0, 1.0
    for acc, info in meta["acciones"].items():
        for d, o in LY.ESPEJO.items():
            if d not in meta["direcciones"] or o not in meta["direcciones"]:
                continue
            r = [comparar(*cargar(render, acc, d, k), *cargar(render, acc, o, k)) for k in range(info["frames"])]
            sil, zon = [x[0] for x in r], [x[1] for x in r]
            pares[f"{acc}:{d}"] = {"silueta": round(float(np.mean(sil)), 4), "silueta_min": round(float(np.min(sil)), 4),
                                   "zonas": round(float(np.mean(zon)), 4), "frames": len(r)}
            sil_min, zon_min = min(sil_min, pares[f"{acc}:{d}"]["silueta"]), min(zon_min, pares[f"{acc}:{d}"]["zonas"])
    return {"espejo": bool(pares) and sil_min >= umbral_sil and zon_min >= umbral_zon, "umbral_silueta": umbral_sil, "umbral_zonas": umbral_zon,
            "minimo": {"silueta": round(sil_min, 4), "zonas": round(zon_min, 4)}, "pares": pares}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", required=True, help="carpeta del render comun (meta.json, frames/, zn/)")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--umbral-silueta", type=float, default=0.90)
    ap.add_argument("--umbral-zonas", type=float, default=0.85)
    a = C.args_tras_guiones(ap)
    res = chequear(a.render, a.umbral_silueta, a.umbral_zonas)
    os.makedirs(os.path.dirname(os.path.abspath(a.salida)), exist_ok=True)
    json.dump(res, open(a.salida, "w"), indent=1)
    peor = sorted(res["pares"].items(), key=lambda kv: kv[1]["silueta"])[:3]
    print("espejo:", "SI (5 direcciones)" if res["espejo"] else "NO (8 direcciones)", "minimo", res["minimo"],
          "peores", [(k, v["silueta"], v["zonas"]) for k, v in peor])


if __name__ == "__main__":
    main()
