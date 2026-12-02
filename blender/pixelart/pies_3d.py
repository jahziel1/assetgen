"""Pies ESTABLES: sustituye la zona de los pies del redibujo (IA) por la del render 3D del mismo frame, con el color de la rampa fija de su zona
(rampas comunes, `rampas_comunes.py`) segun la banda de luz del 3D, y contorno oscuro exterior coherente.

Por frame (rejilla de la celda de la accion: redibujo, render 3D `frames/` y pase `zn/` comparten rejilla):
  1. zona de pierna del 3D = pixeles cuyo id de zona (zn.R // 4) tiene region 'pierna' en meta.json;
  2. pie = por cada componente conexo de pierna, sus ultimas --franja (10 %) de la altura de la silueta 3D, contadas desde la fila mas baja DE ESE
     componente (asi un pie levantado en el caminar tambien se cambia entero);
  3. los pixeles del pie se rellenan con el color de la rampa de su zona: banda 0/1/2 del 3D -> colores 2/3/3 de la rampa (--idx-banda);
  4. anillo de 1 px (4-vecindad) fuera del pie que en el 3D es fondo: contorno oscuro (color 0 de la rampa). Si en el 3D el vecino es cuerpo se
     deja lo del redibujo (no se pisa la pierna con el torso);
  5. los pixeles opacos del redibujo dentro de la franja de los pies (ensanchada 3 px) que no son pie ni anillo y que el 3D no tiene (garras
     redibujadas distinto) se borran.
Las acciones, carpetas y direcciones salen del layout.json (`_layout.py`): solo las acciones con `pies` (carpeta de salida no nula); `pies_frames`
limita los frames que reciben los pies (p. ej. una muerte: solo los de pie; el resto se copia igual).
Uso: PY -I pies_3d.py --layout <salida>/layout.json [--acciones a,b] [--franja 0.10]   (python con numpy)"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C
import _layout as LY
import lineas3d as L3


def hex_rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def componentes(m):
    """Etiquetas de componentes conexos (8-vecindad) de una mascara booleana. Devuelve (etiquetas, n)."""
    et = np.zeros(m.shape, np.int32)
    n = 0
    H, W = m.shape
    for y0, x0 in zip(*np.nonzero(m)):
        if et[y0, x0]:
            continue
        n += 1
        pila = [(y0, x0)]
        et[y0, x0] = n
        while pila:
            y, x = pila.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and m[yy, xx] and not et[yy, xx]:
                        et[yy, xx] = n
                        pila.append((yy, xx))
    return et, n


def dilatar4(m):
    o = m.copy()
    o[1:] |= m[:-1]
    o[:-1] |= m[1:]
    o[:, 1:] |= m[:, :-1]
    o[:, :-1] |= m[:, 1:]
    return o


def procesar(red, col3, zn, zonas_pierna, rampa_por_zona, franja, idx_banda, lineas=None):
    op3 = col3[..., 3] > 127
    zona = zn[..., 0] // 4
    banda = zn[..., 0] % 4
    pierna = op3 & np.isin(zona, zonas_pierna)
    if not pierna.any():
        return red, None
    ys = np.nonzero(op3.any(1))[0]
    alto = ys[-1] - ys[0] + 1
    nb = max(2, int(round(franja * alto)))
    et, n = componentes(pierna)
    pie = np.zeros_like(pierna)
    for i in range(1, n + 1):
        c = et == i
        if c.sum() < 6:
            continue
        yb = np.nonzero(c.any(1))[0][-1]
        pie |= c & (np.arange(c.shape[0])[:, None] > yb - nb)
    if not pie.any():
        return red, None
    anillo = dilatar4(pie) & ~pie & ~op3  # vecino exterior que en el 3D es fondo
    # franja ensanchada para borrar garras sueltas del redibujo
    filas = np.nonzero(pie.any(1))[0]
    cols = np.nonzero(pie.any(0))[0]
    caja = np.zeros_like(pie)
    caja[max(0, filas[0] - 0):filas[-1] + 4, max(0, cols[0] - 3):cols[-1] + 4] = True
    # solo cerca de algun pie: dilatacion 3 px de pie
    cerca = pie.copy()
    for _ in range(3):
        cerca = dilatar4(cerca)
    out = red.copy()
    borrar = (red[..., 3] > 127) & cerca & ~pie & ~anillo & ~op3
    out[borrar] = 0
    for z in np.unique(zona[pie]):
        r = rampa_por_zona[int(z)]
        m = pie & (zona == z)
        for b in range(3):
            mb = m & (banda == b)
            out[mb] = r[idx_banda[b]] + [255]
    if lineas is not None:  # separaciones de dedos/garras: lineas interiores del 3D (cambio de zona o salto de profundidad) dentro del pie
        for z in np.unique(zona[pie]):
            out[pie & lineas & (zona == z)] = rampa_por_zona[int(z)][1] + [255]
    out[anillo] = rampa_por_zona[int(zona[pie][0])][0] + [255]
    return out, pie


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", required=True, help="layout.json del proyecto")
    ap.add_argument("--acciones", help="solo estas acciones (separadas por coma); defecto todas las del layout con carpeta `pies`")
    ap.add_argument("--franja", type=float, default=0.10)
    ap.add_argument("--idx-banda", default="2,3,3")
    ap.add_argument("--sin-lineas", action="store_true", help="no pintar las lineas interiores del 3D en el pie (por defecto si, separan dedos)")
    ap.add_argument("--lin-prof", type=float, default=4.0)
    ap.add_argument("--rampas", help="json de rampas por zona (defecto el `rampas` del layout)")
    a = C.args_tras_guiones(ap)
    L = LY.cargar(a.layout)
    idx = [int(x) for x in a.idx_banda.split(",")]
    ramp = json.load(open(a.rampas or L["rampas"]))["zonas"]
    solo = set(a.acciones.split(",")) if a.acciones else None
    for acc, A in L["acciones"].items():
        if not A["pies"] or (solo and acc not in solo):
            continue
        dst = A["pies"]
        os.makedirs(dst, exist_ok=True)
        meta = json.load(open(os.path.join(A["render"], "meta.json")))
        n = meta["acciones"][acc]["frames"]
        zp = [z["id"] for z in meta["zonas"] if z.get("region") == "pierna"]   # sin zonas_rig: no hay piernas por region y los pies se copian tal cual
        rampa = {int(zid): [hex_rgb(h) for h in v["familias"][0]["colores"]] for zid, v in ramp.items() if v.get("region") == "pierna" and v["familias"]}
        zp = [z for z in zp if z in rampa]
        frames_pies = None if A["pies_frames"] is None else set(A["pies_frames"])
        for d in A["direcciones"]:
            for k in range(n):
                nom = LY.nombre_sprite(acc, d, k) + ".png"
                src = os.path.join(A["sprites"], nom)
                if not zp or (frames_pies is not None and k not in frames_pies):
                    shutil.copy(src, os.path.join(dst, nom))
                    continue
                red = C.leer_png(src)
                col3 = C.leer_png(os.path.join(A["render"], "frames", f"{acc}_{d}_{k:03d}.png"))
                zn = C.leer_png(os.path.join(A["render"], "zn", f"{acc}_{d}_{k:03d}.png"))
                lin = L3.mascara_lineas(A["render"], meta, acc, d, k, a.lin_prof) if not a.sin_lineas else None
                out, pie = procesar(red, col3, zn, zp, rampa, a.franja, idx, lin)
                C.escribir_png(os.path.join(dst, nom), out)
        print(acc, "ok", dst)


if __name__ == "__main__":
    main()
