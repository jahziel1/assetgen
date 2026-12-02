"""Arma las hojas de NORMALES (`<accion>_n.png`) de un personaje desde el pase `zn` del render comun (hito 5b de luz). No toca el color: escribe SOLO `_n.png`.

Formato (docs/diseno_luz_5b.md §3): misma hoja, mismo tamano, misma celda y mismas filas de direccion que `<accion>.png`; RGBA8: RGB = (nx, ny, nz)*0.5+0.5,
convencion OpenGL (x a la derecha, y ARRIBA en pantalla, z hacia el espectador), espacio de camara; A = alfa de la hoja de COLOR (no se pinta normal fuera del sprite).
El pase `zn` de `render_sprites.py` trae G = nx, B = ny (x0.5+0.5) y alfa = silueta del 3D; nz = sqrt(1-nx^2-ny^2).

Colocacion: las celdas del render comun YA estan en la celda comun (misma que las hojas base y la que `colocacion.py`/`armar_hojas.py --anclar` usan como destino de los
redibujos), asi que las normales caen donde el 3D y, con la colocacion, donde el color. Contorno: el color lleva 1 px de contorno (y el redibujo de la IA puede derivar 1-2 px)
que el pase 3D no tiene: esos pixeles (alfa de color > 0 sin normal 3D) reciben la normal del vecino valido mas cercano, inclinada hacia fuera (`rellenar_contorno`).
--espejo: una direccion sin render real (falta su `zn`) que sale de una real (ESPEJO de _layout: w<-e, sw<-se, nw<-ne) se obtiene VOLTEANDO la celda y NEGANDO nx.

--layout <layout[_fiel].json> (enemigos con redibujo de la IA): las direcciones REALES de cada accion son las del layout (p. ej. s,se,e,ne,n); las demas (w, sw, nw) se obtienen
volteando la celda de la real y negando nx AUNQUE el 3D tenga su zn propio, porque el color de esas filas es el volteo del color de la real (la hoja de normales debe seguir al color).
--emisivo "zona:fuerza,...": ademas escribe `<accion>_e.png` (misma hoja): RGB = color del arte, A = fuerza*255, solo en los pixeles del color que (a) estan a <= `--radio-emision`
px (def. 2: la deriva del redibujo) de una zona emisiva del pase `zn` (R = zona*4+banda) y (b) tienen color calido y vivo (naranja, amarillo, rojo de brasa). Las celdas espejadas voltean la zona igual.

Uso (python con numpy; PIL opcional):
  PY armar_normales.py --render <salida>/render/comun --hojas <salida>/hojas_base [--espejo] [--acciones a,b] [--capas piernas,torso,...]
                       [--layout <salida>/layout_fiel.json] [--emisivo 6:0.9,9:1.0,12:1.0] [--radio-emision 2]
  Si `hojas/sheets.json` tiene `capas` (nivel base): una hoja por capa (`zn_<capa>` -> `<hojas>/<carpeta>/<accion>_n.png`); si no, el cuerpo (`zn` -> `<hojas>/<accion>_n.png`).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C
import _layout as LY

VECINOS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def normales_de_zn(zn):
    """zn (H,W,4) uint8 -> (n (H,W,3) float32 en [-1,1] con nz >= 0, valido (H,W) bool)."""
    valido = zn[..., 3] > 0
    nx = zn[..., 1].astype(np.float32) / 255.0 * 2 - 1
    ny = zn[..., 2].astype(np.float32) / 255.0 * 2 - 1
    nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
    n = np.stack([nx, ny, nz], axis=2)
    n[~valido] = (0, 0, 1)
    return n, valido


def rellenar_contorno(n, valido, objetivo, radio=8):
    """Normal de los pixeles `objetivo & ~valido`: la del vecino valido mas cercano (por anillos de 1 px, promedio de los vecinos ya resueltos), inclinada hacia fuera
    (xy = 0.4 * vecino + 0.9 * direccion hacia fuera, z = 0.35). Lo que quede a mas de `radio` px de toda normal valida queda plano (0,0,1). Devuelve (n, relleno bool)."""
    H, W = valido.shape
    n = n.copy()
    hecho = valido.copy()
    falta = objetivo & ~valido
    puestos = np.zeros_like(valido)
    for _ in range(radio):
        if not falta.any():
            break
        acc = np.zeros((H, W, 3), np.float32)
        pos = np.zeros((H, W, 2), np.float32)
        cnt = np.zeros((H, W), np.float32)
        hp = np.pad(hecho, 1)
        npad = np.pad(n, ((1, 1), (1, 1), (0, 0)))
        for dy, dx in VECINOS:
            m = hp[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
            acc += npad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] * m[..., None]
            pos += np.array([dx, -dy], np.float32) * m[..., None]   # direccion hacia el vecino (x derecha, y arriba)
            cnt += m
        nuevo = falta & (cnt > 0)
        if not nuevo.any():
            break
        c = np.maximum(cnt, 1)[..., None]
        cerca = acc / c
        fuera = -pos / c                                           # del vecino hacia este pixel
        fuera /= np.maximum(np.linalg.norm(fuera, axis=2, keepdims=True), 1e-6)
        ext = np.empty_like(cerca)
        ext[..., :2] = cerca[..., :2] * 0.4 + fuera * 0.9
        ext[..., 2] = 0.35
        ext /= np.maximum(np.linalg.norm(ext, axis=2, keepdims=True), 1e-6)
        n[nuevo] = ext[nuevo]
        hecho |= nuevo
        puestos |= nuevo
        falta &= ~nuevo
    return n, puestos


def empaquetar(n, alfa):
    """n (H,W,3) en [-1,1], alfa (H,W) uint8 -> RGBA uint8 (fuera de alfa: normal plana, alfa 0)."""
    n = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
    out = np.zeros(n.shape[:2] + (4,), np.uint8)
    out[..., :3] = np.round((n * 0.5 + 0.5) * 255)
    out[..., 3] = alfa
    fuera = alfa == 0
    out[fuera, :3] = (128, 128, 255)
    return out


def voltear_zn(zn):
    """Espejo horizontal de una celda zn: se voltea y se niega nx (G' = 255 - G)."""
    z = np.ascontiguousarray(zn[:, ::-1]).copy()
    m = z[..., 3] > 0
    z[..., 1][m] = 255 - z[..., 1][m]
    return z


def dilatar_fuerza(f, radio):
    """Maximo de `f` (H,W float) en la vecindad cuadrada de `radio` px."""
    if radio <= 0:
        return f
    H, W = f.shape
    p = np.pad(f, radio)
    out = np.zeros_like(f)
    for dy in range(2 * radio + 1):
        for dx in range(2 * radio + 1):
            out = np.maximum(out, p[dy:dy + H, dx:dx + W])
    return out


def calido_vivo(rgb):
    """(H,W,3) uint8 -> bool: naranja, amarillo o rojo de brasa luminoso (R alto, R-B grande); no el hueso claro ni el rojo oscuro."""
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    return (r >= 170) & (r - b >= 90) & (g >= 50) & (g >= b)


def frio_vivo(rgb):
    """(H,W,3) uint8 -> bool: turquesa/cian luminoso (joyas, piedras); no el morado ni el azul oscuro de la piel."""
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    return (g >= 140) & (b >= 140) & (g - r >= 70) & (b - r >= 70)


def leer_emisivo(texto):
    """"6:0.9,10f:0.5" -> ({zona: fuerza}, {zonas frias}). El sufijo `f` pide color frio vivo (turquesa) en vez de calido."""
    emisivo, frias = {}, set()
    for kv in texto.split(","):
        k, v = kv.split(":")
        k = k.strip()
        if k.endswith("f"):
            k = k[:-1]
            frias.add(int(k))
        emisivo[int(k)] = float(v)
    return emisivo, frias


def emision_celda(color_cell, zn, emisivo, radio, frias=frozenset()):
    """Celda `_e` (H,W,4) uint8 desde el color y el zn (ya volteado si es una direccion espejada). Devuelve (celda, pixeles emisivos)."""
    valido = zn[..., 3] > 0
    zona = zn[..., 0] // 4
    f = np.zeros(valido.shape, np.float32)
    ff = np.zeros(valido.shape, np.float32)
    for z, fuerza in emisivo.items():
        d = dilatar_fuerza(((zona == z) & valido).astype(np.float32) * fuerza, radio)
        if z in frias:
            ff = np.maximum(ff, d)
        else:
            f = np.maximum(f, d)
    rgb = color_cell[..., :3]
    vivo = color_cell[..., 3] > 0
    cal = vivo & (f > 0) & calido_vivo(rgb)
    fri = vivo & (ff > 0) & frio_vivo(rgb) & ~cal
    f = np.where(fri, ff, f)
    cand = cal | fri
    out = np.zeros(color_cell.shape, np.uint8)
    out[cand, :3] = color_cell[cand, :3]
    out[cand, 3] = np.round(f[cand] * 255).astype(np.uint8)
    return out, int(cand.sum())


def hoja_normales(color, sh_acc, W, H, ruta_zn, espejo, reales_layout=None, emisivo=None, radio_emision=2, frias=frozenset()):
    """color: hoja RGBA de la accion; sh_acc: entrada de sheets.json; ruta_zn(d,k) -> ruta del zn de esa celda. `reales_layout`: direcciones reales (redibujadas) de la accion; las demas
    salen del espejo aunque exista su zn. Devuelve (hoja _n RGBA, estadisticas, hoja _e RGBA o None)."""
    out = np.zeros(color.shape, np.uint8)
    out[..., :3] = (128, 128, 255)
    emi = np.zeros(color.shape, np.uint8) if emisivo else None
    est = {"celdas": 0, "sin_zn": 0, "espejadas": 0, "relleno_px": 0, "plano_px": 0, "color_px": 0, "emisivos_px": 0}
    reales = {d for d in LY.DIRS if os.path.exists(ruta_zn(d, 0))}
    if reales_layout is not None:
        reales &= set(reales_layout)
    esp = LY.faltantes_por_espejo(reales) if (espejo or reales_layout is not None) else {}
    for d, fila in sh_acc["filas"].items():
        for k in range(sh_acc["frames"]):
            sl = (slice(fila * H, (fila + 1) * H), slice(k * W, (k + 1) * W))
            alfa = color[sl][..., 3]
            if not (alfa > 0).any():
                continue
            if d in reales:
                zn = C.leer_png(ruta_zn(d, k))
            elif d in esp:
                zn = voltear_zn(C.leer_png(ruta_zn(esp[d], k)))
                est["espejadas"] += 1
            else:
                est["sin_zn"] += 1
                zn = np.zeros((H, W, 4), np.uint8)
            if zn.shape[:2] != (H, W):
                raise SystemExit(f"{ruta_zn(d, k)}: {zn.shape[:2]} no coincide con la celda {(H, W)}")
            n, val = normales_de_zn(zn)
            obj = alfa > 0
            n, puestos = rellenar_contorno(n, val, obj)
            plano = obj & ~val & ~puestos
            n[plano] = (0, 0, 1)
            out[sl] = empaquetar(n, alfa)
            if emisivo:
                emi[sl], npx = emision_celda(color[sl], zn, emisivo, radio_emision, frias)
                est["emisivos_px"] += npx
            est["celdas"] += 1
            est["relleno_px"] += int(puestos.sum())
            est["plano_px"] += int(plano.sum())
            est["color_px"] += int(obj.sum())
    return out, est, emi


def procesar_carpeta(carpeta, zn_dir, espejo, acciones, etiqueta, layout=None, emisivo=None, radio_emision=2, frias=frozenset()):
    sh = json.load(open(os.path.join(carpeta, "sheets.json")))
    W, H = sh["celda"]
    total = {"hojas": 0, "celdas": 0, "sin_zn": 0, "espejadas": 0, "relleno_px": 0, "plano_px": 0, "color_px": 0, "emisivos_px": 0, "hojas_e": 0}
    for acc, a in sh["acciones"].items():
        if acciones and acc not in acciones:
            continue
        ruta_color = os.path.join(carpeta, a["archivo"])
        if not os.path.exists(ruta_color):
            continue
        color = C.leer_png(ruta_color)
        if color.shape[:2] != (a["alto"], a["ancho"]):
            raise SystemExit(f"{ruta_color}: {color.shape[:2]} distinto de sheets.json {(a['alto'], a['ancho'])}")
        reales = layout["acciones"][acc]["direcciones"] if layout and acc in layout.get("acciones", {}) else None
        hoja, est, emi = hoja_normales(color, a, W, H, lambda d, k, acc=acc: os.path.join(zn_dir, f"{acc}_{d}_{k:03d}.png"), espejo, reales, emisivo, radio_emision, frias)
        C.escribir_png(os.path.join(carpeta, a["archivo"].replace(".png", "_n.png")), hoja)
        total["hojas"] += 1
        if emi is not None and est["emisivos_px"] > 0:   # solo las acciones con algo que brille escriben `_e.png`
            C.escribir_png(os.path.join(carpeta, a["archivo"].replace(".png", "_e.png")), emi)
            total["hojas_e"] += 1
        for kk in est:
            total[kk] += est[kk]
    print(f"{etiqueta}: {total['hojas']} hojas _n | celdas {total['celdas']} | px de color {total['color_px']} | rellenados por vecino {total['relleno_px']} "
          f"({100.0 * total['relleno_px'] / max(1, total['color_px']):.1f} %) | planos {total['plano_px']} | espejadas {total['espejadas']} | sin zn {total['sin_zn']}"
          + (f" | _e: {total['hojas_e']} hojas, {total['emisivos_px']} px emisivos" if emisivo else ""))
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", required=True, help="render/comun (con zn/ y zn_<capa>/)")
    ap.add_argument("--hojas", required=True, help="carpeta de hojas con sheets.json (p. ej. hojas_base): escribe <accion>_n.png junto a <accion>.png")
    ap.add_argument("--espejo", action="store_true")
    ap.add_argument("--acciones", help="solo estas acciones (coma)")
    ap.add_argument("--capas", help="solo estas capas (coma)")
    ap.add_argument("--layout", help="layout.json / layout_fiel.json: direcciones reales por accion (las demas se espejan, ver arriba)")
    ap.add_argument("--emisivo", help="zona:fuerza,... -> escribe tambien <accion>_e.png (ver arriba)")
    ap.add_argument("--radio-emision", type=int, default=2, help="tolerancia (px) de la deriva del redibujo para la emision (def. 2)")
    a = C.args_tras_guiones(ap)
    layout = json.load(open(a.layout)) if a.layout else None
    emisivo, frias = leer_emisivo(a.emisivo) if a.emisivo else (None, frozenset())
    acc = set(a.acciones.split(",")) if a.acciones else None
    sh = json.load(open(os.path.join(a.hojas, "sheets.json")))
    capas = sh.get("capas")
    if capas:
        for c in capas:
            if a.capas and c["nombre"] not in a.capas.split(","):
                continue
            procesar_carpeta(os.path.join(a.hojas, c["carpeta"]), os.path.join(a.render, "zn_" + c["nombre"]), a.espejo, acc, c["nombre"], layout, emisivo, a.radio_emision, frias)
    else:
        procesar_carpeta(a.hojas, os.path.join(a.render, "zn"), a.espejo, acc, "cuerpo", layout, emisivo, a.radio_emision, frias)


if __name__ == "__main__":
    main()
