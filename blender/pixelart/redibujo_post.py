"""Posproceso del redibujo con IA (`assetgen sprites`, etapa ensamblar): imagen 1024 generada -> sprite pixel art en la rejilla/escala del sprite actual.

Solo numpy (+ _comun.py y dibujado.py del repo). Se corre con el python de Blender (tiene numpy; PIL no hace falta):
  PY=<python de Blender, con numpy>     (o cualquier python con numpy)
  $PY redibujo_post.py --guias guias/guias.json --paleta paleta.txt \
        --imagenes imagenes --salida sprites_redibujo            # lote: <pose>_<guia>_v<N>.png -> sprites_redibujo/<mismo nombre>.png
  $PY redibujo_post.py --guias guias/guias.json --paleta ... --pose reposo_se --entrada x.png --salida y.png   # una imagen
  $PY redibujo_post.py ... --imagenes guias --sufijo _color --salida prueba_post        # prueba con los renders a color como entrada falsa

Pasos (por imagen):
  1. quitar el fondo blanco: relleno desde los bordes de los pixeles casi blancos (--blanco), mas 2 px de franja clara pegada al fondo
     (los blancos interiores, p. ej. dientes o brillos, se conservan);
  2. cuantizar a la paleta (OKLab, vecino mas cercano) EN ALTA RESOLUCION y reducir por BLOQUES con la moda (nada de bilineal):
     cada pixel del sprite mira su bloque de k x k px de la imagen; el pixel es opaco si > 50 % del bloque no es fondo; su color es
     el mas frecuente, con peso extra (--peso-oscuro) a los colores oscuros para que no desaparezcan las lineas finas;
  3. alfa binario, limpieza de huerfanos (islas < --isla px, agujeros de 1 px, color aislado), contorno exterior de 1 px
     (version oscura del color vecino, tomada de la paleta; --sin-contorno lo quita) y limpieza final.
Encuadre (modo por defecto `encuadre`): la guia es una ventana de res/k px de sprite con origen entero (guias.json), asi la imagen cae
exactamente en la rejilla de los sprites R4 (celda y pivote iguales). Modo `--ajuste alto`: ademas reescala (centro-abajo de la silueta)
para que la silueta del redibujo mida el MISMO alto en px que la del sprite actual de la pose (corrige redibujos que se salieron de la guia).
La salida es un PNG RGBA del tamano de celda de los sprites (la de guias.json: 236 x 200 a 160 px, 210 x 230 a 208 px).

R6 (hacia un 8), pasos nuevos (todos opcionales):
  * limpieza: tras reducir, `quitar_racimos` absorbe en el vecino mayoritario los racimos de color de < --racimo px (defecto 3) y
    `suavizar_ruido` cambia los pixeles de color aislado dentro de una zona (1 vecino igual o menos y >= 5 de 8 vecinos de otro color)
    (--suavizar pasadas, defecto 1; 0 = no). Van ANTES del contorno y de las lineas, asi nunca tocan las lineas.
  * lineas interiores desde el 3D: --pases DIR (carpeta de render_sprites.py --pases del MISMO render que las guias) pinta con lineas3d.py
    lineas de 1 px donde cambia la zona o hay un salto de profundidad, en el tono oscuro (--oscurecer-lineas, defecto 0.6) del color de
    debajo, DESPUES de toda la limpieza. --lin-prof PX = salto de profundidad (defecto 6).
  Paleta: la del personaje (`extraer_paleta.py`, 24-32 colores de los conceptos en pixel art).

R7, color fijo por zona (--color-zona DIR, DIR = carpeta del render con zn/ y meta.json, la MISMA rejilla que los sprites): cada frame lo
redibuja la IA por separado y los rojos parecidos de la paleta saltan de un frame a otro. Con --color-zona, el color de cada pixel sale de
una RAMPA FIJA de su zona del render 3D (la misma para toda la animacion) y de la luminosidad del redibujo:
  1. pasada 1 (sin zonas): se juntan los colores de paleta usados en cada zona en TODOS los frames y direcciones del lote;
  2. rampas: por zona, hasta --familias-zona familias de color (neutro/gris, rojo, dorado: por croma y matiz OKLab de la paleta) que pesen
     >= --min-familia de la zona; en cada familia los 3-5 colores de paleta mas usados separados >= --sep-rampa de L, ordenados por L.
     Se guardan en --rampas-zona (json; si existe y no se pasa --recalcular-rampas, se reutilizan);
  3. pasada 2: por pixel, familia = la de la zona mas cercana en (a,b) al color del redibujo reducido (oscuros: la familia dominante) y
     color = el de la rampa de esa familia con la L OKLab mas cercana. Fuera de zona (margen de la mascara): paleta normal.
  --igualar-L: ademas, la L media de cada zona se lleva (antes de elegir de la rampa) a la media de la zona en los frames de la misma
  direccion (desplazamiento maximo +-0.08).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C
from dibujado import VEC4, VEC8, moda, quitar_islas, vecinos

import lineas3d as L3


def lab_de(rgb255):
    return C.srgb_a_oklab(np.asarray(rgb255, np.float64) / 255.0)


def cuantizar(rgb, pal_lab):
    """rgb (H,W,3) uint8 -> indices de paleta (H,W) int16 (OKLab, vecino mas cercano). Cachea por color unico."""
    h, w, _ = rgb.shape
    flat = rgb.reshape(-1, 3)
    clave = (flat[:, 0].astype(np.int64) << 16) | (flat[:, 1].astype(np.int64) << 8) | flat[:, 2]
    u, inv = np.unique(clave, return_inverse=True)
    ur = np.stack([(u >> 16) & 255, (u >> 8) & 255, u & 255], 1)
    idx_u = C.asignar(lab_de(ur), pal_lab).astype(np.int16)
    return idx_u[inv].reshape(h, w)


def fondo_blanco(rgb, umbral=232, franja=2):
    """Mascara del fondo: pixeles casi blancos conectados con el borde de la imagen (4-conexo), mas `franja` px de claros pegados."""
    h, w, _ = rgb.shape
    cand = rgb.min(2) >= umbral
    m = np.zeros((h, w), bool)
    m[0, :], m[-1, :], m[:, 0], m[:, -1] = cand[0, :], cand[-1, :], cand[:, 0], cand[:, -1]
    for _ in range(h + w):  # relleno por dilatacion 4-conexa; sale en cuanto no cambia
        n = m.copy()
        n[1:] |= m[:-1]
        n[:-1] |= m[1:]
        n[:, 1:] |= m[:, :-1]
        n[:, :-1] |= m[:, 1:]
        n &= cand
        if (n == m).all():
            break
        m = n
    claro = rgb.min(2) >= 200
    for _ in range(franja):  # franja de antialias: claros pegados al fondo
        n = m.copy()
        n[1:] |= m[:-1]
        n[:-1] |= m[1:]
        n[:, 1:] |= m[:, :-1]
        n[:, :-1] |= m[:, 1:]
        m = m | (n & claro)
    return m


def bordes_enteros(origen, k, n):
    """Bordes enteros de los n bloques de ancho k que empiezan en `origen` (px de la imagen; puede ser fraccionario)."""
    return np.round(origen + np.arange(n + 1) * k).astype(np.int64)


def reducir_media(rgb, bg, pal_lab, ex, ey, con_lab=False):
    """Promedia cada bloque en OKLab (solo pixeles no-fondo) y cuantiza el promedio a la paleta. Mejor que la moda para
    ilustraciones limpias: no hace mosaico de manchas. Devuelve (n_filas, n_cols) int16 (-1 = transparente)."""
    H, W = bg.shape
    x0, x1, y0, y1 = ex[0], ex[-1], ey[0], ey[-1]
    lab = lab_de(rgb.reshape(-1, 3)).reshape(H, W, 3).astype(np.float32)
    ok = (~bg).astype(np.float32)
    LZ = np.zeros((y1 - y0, x1 - x0, 3), np.float32); OK = np.zeros((y1 - y0, x1 - x0), np.float32)
    sy0, sy1, sx0, sx1 = max(y0, 0), min(y1, H), max(x0, 0), min(x1, W)
    if sy1 > sy0 and sx1 > sx0:
        LZ[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = lab[sy0:sy1, sx0:sx1] * ok[sy0:sy1, sx0:sx1, None]
        OK[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = ok[sy0:sy1, sx0:sx1]
    fi, ci = ey[:-1] - y0, ex[:-1] - x0
    suma = np.add.reduceat(np.add.reduceat(LZ, fi, axis=0), ci, axis=1)
    n = np.add.reduceat(np.add.reduceat(OK, fi, axis=0), ci, axis=1)
    tam = (np.diff(ey)[:, None] * np.diff(ex)[None, :]).astype(np.float32)
    media = suma / np.maximum(n, 1)[..., None]
    idx = C.asignar(media.reshape(-1, 3), pal_lab).reshape(n.shape).astype(np.int16)
    res = np.where(n > 0.5 * tam, idx, -1).astype(np.int16)
    return (res, media) if con_lab else res


def reducir_moda(idx, bg, pal_lab, ex, ey, peso_oscuro):
    """idx (H,W) indices de paleta, bg (H,W) fondo. Reduce por bloques [ey[j]:ey[j+1], ex[i]:ex[i+1]] (pueden salirse de la imagen: cuenta
    como fondo). Devuelve (n_filas, n_cols) int16: indice de paleta o -1 (transparente)."""
    K = len(pal_lab)
    H, W = idx.shape
    x0, x1, y0, y1 = ex[0], ex[-1], ey[0], ey[-1]
    # lienzo que cubre todos los bloques; fuera de la imagen = fondo (clase K)
    lienzo = np.full((y1 - y0, x1 - x0), K, np.int16)
    sy0, sy1, sx0, sx1 = max(y0, 0), min(y1, H), max(x0, 0), min(x1, W)
    if sy1 > sy0 and sx1 > sx0:
        sub = np.where(bg, K, idx).astype(np.int16)
        lienzo[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = sub[sy0:sy1, sx0:sx1]
    fi, ci = ey[:-1] - y0, ex[:-1] - x0
    L = pal_lab[:, 0]
    peso = 1.0 + (peso_oscuro - 1.0) * np.clip((0.40 - L) / 0.40, 0, 1)  # los muy oscuros pesan hasta peso_oscuro
    cnt = np.zeros((K + 1, len(fi), len(ci)), np.float32)
    for c in range(K + 1):
        m = (lienzo == c).astype(np.float32)
        cnt[c] = np.add.reduceat(np.add.reduceat(m, fi, axis=0), ci, axis=1)
    tam = (np.diff(ey)[:, None] * np.diff(ex)[None, :]).astype(np.float32)
    opaco = (tam - cnt[K]) > 0.5 * tam
    ganador = (cnt[:K] * peso[:, None, None]).argmax(0).astype(np.int16)
    return np.where(opaco, ganador, -1).astype(np.int16)


# ---------------------------------------------------------------- R7: color fijo por zona
def leer_zona(dir_render, sp, celda):
    """(H,W) int zona del pase zn del frame de la pose (sp = g['sprite']), -1 donde no hay figura."""
    zn = C.leer_png(os.path.join(dir_render, "zn", "%s_%s_%03d.png" % (sp["accion"], sp["dir"], sp["frame_idx"])))
    if zn.shape[1] != celda[0] or zn.shape[0] != celda[1]:
        raise SystemExit("el pase zn mide %s y la celda es %s" % (zn.shape[:2][::-1], celda))
    return np.where(zn[..., 3] >= 128, zn[..., 0].astype(np.int32) // 4, -1)


NOM_FAM = ("neutro", "rojo", "dorado")


def familia_pal(pal_lab, croma_neutro=0.03):
    """Familia de cada color de paleta: 0 neutro (croma OKLab < croma_neutro: grises, plateados, negros), 2 dorado (matiz 50-130 grados),
    1 rojo/otro (el resto: rojos, magentas oscuros)."""
    c = np.hypot(pal_lab[:, 1], pal_lab[:, 2])
    h = np.degrees(np.arctan2(pal_lab[:, 2], pal_lab[:, 1])) % 360
    return np.where(c < croma_neutro, 0, np.where((h >= 50) & (h < 130), 2, 1))


def zonas_armadura(args, meta_zonas):
    """Ids de zona donde SI cabe la familia neutra/gris (armadura/metal/hueso): --neutro-zonas 9,10,13,14 o `auto` (zonas cuyo color medio de
    textura en meta.json tiene un canal >= --neutro-canal, es decir las claras: armadura plateada, cuernos, casco), `todas` (como antes)."""
    if args.neutro_zonas == "todas":
        return None
    if args.neutro_zonas != "auto":
        return {int(x) for x in args.neutro_zonas.split(",") if x.strip()}
    return {z["id"] for z in meta_zonas if max(int(z["color"][i:i + 2], 16) for i in (1, 3, 5)) >= args.neutro_canal}


def calcular_rampas(hist, pal_lab, args, zonas_neutro=None):
    """hist (nz,K): pixeles de cada color de paleta por zona (todos los frames). -> lista por zona de familias
    [{'familia','peso','idx':[indices de paleta ordenados por L]}]."""
    fam = familia_pal(pal_lab)
    L = pal_lab[:, 0]
    out = []
    for z in range(len(hist)):
        h, n = hist[z], hist[z].sum()
        fams = []
        if n >= args.min_px_zona:
            for f in range(3):
                if f == 0 and zonas_neutro is not None and z not in zonas_neutro:
                    continue   # gris/plata solo en armadura: fuera de ella los grises sueltos se funden con la rampa roja/dorada
                nf = h[(fam == f) & (L <= args.l_max_rampa)].sum()
                if nf / n < args.min_familia:
                    continue
                elegidos = []
                for i in np.argsort(-h):
                    if h[i] == 0:
                        break
                    if fam[i] != f or L[i] > args.l_max_rampa or any(abs(L[i] - L[j]) < args.sep_rampa for j in elegidos):
                        continue
                    if len(elegidos) >= 3 and h[i] < 0.03 * nf:   # tras 3 colores, solo los que pesan algo
                        continue
                    elegidos.append(int(i))
                    if len(elegidos) == 5:
                        break
                if elegidos and f == 1 and args.rojo_extra > 0:   # rojos claros usados en la zona (el QEZ salia mas oscuro que el QE)
                    tope = L[elegidos].max()
                    for i in np.argsort(-L):
                        if fam[i] != 1 or L[i] > args.l_max_rampa or L[i] < tope + args.sep_rampa or len(elegidos) >= 6:
                            continue
                        if h[i] >= args.rojo_extra * n:
                            elegidos.append(int(i))
                            tope = max(tope, L[i])
                if elegidos:
                    fams.append({"familia": f, "peso": float(nf / n), "idx": sorted(elegidos, key=lambda i: L[i])})
            fams = sorted(fams, key=lambda d: -d["peso"])[:args.familias_zona]
        out.append(fams)
    return out


def blancos_fuera_de_zona(out, zona, pal_lab, margen=2, l_blanco=0.93):
    """Blancos (L OKLab > l_blanco) de la IA FUERA de la zona del render: a mas de `margen` px de una zona -> transparentes (alucinacion
    fuera de la silueta 3D); dentro del margen -> toman la zona vecina (se recolorean con su rampa). Devuelve (out, zona efectiva)."""
    blanco = (out >= 0) & (zona < 0) & (pal_lab[np.maximum(out, 0), 0] > l_blanco)
    ext = zona.copy()
    for _ in range(margen):
        nb = np.stack([np.roll(np.roll(ext, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        ext = np.where(ext < 0, nb.max(0), ext)
    out = np.where(blanco & (ext < 0), -1, out).astype(out.dtype)
    ef = np.where(blanco & (ext >= 0), ext, zona)
    return out, ef


def aplicar_zona(idx, media, zona, rampas, pal_lab, desplaza=None, oscuro=0.2, brillo_rojo=0.0):
    """Recolorea los pixeles de `idx` (>=0) que caen en una zona con rampa: familia por (a,b) del redibujo reducido (`media`, OKLab) y luego
    el color de la rampa con la L mas cercana (L + desplaza[zona]). Devuelve (idx nuevo, n pixeles recoloreados)."""
    out = idx.copy()
    n = 0
    for z, fams in enumerate(rampas):
        if not fams:
            continue
        m = (idx >= 0) & (zona == z)
        if not m.any():
            continue
        lab = media[m]
        L = lab[:, 0] + (0.0 if desplaza is None else desplaza.get(z, 0.0))
        cen = np.array([pal_lab[f["idx"]][:, 1:].mean(0) for f in fams])
        dab = ((lab[:, None, 1:] - cen[None]) ** 2).sum(-1)
        fi = dab.argmin(1)
        fi[lab[:, 0] < oscuro] = 0                      # oscuros: el matiz no es fiable, familia dominante
        res = np.empty(len(L), np.int16)
        for k, f in enumerate(fams):
            sel = fi == k
            if sel.any():
                ids = np.array(f["idx"])
                Lk = L[sel] + (brillo_rojo if f["familia"] == 1 else 0.0)
                res[sel] = ids[np.abs(pal_lab[ids, 0][None] - Lk[:, None]).argmin(1)]
        out[m] = res
        n += int(m.sum())
    return out, n


def limpiar(idx, isla, huerfanos=1):
    idx = idx.copy()
    if isla > 1:
        idx = quitar_islas(idx, isla)
    for _ in range(max(huerfanos, 0)):
        nb = vecinos(idx, VEC4)
        hueco = (idx < 0) & (nb >= 0).all(0)
        ys, xs, val, cnt = moda(nb, hueco)
        idx[ys, xs] = val
        nb = vecinos(idx, VEC4)
        aislado = (idx >= 0) & ((nb == idx[None]).sum(0) == 0) & ((nb >= 0).sum(0) >= 3)
        ys, xs, val, cnt = moda(nb, aislado)
        ok = cnt >= 2
        idx[ys[ok], xs[ok]] = val[ok]
    return idx


def quitar_racimos(idx, minimo, proteger=None, pasadas=2):
    """Componentes 4-conexas de un mismo color con < `minimo` px (opacos, no protegidos) -> color mayoritario de sus vecinos opacos
    distintos (si no tienen, se dejan). `proteger` (H,W) bool: pixeles que ni se cambian ni cuentan como racimo."""
    from collections import deque
    h, w = idx.shape
    idx = idx.copy()
    prot = np.zeros((h, w), bool) if proteger is None else proteger
    for _ in range(pasadas):
        visto = np.zeros((h, w), bool)
        cambio = False
        for y0, x0 in zip(*np.nonzero((idx >= 0) & ~prot)):
            if visto[y0, x0]:
                continue
            c = idx[y0, x0]
            comp, q = [], deque([(y0, x0)])
            visto[y0, x0] = True
            while q:
                y, x = q.popleft()
                comp.append((y, x))
                for dy, dx in VEC4:
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and not visto[yy, xx] and idx[yy, xx] == c and not prot[yy, xx]:
                        visto[yy, xx] = True
                        q.append((yy, xx))
            if len(comp) >= minimo:
                continue
            votos = {}
            for y, x in comp:
                for dy, dx in VEC4:
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and idx[yy, xx] >= 0 and idx[yy, xx] != c:
                        votos[int(idx[yy, xx])] = votos.get(int(idx[yy, xx]), 0) + 1
            if votos:
                nuevo = max(votos, key=votos.get)
                for y, x in comp:
                    idx[y, x] = nuevo
                cambio = True
        if not cambio:
            break
    return idx


def suavizar_ruido(idx, pasadas=1, proteger=None):
    """Pixel de color aislado en el interior: <= 1 de sus 8 vecinos con su color y >= 5 vecinos de OTRO color comun -> toma ese color."""
    idx = idx.copy()
    K = int(idx.max()) + 1
    for _ in range(pasadas):
        nb = vecinos(idx, VEC8)
        cnt = np.stack([(nb == k).sum(0) for k in range(K)])
        moda_k, c = cnt.argmax(0), cnt.max(0)
        propio = (nb == idx[None]).sum(0)
        m = (idx >= 0) & (c >= 5) & (propio <= 1) & (moda_k != idx)
        if proteger is not None:
            m &= ~proteger
        idx[m] = moda_k[m]
    return idx


def tabla_oscuro(pal_lab, factor):
    """Para cada color de la paleta, el color de la paleta mas cercano a su version oscura (L * factor, mismo matiz)."""
    obj = pal_lab.copy()
    obj[:, 0] *= factor
    return C.asignar(obj, pal_lab)


def contorno(idx, oscuro_de, vec):
    nb = vecinos(idx, vec)
    borde = (idx < 0) & (nb >= 0).any(0)
    out = idx.copy()
    ys, xs, val, _ = moda(nb, borde)
    out[ys, xs] = oscuro_de[val]
    return out


def procesar(rgb, g, pal_rgb, pal_lab, args, ref_bbox=None, lineas=None, zctx=None):
    """rgb (R,R,3) uint8 -> (idx (H,W) int16 con -1 transparente, info). g = entrada de guias.json de la pose."""
    t = {}
    t0 = time.time()
    bg = fondo_blanco(rgb, args.blanco)
    t["fondo"] = time.time() - t0
    t0 = time.time()
    idx = cuantizar(rgb, pal_lab)
    t["cuantizar"] = time.time() - t0
    W, H = g["_celda"]
    k = g["k"]
    ox, oy = g["ventana_origen"]
    # sprite px i  <->  imagen px (i - ox) * k
    org_x, org_y, kk = -ox * k, -oy * k, k
    info = {"k_efectivo": k}
    if args.ajuste == "alto":
        ys, xs = np.nonzero(~bg)
        if len(ys) == 0:
            raise SystemExit("la imagen no tiene silueta")
        h_img = ys.max() + 1 - ys.min()
        sx0, sy0, sx1, sy1 = g["bbox_sprite"]
        kk = h_img / float(sy1 - sy0)  # px de imagen por px de sprite para que la silueta mida el alto del sprite actual
        cx_img, base_img = (xs.min() + xs.max() + 1) / 2.0, ys.max() + 1
        # ancla: centro-abajo de la silueta del redibujo <-> centro-abajo de la del sprite actual
        org_x = cx_img - ((sx0 + sx1) / 2.0) * kk
        org_y = base_img - sy1 * kk
        info["k_efectivo"] = kk
    ex = bordes_enteros(org_x, kk, W)
    ey = bordes_enteros(org_y, kk, H)
    t0 = time.time()
    media = None
    if args.reduccion == "media":
        out, media = reducir_media(rgb, bg, pal_lab, ex, ey, con_lab=True)
    else:
        out = reducir_moda(idx, bg, pal_lab, ex, ey, args.peso_oscuro)
    t["reducir"] = time.time() - t0
    t0 = time.time()
    if zctx is not None:   # color fijo por zona: L por zona del redibujo (para igualar) y recoloreo con las rampas
        if media is None:
            raise SystemExit("--color-zona necesita --reduccion media")
        zona = zctx["zona"]
        mz = (out >= 0) & (zona >= 0)
        info["L_zona"] = {int(z): (float(media[mz & (zona == z)][:, 0].mean()), int((mz & (zona == z)).sum()))
                          for z in np.unique(zona[mz])}
        if zctx.get("rampas") is not None:
            if args.blancos_fuera:
                n0 = int((out >= 0).sum())
                out, zona = blancos_fuera_de_zona(out, zona, pal_lab)
                info["px_blancos_quitados"] = n0 - int((out >= 0).sum())
            out, info["px_zona"] = aplicar_zona(out, media, zona, zctx["rampas"], pal_lab, zctx.get("desplaza"),
                                                brillo_rojo=args.rojo_brillo)
    out = limpiar(out, args.isla, args.huerfanos)
    if args.racimo > 1:
        out = quitar_racimos(out, args.racimo)
    if args.suavizar > 0:
        out = suavizar_ruido(out, args.suavizar)
    if args.racimo > 1 or args.suavizar > 0:
        out = limpiar(out, args.isla, 0)
    if not args.sin_contorno:
        oscuro = tabla_oscuro(pal_lab, args.oscurecer)
        out = contorno(out, oscuro, VEC4)
        out = limpiar(out, 1, 0)
    t["limpiar"] = time.time() - t0
    if lineas is not None:   # lineas del 3D: lo ULTIMO, para que ninguna limpieza las borre
        out, n = L3.pintar(out, lineas, pal_lab, args.oscurecer_lineas)
        info["px_lineas"] = n
    info["tiempos"] = {a: round(b, 2) for a, b in t.items()}
    return out, info


def a_rgba(idx, pal_rgb):
    h, w = idx.shape
    o = np.zeros((h, w, 4), np.uint8)
    m = idx >= 0
    o[m, :3] = np.round(pal_rgb[idx[m]] * 255).astype(np.uint8)
    o[m, 3] = 255
    return o


def construir_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--guias", required=True, help="guias/guias.json")
    ap.add_argument("--paleta", required=True)
    ap.add_argument("--salida", required=True, help="carpeta (lote) o archivo .png (una imagen)")
    ap.add_argument("--imagenes", help="carpeta con <pose>_<guia>_v<N>.png (lote)")
    ap.add_argument("--sufijo", default="", help="en lote, solo <pose><sufijo>*.png (p. ej. _color para la prueba con los renders)")
    ap.add_argument("--pose", help="una imagen: nombre de la pose (clave de guias.json)")
    ap.add_argument("--entrada", help="una imagen: PNG a procesar")
    ap.add_argument("--ajuste", choices=["encuadre", "alto"], default="encuadre")
    ap.add_argument("--blanco", type=int, default=232, help="minimo de canal para contar como blanco de fondo (defecto 232)")
    ap.add_argument("--peso-oscuro", type=float, default=1.7)
    ap.add_argument("--reduccion", choices=["moda", "media"], default="moda", help="moda (renders planos) o media OKLab (ilustraciones limpias)")
    ap.add_argument("--isla", type=int, default=3)
    ap.add_argument("--huerfanos", type=int, default=1)
    ap.add_argument("--oscurecer", type=float, default=0.45, help="factor de L (OKLab) del contorno (defecto 0.45)")
    ap.add_argument("--sin-contorno", action="store_true")
    ap.add_argument("--racimo", type=int, default=3, help="racimos de color de menos de N px se absorben en el vecino mayoritario (<= 1: no)")
    ap.add_argument("--suavizar", type=int, default=1, help="pasadas de suavizado de ruido interno (0: no)")
    ap.add_argument("--pases", help="carpeta de render_sprites.py --pases del mismo render que las guias: pinta lineas interiores del 3D")
    ap.add_argument("--oscurecer-lineas", type=float, default=0.6, help="factor de L (OKLab) de las lineas interiores (defecto 0.6)")
    ap.add_argument("--lin-prof", type=float, default=6.0, help="salto de profundidad (px equivalentes) que marca linea interior")
    ap.add_argument("--mascara-guia", action="store_true", help="recorta el redibujo con la silueta del render (<pose>_prof.png), dilatada --margen px")
    ap.add_argument("--margen", type=int, default=8, help="dilatacion de la mascara de la guia en px de imagen (defecto 8 ~ 1.5 px de sprite)")
    ap.add_argument("--color-zona", metavar="DIR", help="color fijo por zona: carpeta del render (con zn/ y meta.json) de la MISMA rejilla que los sprites")
    ap.add_argument("--rampas-zona", help="json de rampas por zona (defecto <salida>/rampas_zona.json); si existe se reutiliza")
    ap.add_argument("--recalcular-rampas", action="store_true")
    ap.add_argument("--familias-zona", type=int, default=3, help="maximo de familias de color (neutro/rojo/dorado) por zona; 1 = una sola rampa por zona")
    ap.add_argument("--min-familia", type=float, default=0.06, help="una familia entra en la zona si pesa >= esta fraccion de sus pixeles")
    ap.add_argument("--sep-rampa", type=float, default=0.06, help="separacion minima de L OKLab entre colores de una rampa")
    ap.add_argument("--l-max-rampa", type=float, default=0.95, help="los colores de paleta con L OKLab mayor no entran en ninguna rampa (blancos sueltos de la IA)")
    ap.add_argument("--sin-blancos-fuera", dest="blancos_fuera", action="store_false", help="con --color-zona se quitan los blancos de la IA fuera de la silueta 3D; esto lo desactiva")
    ap.add_argument("--min-px-zona", type=int, default=150, help="zonas con menos pixeles (en todo el lote) quedan sin rampa: paleta normal")
    ap.add_argument("--neutro-zonas", default="auto", help="zonas con familia neutra/gris: `auto` (las claras del render: armadura/cuernos), lista de ids o `todas` (como antes)")
    ap.add_argument("--neutro-canal", type=int, default=85, help="auto: una zona es de armadura si algun canal de su color medio en meta.json es >= N (defecto 85)")
    ap.add_argument("--rojo-extra", type=float, default=0.004, help="los rojos claros de paleta usados en >= esta fraccion de los pixeles de la zona se anaden a su rampa roja (0 = no)")
    ap.add_argument("--rojo-brillo", type=float, default=0.04, help="se suma a la L del redibujo al elegir de la rampa roja (0 = como antes)")
    ap.add_argument("--igualar-L", action="store_true", help="con --color-zona: lleva la L media de cada zona a la media de los frames de su direccion")
    return ap


def main():
    ap = construir_parser()
    args = C.args_tras_guiones(ap)
    G = json.load(open(args.guias))
    pal_rgb = C.cargar_paleta(args.paleta)
    pal_lab = C.srgb_a_oklab(pal_rgb)
    meta_pases = json.load(open(os.path.join(args.pases, "meta.json"))) if args.pases else None
    trabajos = []
    if args.entrada:
        trabajos.append((args.pose, args.entrada, args.salida))
    else:
        os.makedirs(args.salida, exist_ok=True)
        for f in sorted(os.listdir(args.imagenes)):
            if not f.lower().endswith(".png"):
                continue
            pose = next((p for p in sorted(G["poses"], key=len, reverse=True) if f.startswith(p + "_") or f == p + ".png"), None)
            if pose is None or (args.sufijo and not f.startswith(pose + args.sufijo)):
                continue
            trabajos.append((pose, os.path.join(args.imagenes, f), os.path.join(args.salida, f)))
    def preparar(pose, ent):
        g = dict(G["poses"][pose])
        g["_celda"] = G["celda"]
        im = C.leer_png(ent)
        rgb = im[..., :3].copy()
        a = im[..., 3]
        rgb[a < 128] = 255  # transparente -> fondo blanco
        if args.mascara_guia:   # lo que la IA dibujo fuera de la silueta del render (suelo, paredes, fondo) se vuelve fondo
            pr = C.leer_png(os.path.join(os.path.dirname(os.path.abspath(args.guias)), pose + "_prof.png"))[..., 0] > 8
            if pr.shape != rgb.shape[:2]:
                raise SystemExit(f"{pose}: la guia mide {pr.shape} y el redibujo {rgb.shape[:2]}")
            m = pr.copy()
            for _ in range(args.margen):
                m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
            rgb[~m] = 255
        marca = None
        if args.pases:
            sp = g["sprite"]
            marca = L3.mascara_lineas(args.pases, meta_pases, sp["accion"], sp["dir"], sp["frame_idx"], args.lin_prof)
        return g, rgb, marca

    zonas_pose = {}
    rampas = desplaza = None
    ruta_ramp = args.rampas_zona or (os.path.join(args.salida, "rampas_zona.json") if not args.entrada else None)
    if args.color_zona:
        for pose, ent, sal in trabajos:
            zonas_pose[pose] = leer_zona(args.color_zona, G["poses"][pose]["sprite"], G["celda"])
        K = len(pal_lab)
        nz = max(int(z.max()) for z in zonas_pose.values()) + 1
        info_p1 = {}
        if ruta_ramp and os.path.exists(ruta_ramp) and not args.recalcular_rampas:
            rj = json.load(open(ruta_ramp))
            hexs = [C.rgb_a_hex(c) for c in pal_rgb]
            rampas = [[{"familia": f["familia"], "peso": f["peso"], "idx": [hexs.index(h) for h in f["colores"]]} for f in zona]
                      for zona in rj["zonas_rampas"]]
            print("rampas leidas de", ruta_ramp)
        if rampas is None or args.igualar_L:
            hist = np.zeros((nz, K))
            for pose, ent, sal in trabajos:   # pasada 1: sin recolorear por zona
                g, rgb, marca = preparar(pose, ent)
                out, info = procesar(rgb, g, pal_rgb, pal_lab, args, lineas=None, zctx={"zona": zonas_pose[pose], "rampas": None})
                zz = zonas_pose[pose]
                m = (out >= 0) & (zz >= 0)
                hist += np.bincount(zz[m] * K + out[m], minlength=nz * K).reshape(nz, K)
                info_p1[pose] = info["L_zona"]
                print("pasada 1:", pose, flush=True)
        if rampas is None:
            zn_meta = json.load(open(os.path.join(args.color_zona, "meta.json")))["zonas"]
            rampas = calcular_rampas(hist, pal_lab, args, zonas_armadura(args, zn_meta))
            if ruta_ramp:
                os.makedirs(os.path.dirname(os.path.abspath(ruta_ramp)), exist_ok=True)
                regs = {z["id"]: z.get("region", "") for z in json.load(open(os.path.join(args.color_zona, "meta.json")))["zonas"]}
                json.dump({"paleta": os.path.abspath(args.paleta), "zonas": {str(z): {
                    "region": regs.get(z), "pixeles": int(hist[z].sum()),
                    "familias": [{"familia": NOM_FAM[f["familia"]], "peso": round(f["peso"], 3),
                                  "colores": [C.rgb_a_hex(pal_rgb[i]) for i in f["idx"]],
                                  "L": [round(float(pal_lab[i, 0]), 3) for i in f["idx"]]} for f in rampas[z]]}
                    for z in range(nz)},
                    "zonas_rampas": [[{"familia": f["familia"], "peso": f["peso"], "colores": [C.rgb_a_hex(pal_rgb[i]) for i in f["idx"]]}
                                      for f in zona] for zona in rampas]}, open(ruta_ramp, "w"), indent=1)
                print("rampas ->", ruta_ramp)
        if args.igualar_L:
            por_dir = {}
            for pose, lz in info_p1.items():
                por_dir.setdefault(G["poses"][pose]["sprite"]["dir"], {})[pose] = lz
            desplaza = {}
            for d, poses in por_dir.items():
                for z in range(nz):
                    medias = {p: lz[z][0] for p, lz in poses.items() if z in lz and lz[z][1] >= 20}
                    if len(medias) >= 2:
                        objetivo = float(np.mean(list(medias.values())))
                        for p, mL in medias.items():
                            desplaza.setdefault(p, {})[z] = float(np.clip(objetivo - mL, -0.08, 0.08))
    for pose, ent, sal in trabajos:
        t0 = time.time()
        g, rgb, marca = preparar(pose, ent)
        zctx = None
        if args.color_zona:
            zctx = {"zona": zonas_pose[pose], "rampas": rampas, "desplaza": (desplaza or {}).get(pose)}
        out, info = procesar(rgb, g, pal_rgb, pal_lab, args, lineas=marca, zctx=zctx)
        C.escribir_png(sal, a_rgba(out, pal_rgb))
        ys, xs = np.nonzero(out >= 0)
        print("%s -> %s  bbox %s  px %d  %.1fs %s" % (os.path.basename(ent), os.path.basename(sal),
              (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(ys) else None, len(ys),
              time.time() - t0, info["tiempos"]))


if __name__ == "__main__":
    main()
