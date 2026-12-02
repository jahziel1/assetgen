"""Reduccion FIEL del redibujo con IA (`assetgen sprites ensamblar` con `posproceso: {modo: fiel}`): imagen 1024 de la IA -> sprite pixel art que conserva
los colores, formas y detalles del dibujo, con paleta corta COMUN al personaje (no parpadea), sin ruido y con contorno de 1 px.

Por que existe (diagnostico en docs/ESTADO.md, «Reduccion fiel»): el modo actual (`redibujo_post.py`) reduce por moda en alta resolucion, recolorea cada zona 3D con
rampas generadas (el color del dibujo se sustituye por el de la rampa) y pinta lineas 3D; de ahi salen las manchas y los colores corridos. Aqui el color SIEMPRE es el del dibujo.

Solo numpy (+ _comun.py, _layout.py, dibujado.py y redibujo_post.py del repo). Se corre con el python de Blender o cualquiera con numpy:
  PY -I redibujo_fiel.py --layout <salida>/layout.json --paleta-salida paleta.txt --solo-paleta              # 1) paleta comun del personaje
  PY -I redibujo_fiel.py --layout <salida>/layout.json --paleta paleta.txt --sprites-raiz <dir> [--acciones a,b]  # 2) sprites <dir>/<accion>/<pose>_qp.png

Pasos:
  1. PALETA (una por personaje): k-means ponderado en OKLab sobre los pixeles de figura de TODOS los crudos (fondo blanco y lo que la IA dibujo fuera de la silueta de
     la guia, quitados). Los colores se agrupan en cubos de 6 bits y pesan count**--peso-paleta (0.5: los colores raros del dibujo -ojos, brasas, dientes- no
     los traga el pelaje); semillas por el punto mas lejano; `--colores` centros, mas los acentos de la guia (naranja cempasuchil, jade, turquesa, rojo sangre, hueso,
     oro) SOLO si aparecen en el dibujo y la paleta no los tiene cerca; tope --max-colores.
  2. REDUCCION: la ventana de la guia (guias.json) se divide en bloques de k x k px; cada pixel del sprite = promedio por area en OKLab de los pixeles no-fondo del bloque
     (opaco si cubre > --cobertura); `--nitidez` (0-1) devuelve a L el contraste que el promedio quita; despues se cuantiza a la paleta comun (vecino mas cercano).
  3. LIMPIEZA SUAVE: huerfanos/islas del silueta; racimos de < --racimo px (conexos en 8) que se parecen (< --umbral-racimo en OKLab) a su vecino mayoritario se
     absorben; los de color muy distinto (ojo, roseta, diente) se CONSERVAN.
  4. CONTORNO de 1 px (--contorno vecino|falta|unico): version oscura (L * --oscurecer) del color vecino tomada de la paleta; `falta` no lo pone donde el borde del
     dibujo ya es oscuro (el contorno de la IA); `unico` usa un solo color oscuro.
  5. ESTABILIZADOR opcional (--estabilizar F, 0 = no): lleva la L/a/b media de cada zona 3D del frame hacia la media de la misma direccion en todos los frames (tope
     --estab-max); solo mueve la media (nunca sustituye el color del dibujo). Necesita el render por accion (`render/<accion>/zn`).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C
import _layout as LY
from dibujado import VEC4, VEC8, quitar_islas, vecinos
import redibujo_post as RP

ACENTOS = {"cempasuchil": "#F28C28", "jade": "#2FA37A", "turquesa": "#3FC1C9", "rojo": "#A1121F", "hueso": "#ECE2CC", "oro": "#E0B040"}


# ---------------------------------------------------------------- entrada
def cargar_pose(A, G, pose, args):
    """(g, rgb, bg) de una pose: g = entrada de guias.json con `_celda`; bg = fondo (blanco conectado al borde + lo de fuera de la silueta de la guia)."""
    g = dict(G["poses"][pose])
    g["_celda"] = G["celda"]
    im = C.leer_png(os.path.join(A["crudo"], pose + "_qp.png"))
    rgb = im[..., :3].copy()
    rgb[im[..., 3] < 128] = 255
    pr = C.leer_png(os.path.join(A["guias"], pose + "_prof.png"))[..., 0] > 8
    if pr.shape != rgb.shape[:2]:
        raise SystemExit("%s: la guia mide %s y el redibujo %s" % (pose, pr.shape, rgb.shape[:2]))
    m = pr.copy()
    for _ in range(args.margen):
        m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    bg = RP.fondo_blanco(rgb, args.blanco) | ~m
    return g, rgb, bg


def poses_de(L, acciones=None):
    """[(accion, A, G, pose)] de todas las poses reales del layout."""
    out = []
    for nom, A in L["acciones"].items():
        if acciones and nom not in acciones:
            continue
        G = json.load(open(os.path.join(A["guias"], "guias.json")))
        for d in A["direcciones"]:
            for k in range(A["frames"]):
                out.append((nom, A, G, LY.nombre_pose(nom, d, k)))
    return out


# ---------------------------------------------------------------- paleta comun
def muestrear(rgb, bg, paso=3):
    """Colores de figura (clave de 6 bits por canal) de una subrejilla: array uint32."""
    sub = rgb[::paso, ::paso][~bg[::paso, ::paso]]
    q = (sub >> 2).astype(np.uint32)
    return (q[:, 0] << 12) | (q[:, 1] << 6) | q[:, 2]


def clave_a_rgb(keys):
    k = keys.astype(np.int64)
    return (np.stack([(k >> 12) & 63, (k >> 6) & 63, k & 63], 1) * 4 + 2) / 255.0


def kmeans_ponderado(pts, w, k, iteraciones=40):
    """k-means en OKLab con pesos; semillas: el punto de mayor peso y despues el de mayor w * distancia^2 al centro mas cercano (deterministas)."""
    cen = [pts[w.argmax()]]
    d2 = ((pts - cen[0]) ** 2).sum(1)
    for _ in range(1, k):
        i = (w * d2).argmax()
        cen.append(pts[i])
        d2 = np.minimum(d2, ((pts - pts[i]) ** 2).sum(1))
    cen = np.array(cen)
    for _ in range(iteraciones):
        idx = C.asignar(pts, cen)
        nuevo = cen.copy()
        for j in range(len(cen)):
            m = idx == j
            if m.any():
                nuevo[j] = (pts[m] * w[m, None]).sum(0) / w[m].sum()
        if np.allclose(nuevo, cen, atol=1e-5):
            break
        cen = nuevo
    return cen


def construir_paleta(muestras, args):
    """muestras: lista de arrays uint32 (claves de color). Devuelve (pal_rgb (K,3) 0..1 ordenada por L, info)."""
    todo = np.concatenate(muestras)
    keys, cnt = np.unique(todo, return_counts=True)
    rgb = clave_a_rgb(keys)
    lab = C.srgb_a_oklab(rgb)
    w = cnt.astype(np.float64) ** args.peso_paleta
    cen = kmeans_ponderado(lab, w, args.colores)
    # centros casi iguales -> uno solo
    keep = []
    for i in range(len(cen)):
        if all(np.linalg.norm(cen[i] - cen[j]) > args.sep_paleta for j in keep):
            keep.append(i)
    cen = cen[keep]
    info = {"colores_kmeans": len(cen), "colores_unicos": int(len(keys)), "pixeles_muestra": int(len(todo)), "acentos": []}
    if args.acentos:
        total = cnt.sum()
        for nom, hx in ACENTOS.items():
            al = C.srgb_a_oklab(np.array([C.hex_a_rgb(hx)]))[0]
            d_p = np.sqrt(((lab - al) ** 2).sum(1))
            cerca = cnt[d_p < args.radio_acento].sum() / total
            d_cen = np.sqrt(((cen - al) ** 2).sum(1)).min()
            if cerca >= args.min_acento and d_cen > args.sep_acento and len(cen) < args.max_colores:
                # el acento se coloca donde esta realmente el color del dibujo (media de los pixeles cercanos), no el hex de la guia
                m = d_p < args.radio_acento
                cen = np.vstack([cen, (lab[m] * w[m, None]).sum(0) / w[m].sum()])
                info["acentos"].append({"nombre": nom, "fraccion": round(float(cerca), 4)})
    rgbp = np.clip(C.oklab_a_srgb(cen), 0, 1)
    rgbp = np.round(rgbp * 255) / 255.0
    ordena = np.argsort(C.srgb_a_oklab(rgbp)[:, 0])
    return rgbp[ordena], info


# ---------------------------------------------------------------- reduccion
def promedio_area(rgb, bg, ex, ey):
    """Promedio por area en OKLab de los pixeles no-fondo de cada bloque. -> (media (H,W,3) float32, cobertura (H,W) 0..1). Los bloques pueden salirse de la imagen."""
    H, W = bg.shape
    x0, x1, y0, y1 = int(ex[0]), int(ex[-1]), int(ey[0]), int(ey[-1])
    sy0, sy1, sx0, sx1 = max(y0, 0), min(y1, H), max(x0, 0), min(x1, W)
    LZ = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    OK = np.zeros((y1 - y0, x1 - x0), np.float32)
    if sy1 > sy0 and sx1 > sx0:
        sub = rgb[sy0:sy1, sx0:sx1]
        lab = C.srgb_a_oklab(sub.reshape(-1, 3) / 255.0).reshape(sub.shape).astype(np.float32)
        ok = (~bg[sy0:sy1, sx0:sx1]).astype(np.float32)
        LZ[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = lab * ok[..., None]
        OK[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = ok
    fi, ci = ey[:-1] - y0, ex[:-1] - x0
    suma = np.add.reduceat(np.add.reduceat(LZ, fi, axis=0), ci, axis=1)
    n = np.add.reduceat(np.add.reduceat(OK, fi, axis=0), ci, axis=1)
    tam = (np.diff(ey)[:, None] * np.diff(ex)[None, :]).astype(np.float32)
    return suma / np.maximum(n, 1)[..., None], n / tam


def afilar(media, op, f):
    """Devuelve a la media el contraste que el promedio por area quita (mascara de realce con vecinos 8, solo entre pixeles opacos): media + f * (media - desenfoque)."""
    if f <= 0:
        return media
    w = op.astype(np.float32)
    pm = np.pad(media * w[..., None], ((1, 1), (1, 1), (0, 0)))
    pw = np.pad(w, 1)
    h, ww = w.shape
    s = sum(pm[1 + dy:1 + dy + h, 1 + dx:1 + dx + ww] for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    n = sum(pw[1 + dy:1 + dy + h, 1 + dx:1 + dx + ww] for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    blur = s / np.maximum(n, 1)[..., None]
    out = media + f * (media - blur) * op[..., None]
    out[..., 0] = np.clip(out[..., 0], 0.0, 1.0)
    return out


# ---------------------------------------------------------------- limpieza suave
def racimos_suaves(idx, pal_lab, minimo, umbral, pasadas=2):
    """Racimos (conexos en 8, mismo color) de < `minimo` px que se parecen (< `umbral` en OKLab) al color mayoritario de sus vecinos (4) -> ese color.
    Los de color muy distinto se conservan: son detalle (ojo, roseta, diente), no ruido."""
    from collections import deque
    h, w = idx.shape
    idx = idx.copy()
    for _ in range(pasadas):
        visto = np.zeros((h, w), bool)
        cambio = False
        for y0, x0 in zip(*np.nonzero(idx >= 0)):
            if visto[y0, x0]:
                continue
            c = idx[y0, x0]
            comp, q = [], deque([(y0, x0)])
            visto[y0, x0] = True
            while q:
                y, x = q.popleft()
                comp.append((y, x))
                for dy, dx in VEC8:
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and not visto[yy, xx] and idx[yy, xx] == c:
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
            if not votos:
                continue
            nuevo = max(votos, key=lambda v: (votos[v], -np.linalg.norm(pal_lab[v] - pal_lab[c])))
            if np.linalg.norm(pal_lab[nuevo] - pal_lab[c]) < umbral:
                for y, x in comp:
                    idx[y, x] = nuevo
                cambio = True
        if not cambio:
            break
    return idx


def contorno_fiel(idx, pal_lab, factor, modo, l_oscuro=0.32):
    """Contorno exterior de 1 px (4-vecindad). vecino: version oscura (L*factor) del color vecino tomada de la paleta; unico: el color mas oscuro de la paleta;
    falta: como vecino pero no donde TODOS los vecinos opacos ya son oscuros (L < l_oscuro): ahi el dibujo ya trae su contorno."""
    nb = vecinos(idx, VEC4)
    borde = (idx < 0) & (nb >= 0).any(0)
    out = idx.copy()
    if modo == "unico":
        out[borde] = int(pal_lab[:, 0].argmin())
        return out
    oscuro = RP.tabla_oscuro(pal_lab, factor)
    L = pal_lab[:, 0]
    ys, xs = np.nonzero(borde)
    for y, x in zip(ys, xs):
        vec = [int(nb[i, y, x]) for i in range(nb.shape[0]) if nb[i, y, x] >= 0]
        if modo == "falta" and all(L[v] < l_oscuro for v in vec):
            continue
        v = max(set(vec), key=vec.count)
        out[y, x] = oscuro[v]
    return out


def procesar(rgb, bg, g, pal_lab, args):
    """-> (idx (H,W) int16, -1 transparente; media OKLab (H,W,3), op (H,W) bool)."""
    W, H = g["_celda"]
    k = g["k"]
    ox, oy = g["ventana_origen"]
    ex = RP.bordes_enteros(-ox * k, k, W)
    ey = RP.bordes_enteros(-oy * k, k, H)
    media, cov = promedio_area(rgb, bg, ex, ey)
    op = cov > args.cobertura
    media = afilar(media, op, args.nitidez)
    return media, op


def cuantizar_media(media, op, pal_lab):
    idx = C.asignar(media.reshape(-1, 3).astype(np.float64), pal_lab).reshape(op.shape).astype(np.int16)
    return np.where(op, idx, -1).astype(np.int16)


def limpiar_y_contornear(idx, pal_lab, args):
    out = RP.limpiar(idx, args.isla, args.huerfanos)
    if args.racimo > 1:
        out = racimos_suaves(out, pal_lab, args.racimo, args.umbral_racimo)
        out = RP.limpiar(out, args.isla, 0)
    if not args.sin_contorno:
        out = contorno_fiel(out, pal_lab, args.oscurecer, args.contorno)
        out = RP.limpiar(out, 1, 0)
    return out


def a_rgba(idx, pal_rgb):
    o = np.zeros(idx.shape + (4,), np.uint8)
    m = idx >= 0
    o[m, :3] = np.round(pal_rgb[idx[m]] * 255).astype(np.uint8)
    o[m, 3] = 255
    return o


# ---------------------------------------------------------------- estabilizador por zona (opcional)
def desplazamientos_zona(A, G, medias, ops, args):
    """{pose: {zona: delta OKLab (3,)}}: lleva la media de cada zona de cada frame hacia la media de la misma DIRECCION en todos sus frames (tope --estab-max)."""
    zonas = {}
    for pose in medias:
        sp = G["poses"][pose]["sprite"]
        zonas[pose] = RP.leer_zona(A["render"], sp, G["celda"])
    por_dir = {}
    for pose in medias:
        por_dir.setdefault(G["poses"][pose]["sprite"]["dir"], []).append(pose)
    delta = {}
    for d, poses in por_dir.items():
        nz = max(int(zonas[p].max()) for p in poses) + 1
        for z in range(nz):
            est = {}
            for p in poses:
                m = ops[p] & (zonas[p] == z)
                if m.sum() >= 20:
                    est[p] = (medias[p][m].mean(0), int(m.sum()))
            if len(est) < 2:
                continue
            obj = np.mean([v[0] for v in est.values()], axis=0)
            for p, (mu, n) in est.items():
                dd = np.clip((obj - mu) * args.estabilizar, -args.estab_max, args.estab_max)
                delta.setdefault(p, {})[z] = dd
    return delta, zonas


# ---------------------------------------------------------------- CLI
def construir_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--paleta", help="paleta comun (.txt, un hex por linea); si no se da se construye y se escribe en --paleta-salida")
    ap.add_argument("--paleta-salida")
    ap.add_argument("--solo-paleta", action="store_true")
    ap.add_argument("--sprites-raiz", help="carpeta de salida: <dir>/<accion>/<pose>_qp.png")
    ap.add_argument("--acciones", help="solo estas acciones (coma); defecto todas")
    ap.add_argument("--informe", help="json con estadisticas de la corrida")
    g = ap.add_argument_group("paleta")
    g.add_argument("--colores", type=int, default=28, help="centros k-means (defecto 28)")
    g.add_argument("--max-colores", type=int, default=32, help="tope con los acentos de la guia (defecto 32)")
    g.add_argument("--peso-paleta", type=float, default=0.5, help="peso de cada color = count**p (0.5: los colores raros no los traga el pelaje)")
    g.add_argument("--sep-paleta", type=float, default=0.025, help="centros a menos de esta distancia OKLab se funden")
    g.add_argument("--sin-acentos", dest="acentos", action="store_false")
    g.add_argument("--radio-acento", type=float, default=0.06)
    g.add_argument("--min-acento", type=float, default=0.002, help="fraccion de pixeles de figura que debe haber cerca del acento para anadirlo")
    g.add_argument("--sep-acento", type=float, default=0.05, help="el acento se anade si ningun color de la paleta esta a menos de esto")
    r = ap.add_argument_group("reduccion y limpieza")
    r.add_argument("--blanco", type=int, default=232)
    r.add_argument("--margen", type=int, default=8, help="dilatacion de la silueta de la guia (px de imagen)")
    r.add_argument("--cobertura", type=float, default=0.5, help="un pixel es opaco si el dibujo cubre mas de esta fraccion del bloque")
    r.add_argument("--nitidez", type=float, default=0.3, help="0-1: devuelve a L el contraste que el promedio por area quita (0.3 recupera ~95 %%)")
    r.add_argument("--isla", type=int, default=3)
    r.add_argument("--huerfanos", type=int, default=1)
    r.add_argument("--racimo", type=int, default=3, help="racimos de menos de N px parecidos a su vecino se absorben (<= 1: no)")
    r.add_argument("--umbral-racimo", type=float, default=0.07, help="distancia OKLab bajo la cual un racimo pequeno es ruido y no detalle")
    r.add_argument("--contorno", choices=["vecino", "falta", "unico"], default="falta")
    r.add_argument("--oscurecer", type=float, default=0.45)
    r.add_argument("--sin-contorno", action="store_true")
    r.add_argument("--estabilizar", type=float, default=0.7, help="0 = no (defecto 0.7); 0-1: fraccion del desvio de la media de cada zona 3D respecto a la media de su direccion que se corrige")
    r.add_argument("--estab-max", type=float, default=0.04, help="desplazamiento maximo OKLab por zona del estabilizador")
    return ap


def paleta_de(L, args, poses):
    if args.paleta and os.path.exists(args.paleta):
        return C.cargar_paleta(args.paleta), None
    t0 = time.time()
    muestras = []
    for nom, A, G, pose in poses:
        g, rgb, bg = cargar_pose(A, G, pose, args)
        muestras.append(muestrear(rgb, bg))
    pal, info = construir_paleta(muestras, args)
    info["segundos"] = round(time.time() - t0, 1)
    ruta = args.paleta_salida or args.paleta
    if ruta:
        os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
        with open(ruta, "w") as f:
            f.write("\n".join(C.rgb_a_hex(c) for c in pal) + "\n")
    print("paleta: %d colores (%d k-means + %d acentos) desde %d imagenes en %.0fs" % (len(pal), info["colores_kmeans"], len(info["acentos"]), len(muestras), info["segundos"]), flush=True)
    return pal, info


def main():
    args = construir_parser().parse_args()
    L = LY.cargar(args.layout)
    acciones = set(args.acciones.split(",")) if args.acciones else None
    pal_rgb, info_pal = paleta_de(L, args, poses_de(L))   # la paleta es de TODO el personaje, aunque se procesen pocas acciones
    pal_lab = C.srgb_a_oklab(pal_rgb)
    if args.solo_paleta:
        return
    if not args.sprites_raiz:
        raise SystemExit("falta --sprites-raiz")
    informe = {"paleta": [C.rgb_a_hex(c) for c in pal_rgb], "info_paleta": info_pal, "acciones": {}}
    for nom, A in L["acciones"].items():
        if acciones and nom not in acciones:
            continue
        t0 = time.time()
        G = json.load(open(os.path.join(A["guias"], "guias.json")))
        poses = [LY.nombre_pose(nom, d, k) for d in A["direcciones"] for k in range(A["frames"])]
        crudo = {}
        for p in poses:
            g, rgb, bg = cargar_pose(A, G, p, args)
            crudo[p] = (g, procesar(rgb, bg, g, pal_lab, args))
        medias = {p: v[1][0] for p, v in crudo.items()}
        ops = {p: v[1][1] for p, v in crudo.items()}
        delta = {}
        zonas = {}
        if args.estabilizar > 0:
            delta, zonas = desplazamientos_zona(A, G, medias, ops, args)
        for p in poses:
            media, op = medias[p], ops[p]
            if p in delta:
                media = media.copy()
                for z, dd in delta[p].items():
                    m = op & (zonas[p] == z)
                    media[m] = media[m] + dd.astype(np.float32)
            out = limpiar_y_contornear(cuantizar_media(media, op, pal_lab), pal_lab, args)
            C.escribir_png(os.path.join(args.sprites_raiz, nom, p + "_qp.png"), a_rgba(out, pal_rgb))
        informe["acciones"][nom] = {"poses": len(poses), "segundos": round(time.time() - t0, 1)}
        print("%s: %d poses en %.0fs" % (nom, len(poses), time.time() - t0), flush=True)
    if args.informe:
        json.dump(informe, open(args.informe, "w"), indent=1)


if __name__ == "__main__":
    main()
