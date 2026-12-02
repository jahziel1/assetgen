"""Frames PNG (de render_sprites.py) -> sprite sheets pixel art con paleta global unica.

Uso (con el python de Blender, que trae numpy; tambien vale cualquier python con numpy):
  Blender -b -P postproceso_sprites.py -- --entrada <out_render> --salida <out_sheets> [opciones]
  .../5.3/python/bin/python3.13 postproceso_sprites.py --entrada <out_render> --salida <out_sheets>

Pasos: alfa binario -> cuantizacion a UNA paleta global (la misma para todos los frames; --paleta o k-means en OKLab sobre
todos los frames juntos) -> quitar pixeles huerfanos (islas de alfa < --isla px, agujeros de 1 px, pixeles de color aislado)
-> contorno de 1 px por fuera de la silueta (version oscura del color vecino, o --color-contorno fijo) -> una hoja por accion
(filas = direcciones en el orden de meta.json, columnas = frames) + sheets.json + paleta.png.

Argumentos:
  --entrada DIR            carpeta de render_sprites.py (con meta.json y frames/) (obligatorio)
  --salida DIR             carpeta de salida (obligatorio)
  --colores K              colores de la paleta global k-means (defecto 24), sin contar los del contorno
  --paleta RUTA|hex,hex..  paleta fija en vez de k-means (PNG, archivo con hex o lista)
  --contorno-n M           colores oscuros distintos del contorno automatico (defecto 4)
  --color-contorno HEX     contorno de un color fijo (por ejemplo 1a1020); 'auto' = version oscura del vecino (defecto)
  --sin-contorno           no dibujar contorno
  --contorno-8             contorno 8-conexo (esquinas incluidas; defecto 4-conexo)
  --isla N                 islas de alfa de menos de N px se eliminan (defecto 3)
  --huerfanos N            pasadas de limpieza de pixeles de color aislado (defecto 1)
  --oscurecer F            factor de luminosidad (OKLab L) del contorno automatico (defecto 0.45)
  --igualar-a IMG...       conceptos en pixel art (PNG, sin fondo = blanco): antes de mapear a la paleta se IGUALA el
                           histograma de luminancia (OKLab L) de los pixeles del sprite al de los pixeles del concepto
                           (misma mascara que extraer_paleta.py; los pixeles de contorno del concepto no cuentan), y despues
                           se asigna el color de paleta mas cercano. El sprite usa el mismo rango tonal que el concepto.
  --descartar-oscuros F    fraccion de los pixeles mas oscuros del concepto que no cuenta al igualar (defecto 0.15)
  --color-contorno paleta  el color MAS OSCURO de la paleta, solo en el borde exterior (sale del mapeo del interior).
                           Es el defecto cuando se da --paleta; sin ella, `auto`.

Estilo `dibujado` (--estilo dibujado; requiere render_sprites.py --pases y simplificar.py --zonas K): en vez de cuantizar el color
renderizado, COMPONE el sprite como dibujo 2D desde los pases de datos (ver dibujado.py): color = rampa[zona][banda de luz] con
sombra frio / luz calido de la paleta, lineas interiores de 1 px (cambio de zona, salto de profundidad, giro de normal),
contorno exterior local y limpieza. El efecto (fuego) se lee del pase de color como siempre. `--estilo render` (defecto) es el
modo anterior (cuantizar el color renderizado). Opciones del modo dibujado:
  --lin-prof PX            salto de profundidad (en px equivalentes) que marca linea (defecto 6)
  --lin-normal GRADOS      giro de la normal entre pixeles vecinos que marca linea (defecto 70; la normal se suaviza antes entre pixeles de la misma zona)
  --sin-lineas             sin lineas interiores
  --brillo                 brillo de 1 px en los bordes convexos arriba/izquierda (banda base -> luz)
  --sin-negro-abajo        el contorno por debajo de la silueta tambien es local (defecto: color mas oscuro de la paleta)
  Con --igualar-a el color base de cada zona se elige tras igualar la luminosidad de las zonas al concepto.
  Si el render tiene `duracion` por frame (--poses-clave) se pasa a sheets.json.

Colores fijos por zona (--colores-zona): {zona: "#hex"} (JSON en linea o ruta a un .json). La clave es el id de zona (`assetgen sprites
zonas` las lista), el `nombre` de una zona del equipo ("escudo.borde"), una region ("cabeza", "brazo"...) o el nombre de un prop ("escudo" =
todas sus zonas). La zona pasa a tener ESE color base: sus tonos de sombra / luz / oscuro se generan (dibujado.rampa_forzada) y se AÑADEN a la
paleta (no entran en el k-means, asi no se mezclan al cuantizar con el resto); la paleta final = --colores + hasta 4 por color fijo distinto. Las zonas del equipo (`region: equipo:<nombre>`) llevan siempre su color de material como color fijo.

Capas de equipo (render_sprites.py, meta.json `capas`): ademas de las hojas del cuerpo se escribe una hoja por capa en <salida>/capa_<NOMBRE>/
(mismos nombres de accion, mismas filas/columnas, `sheets.json` propio; el principal las declara en `capas`). Las capas usan la MISMA paleta
y las mismas tablas de zonas que el cuerpo. CONTORNO: cada capa se compone como imagen propia (sus lineas interiores y su contorno de 1 px
exterior los calcula dibujado.componer solo con los pixeles de esa capa) y la capa se apila ENCIMA del cuerpo: el contorno del prop cubre el
borde del cuerpo donde se tocan (una sola linea, sin doble contorno) y el contorno del cuerpo queda tapado por el prop donde se solapan. Donde el
cuerpo tapa al prop (holdout) el contorno del prop se dibuja sobre el borde del cuerpo, que sigue teniendo el suyo debajo: una linea. Efectos
(fuego) solo en el cuerpo.

Efectos (fuego de efecto_fuego.py): los pixeles con los colores clave de meta.json `fx_colores` (nucleo/medio/borde) se
cambian por colores de la paleta elegidos por rol (el mas claro calido, naranja, rojo), sin pasar por la igualacion; el
contorno de esos pixeles (si no tocan al personaje) usa el color del rol `borde`.
"""
import json
import os
import sys
import time
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse

import _comun as C
import dibujado as D

from dibujado import VEC4, VEC8, moda, quitar_islas, vecinos  # utilidades de rejilla compartidas


def limpiar(idx, args):
    idx = idx.copy()
    if args.isla > 1:
        idx = quitar_islas(idx, args.isla)
    # agujeros de 1 px (transparente con 4 vecinos opacos) y color aislado
    for _ in range(max(args.huerfanos, 0)):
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


def contorno(idx, oscuro_de, base_n, vec, fijo):
    """Dibuja contorno de 1 px en los pixeles transparentes junto a la silueta.
    oscuro_de[i] = indice (>= base_n) del color oscuro asociado al color i; fijo = indice unico o None."""
    nb = vecinos(idx, vec)
    borde = (idx < 0) & (nb >= 0).any(0)
    out = idx.copy()
    if fijo is not None:
        out[borde] = fijo
        return out
    ys, xs, val, _ = moda(nb, borde)
    out[ys, xs] = oscuro_de[val]
    return out


def resolver_forzados(spec, zonas):
    """{clave: hex} -> {id de zona: hex}. Clave = id | nombre de zona | region | nombre de prop (equipo). Falla en voz alta si no coincide."""
    out = {}
    for k, hx in (spec or {}).items():
        ids = []
        for z in zonas:
            if str(z["id"]) == str(k) or z.get("nombre") == k or z.get("region") == k or z.get("region") == "equipo:" + str(k):
                ids.append(z["id"])
        if not ids:
            raise SystemExit("--colores-zona: '%s' no coincide con ninguna zona. Disponibles: %s" % (
                k, ", ".join("%d(%s%s)" % (z["id"], z.get("region", "?"), "/" + z["nombre"] if z.get("nombre") else "") for z in zonas)))
        for i in ids:
            out[i] = hx
    return out


def estilo_dibujado(args, meta, frames, claves, pal_rgb, pal_lab, idx_osc, rol_pal, es_fx, rol_u, unicos, t0, claves_capa=None, forzados=None):
    """Modo --estilo dibujado: devuelve (paleta_np, paleta_u8, sheets_idx, K, sheets_capas). `claves_capa` = [(capa, acc, dir, i)] (pases
    zn_<capa>/prof_<capa>); `sheets_capas` = {capa: {(acc, dir, i): idx}}. `forzados` = {id de zona: hex} (ver --colores-zona). Ver dibujado.py."""
    if "pases" not in meta or not meta.get("zonas"):
        raise SystemExit("--estilo dibujado necesita render_sprites.py --pases y una malla con zonas (simplificar.py --zonas K)")
    mp = meta["profundidad"]
    zlab = C.srgb_a_oklab(np.array([C.hex_a_rgb(z["color"]) for z in meta["zonas"]]))
    forzados = forzados or {}
    for z, hx in forzados.items():
        zlab[z] = C.srgb_a_oklab(np.array([C.hex_a_rgb(hx)]))[0]
    datos, cuentas = {}, np.zeros(len(zlab))
    claves_capa = claves_capa or []
    for k in [(None,) + c for c in claves] + [tuple(c) for c in claves_capa]:
        capa, acc, d, i = k
        nom = "%s_%s_%03d.png" % (acc, d, i)
        carp = {x: meta["pases"][x] + ("_" + capa if capa else "") for x in ("zn", "prof")}
        zn = C.leer_png(os.path.join(args.entrada, carp["zn"], nom))
        pr = C.leer_png(os.path.join(args.entrada, carp["prof"], nom))
        datos[k] = D.decodificar(zn, pr, mp)
        zona, _b, _n, _d, op = datos[k]
        cuentas += np.bincount(np.minimum(zona[op], len(zlab) - 1), minlength=len(zlab))[:len(zlab)]
    if forzados:   # rampa propia de cada zona fija: sus 4 tonos se añaden a la paleta (fuera del k-means)
        extra, ramp_f = [], {}
        for z in sorted(forzados):
            tonos = D.rampa_forzada(zlab[z])
            idx_t = []
            for lab in tonos:
                rgb = np.round(np.clip(C.oklab_a_srgb(lab[None]), 0, 1)[0] * 255) / 255
                hit = [j for j, e in enumerate(list(pal_rgb) + extra) if np.abs(np.asarray(e) - rgb).max() < 1e-6]
                if hit:
                    idx_t.append(hit[0])
                else:
                    extra.append(rgb)
                    idx_t.append(len(pal_rgb) + len(extra) - 1)
            ramp_f[z] = idx_t
        pal_rgb = np.concatenate([np.asarray(pal_rgb), np.array(extra)]) if extra else np.asarray(pal_rgb)
        pal_lab = C.srgb_a_oklab(pal_rgb)
        print("colores fijos: %d zona(s), +%d colores en la paleta (%d en total)" % (len(forzados), len(extra), len(pal_rgb)))
    conc = None
    if args.igualar_a:
        pc = C.srgb_a_oklab(C.pixeles_concepto(args.igualar_a))
        conc = pc[C.asignar(pc, pal_lab) != idx_osc]
    tab = D.tablas_zonas(zlab, np.maximum(cuentas, 1), pal_lab, idx_osc, conc, args.descartar_oscuros)
    if forzados:
        for z, (s_, b_, l_, o_) in ramp_f.items():
            tab["sombra"][z], tab["base"][z], tab["luz"][z], tab["osc"][z] = s_, b_, l_, o_
    base_l = pal_lab[tab["base"], 0]
    for z in range(len(zlab)):
        print("zona %d (%s, %d px): sombra %s base %s luz %s linea %s" % (
            z, meta["zonas"][z]["color"], cuentas[z], *[C.rgb_a_hex(pal_rgb[tab[n][z]]) for n in ("sombra", "base", "luz", "osc")]))
    sheets_capas = {}
    for k in claves_capa:        # capas: misma paleta y tablas de zonas; cada una con su contorno (ver docstring del modulo)
        zona, banda, nrm, dp, op = datos[tuple(k)]
        idx, _op2 = D.componer(zona, banda, nrm, dp, op, tab, base_l, idx_osc, mp, args)
        sheets_capas.setdefault(k[0], {})[tuple(k[1:])] = idx
    sheets_idx = {}
    for k in claves:
        zona, banda, nrm, dp, op = datos[(None,) + tuple(k)]
        idx, _op2 = D.componer(zona, banda, nrm, dp, op, tab, base_l, idx_osc, mp, args)
        # efecto (fuego): pixeles con colores clave del pase de color; borde de efecto con el rol `borde`
        a = frames[k]
        fxm = np.zeros(op.shape, bool)
        rol = np.full(op.shape, -1, np.int32)
        opc = a[..., 3] > 0
        p = a[opc][:, :3]
        pk = (p[:, 0].astype(np.uint32) << 16) | (p[:, 1].astype(np.uint32) << 8) | p[:, 2]
        ui = np.searchsorted(unicos, pk)
        fxm[opc] = es_fx[ui]
        rol[opc] = rol_u[ui]
        for r in range(3):
            if rol_pal[r] is not None:
                idx[fxm & (rol == r)] = rol_pal[r]
        if rol_pal[2] is not None and fxm.any():
            nb = vecinos(fxm.astype(np.int32), VEC4)
            idx[(idx < 0) & (nb == 1).any(0)] = rol_pal[2]
        sheets_idx[k] = idx
    print("frames compuestos (dibujado) (%.1fs)" % (time.time() - t0))
    paleta_np = np.array(pal_rgb)
    return paleta_np, np.round(paleta_np * 255).astype(np.uint8), sheets_idx, len(pal_rgb), sheets_capas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--colores", type=int, default=24)
    ap.add_argument("--paleta", default=None)
    ap.add_argument("--contorno-n", type=int, default=4)
    ap.add_argument("--color-contorno", default=None)
    ap.add_argument("--igualar-a", nargs="+", default=None)
    ap.add_argument("--descartar-oscuros", type=float, default=0.15,
                    help="fraccion de los pixeles mas oscuros del concepto que no cuenta al igualar (su linea/contorno; el sprite "
                         "no tiene linea interior; defecto 0.15)")
    ap.add_argument("--sin-contorno", action="store_true")
    ap.add_argument("--estilo", choices=["render", "dibujado"], default="render")
    ap.add_argument("--lin-prof", type=float, default=6.0)
    ap.add_argument("--lin-normal", type=float, default=70.0)
    ap.add_argument("--sin-lineas", action="store_true")
    ap.add_argument("--brillo", action="store_true")
    ap.add_argument("--sin-negro-abajo", action="store_true")
    ap.add_argument("--contorno-8", action="store_true")
    ap.add_argument("--isla", type=int, default=3)
    ap.add_argument("--huerfanos", type=int, default=1)
    ap.add_argument("--oscurecer", type=float, default=0.45)
    ap.add_argument("--colores-zona", default=None, help='{"zona": "#hex"} en linea o ruta a un .json (ver docstring)')
    args = C.args_tras_guiones(ap)
    if args.color_contorno is None:
        args.color_contorno = "paleta" if args.paleta else "auto"
    args.contorno_negro_abajo = not args.sin_negro_abajo
    t0 = time.time()
    meta = json.load(open(os.path.join(args.entrada, "meta.json")))
    W, H = meta["celda"]
    dirs = meta["direcciones"]

    # ---- cargar frames (alfa binario)
    frames, claves = {}, []
    for acc, info in meta["acciones"].items():
        for d in dirs:
            for i in range(info["frames"]):
                f = os.path.join(args.entrada, "frames", "%s_%s_%03d.png" % (acc, d, i))
                a = C.leer_png(f)
                a[..., 3] = np.where(a[..., 3] >= 128, 255, 0)
                frames[(acc, d, i)] = a
                claves.append((acc, d, i))
    print("frames cargados:", len(frames), "(%.1fs)" % (time.time() - t0))
    # capas de equipo: sus colores entran en la paleta global (sus frames solo se leen aqui; la composicion sale de los pases de datos)
    claves_capa, color_capa = [], []
    for capa, cinfo in (meta.get("capas") or {}).items():
        if args.estilo != "dibujado":
            raise SystemExit("las capas de equipo necesitan --estilo dibujado")
        for acc, info in meta["acciones"].items():
            for d in dirs:
                for i in range(info["frames"]):
                    a = C.leer_png(os.path.join(args.entrada, cinfo["frames"], "%s_%s_%03d.png" % (acc, d, i)))
                    a[..., 3] = np.where(a[..., 3] >= 128, 255, 0)
                    color_capa.append(a)
                    claves_capa.append((capa, acc, d, i))
    # las zonas del equipo llevan su color de material como color fijo (rampa propia: el k-means del cuerpo casi no las ve); --colores-zona manda
    forzados = {z["id"]: z["color"] for z in (meta.get("zonas") or []) if str(z.get("region", "")).startswith("equipo:")}
    if args.colores_zona:
        spec = json.load(open(args.colores_zona)) if os.path.isfile(args.colores_zona) else json.loads(args.colores_zona)
        forzados.update(resolver_forzados(spec, meta.get("zonas") or []))
    forzados = forzados or None

    # ---- paleta global
    todos = np.concatenate([f[f[..., 3] > 0][:, :3] for f in list(frames.values()) + color_capa])
    packed = (todos[:, 0].astype(np.uint32) << 16) | (todos[:, 1].astype(np.uint32) << 8) | todos[:, 2]
    unicos, cuentas = np.unique(packed, return_counts=True)
    ursgb = np.stack([(unicos >> 16) & 255, (unicos >> 8) & 255, unicos & 255], 1).astype(np.float64) / 255
    ulab = C.srgb_a_oklab(ursgb)
    if args.paleta:
        pal_rgb = C.cargar_paleta(args.paleta)
        cen = C.srgb_a_oklab(pal_rgb)
    else:
        # k-means ponderado por frecuencia: se muestrean colores segun su numero de pixeles (tope por color)
        rep = np.minimum(cuentas, 200).astype(np.float64)
        pts = ulab[np.random.default_rng(1).choice(len(ulab), 60000, p=rep / rep.sum())]
        cen = C.kmeans(pts, args.colores)
        pal_rgb = np.clip(C.oklab_a_srgb(cen), 0, 1)
        pal_rgb = np.round(pal_rgb * 255) / 255
    K = len(pal_rgb)
    pal_lab = C.srgb_a_oklab(pal_rgb)

    # colores clave de efectos -> roles (0 nucleo, 1 medio, 2 borde)
    rol_u = np.full(len(unicos), -1, np.int32)
    for r, nom in enumerate(("nucleo", "medio", "borde")):
        if nom in meta.get("fx_colores", {}):
            d = np.abs(ursgb - np.array(C.hex_a_rgb(meta["fx_colores"][nom]))).max(1)
            rol_u[d <= 12 / 255.0] = r
    es_fx = rol_u >= 0
    # color de paleta de cada rol: el mas cercano (OKLab) a un tono objetivo, sin contar el color de contorno
    # (los tres roles deben ser distintos)
    idx_osc = int(pal_lab[:, 0].argmin())
    rol_pal = [None, None, None]
    if es_fx.any():
        objetivo = np.array([[1.0, 0.88, 0.55], [0.93, 0.42, 0.12], [0.80, 0.14, 0.14]])
        dist = (((pal_lab[None] - C.srgb_a_oklab(objetivo)[:, None]) * np.array([0.5, 1.0, 1.0])) ** 2).sum(2)  # matiz pesa mas que L
        dist[:, idx_osc] = 1e9
        usados = set()
        for r in range(3):
            for i in np.argsort(dist[r]):
                if int(i) not in usados:
                    rol_pal[r] = int(i)
                    usados.add(int(i))
                    break
        print("efectos: nucleo=%s medio=%s borde=%s" % tuple(C.rgb_a_hex(pal_rgb[i]) for i in rol_pal))

    if args.estilo == "dibujado":
        paleta_np, paleta_u8, sheets_idx, K, sheets_capas = estilo_dibujado(
            args, meta, frames, claves, pal_rgb, pal_lab, idx_osc, rol_pal, es_fx, rol_u, unicos, t0, claves_capa, forzados)
        paleta = list(paleta_np)
    else:
        if forzados:
            raise SystemExit("--colores-zona necesita --estilo dibujado")
        sheets_capas = {}
        # igualacion de luminancia al concepto (solo pixeles que no son efecto)
        lab_map = ulab.copy()
        if args.igualar_a:
            pc = C.srgb_a_oklab(C.pixeles_concepto(args.igualar_a))
            pc = pc[C.asignar(pc, pal_lab) != idx_osc]  # el contorno del concepto no cuenta
            Lc = np.sort(pc[:, 0])
            Lc = Lc[int(len(Lc) * args.descartar_oscuros):]
            o = np.argsort(ulab[:, 0], kind="stable")
            w = np.where(es_fx, 0, cuentas)[o].astype(np.float64)
            cdf = (np.cumsum(w) - 0.5 * w) / w.sum()
            nuevoL = np.empty(len(ulab))
            nuevoL[o] = np.interp(cdf, (np.arange(len(Lc)) + 0.5) / len(Lc), Lc)
            lab_map[:, 0] = nuevoL
            print("igualacion: L sprite p5/50/95 = %.2f/%.2f/%.2f -> concepto %.2f/%.2f/%.2f" % (
                *[float(np.interp(q, cdf, ulab[o, 0])) for q in (.05, .5, .95)], *[float(np.quantile(Lc, q)) for q in (.05, .5, .95)]))
        # mapeo al interior: sin el color de contorno si el contorno sale de la paleta
        interior = np.arange(K)
        if args.color_contorno == "paleta" and not args.sin_contorno:
            interior = np.delete(interior, idx_osc)
        lut = interior[C.asignar(lab_map, pal_lab[interior])]  # color unico -> indice de paleta
        for r in range(3):
            if rol_pal[r] is not None:
                lut[rol_u == r] = rol_pal[r]

        # ---- contorno: colores oscuros
        base_n = K
        paleta = [tuple(c) for c in pal_rgb]
        oscuro_de, fijo = None, None
        if not args.sin_contorno:
            if args.color_contorno.lower() == "paleta":
                fijo = idx_osc
            elif args.color_contorno.lower() != "auto":
                paleta.append(tuple(C.hex_a_rgb(args.color_contorno)))
                fijo = K
            else:
                lab = C.srgb_a_oklab(pal_rgb)
                osc = lab.copy()
                osc[:, 0] *= args.oscurecer
                m = max(1, min(args.contorno_n, K))
                cen_osc = C.kmeans(osc, m)
                asg = C.asignar(osc, cen_osc)
                oc = np.round(np.clip(C.oklab_a_srgb(cen_osc), 0, 1) * 255) / 255
                paleta += [tuple(c) for c in oc]
                oscuro_de = (K + asg).astype(np.int32)
        paleta_np = np.array(paleta)
        paleta_u8 = np.round(paleta_np * 255).astype(np.uint8)

        # ---- procesar frames
        vec = VEC8 if args.contorno_8 else VEC4
        sheets_idx = {}
        for k in claves:
            a = frames[k]
            op = a[..., 3] > 0
            idx = np.full(op.shape, -1, np.int32)
            p = a[op][:, :3]
            pk = (p[:, 0].astype(np.uint32) << 16) | (p[:, 1].astype(np.uint32) << 8) | p[:, 2]
            idx[op] = lut[np.searchsorted(unicos, pk)]
            idx = limpiar(idx, args)
            if not args.sin_contorno:
                fx = np.zeros(op.shape, bool)
                fx[op] = es_fx[np.searchsorted(unicos, pk)]
                nbo = vecinos(np.where(idx >= 0, np.where(fx, 1, 0), -1), vec)
                pre = idx
                idx = contorno(idx, oscuro_de, base_n, vec, fijo)
                # contorno de efecto: borde pegado SOLO a pixeles de efecto -> color del rol `borde`
                if rol_pal[2] is not None:
                    solo_fx = (pre < 0) & (idx >= 0) & (nbo == 1).any(0) & ~(nbo == 0).any(0)
                    idx[solo_fx] = rol_pal[2]
            sheets_idx[k] = idx
        print("frames procesados (%.1fs)" % (time.time() - t0))

    # ---- hojas (cuerpo en <salida>/ y cada capa en <salida>/capa_<NOMBRE>/)
    sheets = escribir_hojas(args.salida, meta, sheets_idx, paleta_np, paleta_u8, K)
    if sheets_capas:
        sheets["capas"] = []
        # capas_solo: el cuerpo esta dividido en regiones; la hoja principal es solo el personaje completo de referencia (no se apila con las capas)
        sheets["capas_solo"] = any(c in ("cabeza", "torso", "brazos", "piernas") for c in sheets_capas)
        for capa, sidx in sorted(sheets_capas.items(), key=lambda kv: meta["capas"][kv[0]].get("orden", 0)):
            orden = meta["capas"][capa].get("orden", 0)
            carp = "capa_" + capa
            sc_ = escribir_hojas(os.path.join(args.salida, carp), meta, sidx, paleta_np, paleta_u8, K)
            sc_["capa"] = capa
            json.dump(sc_, open(os.path.join(args.salida, carp, "sheets.json"), "w"), indent=1)
            sheets["capas"].append({"nombre": capa, "carpeta": carp, "orden": orden})
        json.dump(sheets, open(os.path.join(args.salida, "sheets.json"), "w"), indent=1)
    print("hojas:", list(sheets["acciones"]), "capas:", [c["nombre"] for c in sheets.get("capas", [])], "paleta", len(paleta_np), "colores (%.1fs)" % (time.time() - t0))


def escribir_hojas(salida, meta, sheets_idx, paleta_np, paleta_u8, K):
    """Una hoja PNG por accion (filas = direcciones, columnas = frames) + paleta.png + sheets.json en `salida`. Devuelve el dict de sheets.json."""
    W, H = meta["celda"]
    dirs = meta["direcciones"]
    os.makedirs(salida, exist_ok=True)
    info_out = {}
    for acc, info in meta["acciones"].items():
        n = info["frames"]
        hoja = np.full((len(dirs) * H, n * W), -1, np.int32)
        for r, d in enumerate(dirs):
            for i in range(n):
                hoja[r * H:(r + 1) * H, i * W:(i + 1) * W] = sheets_idx[(acc, d, i)]
        rgba = np.zeros(hoja.shape + (4,), np.uint8)
        m = hoja >= 0
        rgba[m, :3] = paleta_u8[hoja[m]]
        rgba[m, 3] = 255
        nom = acc + ".png"
        C.escribir_png(os.path.join(salida, nom), rgba)
        info_out[acc] = {"archivo": nom, "frames": n, "ancho": n * W, "alto": len(dirs) * H,
                         "filas": {d: r for r, d in enumerate(dirs)}, "loop": info.get("loop", True),
                         "loop_cerrado": info.get("loop_cerrado", False),
                         **({"duracion": info["duracion"]} if info.get("duracion") else {})}
    C.escribir_png(os.path.join(salida, "paleta.png"), paleta_u8[None, :, :])
    sheets = {"celda": [W, H], "pivote": meta["pivote"], "sombra": meta.get("sombra"), "fps": meta["fps"], "direcciones": dirs, "acciones": info_out,
              "paleta": [C.rgb_a_hex(c) for c in paleta_np], "colores_base": K}
    json.dump(sheets, open(os.path.join(salida, "sheets.json"), "w"), indent=1)
    return sheets

if __name__ == "__main__":
    main()
