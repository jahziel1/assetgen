"""Guias para redibujar poses con IA (ControlNet): render de poses clave a alta resolucion con la MISMA camara que los sprites.

Uso (Blender 5.x):
  Blender -b -P render_guias.py -- --entrada sec.blend --meta meta.json --salida carpeta
         --poses reposo_se=reposo:0:se,caminar_se_a=caminar:0:se,... [--k 5.5] [--res 1024]

`meta.json` es el de render_sprites.py de los sprites actuales (debe llevar `pivote_mundo`: corre `render_sprites.py --solo-medir`
con los mismos argumentos si es un meta antiguo). Cada pose es NOMBRE=ACCION:FRAME:DIRECCION (FRAME = frame de escena del .blend, uno de
`lista_frames` de la accion). La guia es una ventana cuadrada de `res` px que equivale a res/k px de sprite, centrada en la silueta de la pose
(origen entero en px de sprite): asi un pixel de sprite = k x k px de la guia y el posproceso puede volver exactamente a la rejilla del sprite.

Salida por pose, en <salida>:
  <pose>_color.png   render a color sobre blanco liso (RGB)
  <pose>_bordes.png  lineas blancas finas sobre negro (silueta + saltos de profundidad + bordes del color; sin ruido de textura)
  <pose>_prof.png    profundidad: cerca = blanco, lejos = gris oscuro, fondo negro
  guias.json         por pose: origen de la ventana, k, bbox, y el cuadro del sprite actual equivalente (accion, direccion, indice)

Bordes: ver `bordes_de()` (umbrales en la cabecera; ajustables con --umbral-color y --umbral-prof).
"""
import argparse
import json
import math
import os
import sys
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Euler, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C
import render_sprites as RS

VEC8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ---------------------------------------------------------------- procesado de imagen (solo numpy)
def desplazar(a, dy, dx, relleno=0):
    """b[y,x] = a[y+dy, x+dx] (fuera = relleno)."""
    h, w = a.shape[:2]
    b = np.full_like(a, relleno)
    ys, ye = max(0, -dy), min(h, h - dy)
    xs, xe = max(0, -dx), min(w, w - dx)
    b[ys:ye, xs:xe] = a[ys + dy:ye + dy, xs + dx:xe + dx]
    return b


def gauss(a, sigma):
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = np.zeros_like(a, dtype=np.float32)
    for i, kv in enumerate(k):
        out += kv * np.pad(a, ((r, r), (0, 0)) + ((0, 0),) * (a.ndim - 2), mode="edge")[i:i + a.shape[0]]
    o2 = np.zeros_like(out)
    for i, kv in enumerate(k):
        o2 += kv * np.pad(out, ((0, 0), (r, r)) + ((0, 0),) * (a.ndim - 2), mode="edge")[:, i:i + a.shape[1]]
    return o2


def sobel(a):
    """Gradiente (gx, gy) de un canal; normalizado: cambio por pixel en una rampa lineal."""
    p = lambda dy, dx: desplazar(a, dy, dx)
    gx = (p(-1, 1) + 2 * p(0, 1) + p(1, 1) - p(-1, -1) - 2 * p(0, -1) - p(1, -1)) / 8.0
    gy = (p(1, -1) + 2 * p(1, 0) + p(1, 1) - p(-1, -1) - 2 * p(-1, 0) - p(-1, 1)) / 8.0
    return gx, gy


def erosionar(m, n=1):
    for _ in range(n):
        o = m.copy()
        for dy, dx in VEC8:
            o &= desplazar(m, dy, dx, False)
        m = o
    return m


def dilatar(m, n=1):
    for _ in range(n):
        o = m.copy()
        for dy, dx in VEC8:
            o |= desplazar(m, dy, dx, False)
        m = o
    return m


def adelgazar_nms(mag, gx, gy):
    """Supresion de no maximos a lo largo de la direccion del gradiente (4 sectores): deja lineas de 1 px."""
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    sec = np.zeros(mag.shape, np.int8)
    sec[(ang >= 22.5) & (ang < 67.5)] = 1
    sec[(ang >= 67.5) & (ang < 112.5)] = 2
    sec[(ang >= 112.5) & (ang < 157.5)] = 3
    # sector 0: gradiente horizontal -> vecinos (0,+-1); 1: diagonal \ ; 2: vertical; 3: diagonal /
    par = {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1)}
    keep = np.zeros(mag.shape, bool)
    for s, (dy, dx) in par.items():
        a, b = desplazar(mag, dy, dx), desplazar(mag, -dy, -dx)
        keep |= (sec == s) & (mag >= a) & (mag >= b)
    return keep


def histeresis(mag, lo, hi):
    fuerte = mag >= hi
    debil = mag >= lo
    m = fuerte.copy()
    for _ in range(80):
        n = dilatar(m) & debil
        n |= m
        if (n == m).all():
            break
        m = n
    return m


def quitar_pequenos(m, minimo):
    """Elimina componentes 8-conexas de menos de `minimo` px."""
    h, w = m.shape
    visto = np.zeros_like(m)
    out = m.copy()
    for y0, x0 in zip(*np.nonzero(m)):
        if visto[y0, x0]:
            continue
        comp, pila = [], [(y0, x0)]
        visto[y0, x0] = True
        while pila:
            y, x = pila.pop()
            comp.append((y, x))
            for dy, dx in VEC8:
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and m[yy, xx] and not visto[yy, xx]:
                    visto[yy, xx] = True
                    pila.append((yy, xx))
        if len(comp) < minimo:
            for y, x in comp:
                out[y, x] = False
    return out


def bordes_de(rgb, op, prof, umbral_color=0.04, umbral_prof=0.02, sigma=1.6, grosor=2, minimo=14):
    """rgb (H,W,3) 0..1 del render; op (H,W) bool; prof (H,W) profundidad en unidades de mundo (solo valida donde op).
    Devuelve bool (H,W): silueta + saltos de profundidad + bordes de color (canny: gradiente suavizado, NMS, histeresis)."""
    interior = erosionar(op, 3)  # el borde de la silueta no cuenta para el color (ya va por la silueta)
    # rellena el fondo con el color de objeto mas cercano para no crear gradiente ficticio (se enmascara de todos modos)
    suave = gauss(rgb * op[..., None], sigma)
    w = gauss(op.astype(np.float32), sigma)
    suave = suave / np.maximum(w[..., None], 1e-3)
    gm = np.zeros(op.shape, np.float32)
    gxs, gys = [], []
    for c in range(3):
        gx, gy = sobel(suave[..., c])
        gxs.append(gx)
        gys.append(gy)
        gm += gx * gx + gy * gy
    mag = np.sqrt(gm)
    gxt = sum(g * np.abs(g) for g in gxs)  # direccion dominante (signo cualquiera)
    gyt = sum(g * np.abs(g) for g in gys)
    mag = mag * interior
    nms = adelgazar_nms(mag, gxt, gyt)
    col = histeresis(np.where(nms, mag, 0), umbral_color * 0.45, umbral_color) & nms
    col = dilatar(col) & interior  # reconecta huecos de 1 px del NMS antes de filtrar componentes
    col = quitar_pequenos(col, minimo)
    # silueta (borde interior de la mascara)
    sil = op & ~erosionar(op, 1)
    # saltos de profundidad: pixel mas cercano del salto
    d = np.where(op, prof, prof[op].max() + 1.0).astype(np.float32)
    salto = np.zeros(op.shape, bool)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        salto |= (desplazar(d, dy, dx, d.max()) - d) > umbral_prof
    salto &= op
    salto = quitar_pequenos(salto | sil, minimo)
    e = col | salto | sil
    for _ in range(grosor - 1):  # 2 px: OR con derecha / abajo / diagonal
        e = e | desplazar(e, 0, -1, False) | desplazar(e, -1, 0, False) | desplazar(e, -1, -1, False)
    return e


def prof_visual(op, prof, lejos=70):
    """cerca = 255, lejos = `lejos`, fondo 0."""
    v = np.zeros(op.shape, np.uint8)
    dp = prof[op]
    lo, hi = float(dp.min()), float(dp.max())
    t = (prof - lo) / max(hi - lo, 1e-6)
    v[op] = np.clip(255 - t[op] * (255 - lejos), 0, 255).astype(np.uint8)
    return v


# ---------------------------------------------------------------- escena
def fijar_camara(cam, res, px_por_unidad, pivote_px):
    """Camara ortografica res=(w,h) px, `px_por_unidad` px por unidad de mundo, el punto que mira (pivote) en pivote_px=(x, y desde arriba)."""
    rx, ry = res
    lado = max(rx, ry)
    cam.data.ortho_scale = lado / px_por_unidad
    cam.data.shift_x = -(pivote_px[0] - rx / 2) / lado
    cam.data.shift_y = -((ry - pivote_px[1]) - ry / 2) / lado
    bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y = rx, ry


def render_a(ruta):
    bpy.context.scene.render.filepath = ruta
    bpy.ops.render.render(write_still=True)
    return C.leer_png(ruta)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--poses", required=True)
    ap.add_argument("--k", type=float, default=5.5, help="px de guia por px de sprite (defecto 5.5)")
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--umbral-color", type=float, default=0.04)
    ap.add_argument("--umbral-prof", type=float, default=0.02, help="salto de profundidad (unidades de mundo)")
    ap.add_argument("--grosor", type=int, default=2)
    ap.add_argument("--luz", default="30,35")
    ap.add_argument("--fuerza", type=float, default=3.0)
    ap.add_argument("--relleno", default="-70,15,0.45")
    ap.add_argument("--banda-min", type=float, default=0.62)
    args = C.args_tras_guiones(ap)
    args.luz = [float(x) for x in args.luz.split(",")]
    args.relleno = [float(x) for x in args.relleno.split(",")]
    meta = json.load(open(args.meta))
    if "pivote_mundo" not in meta:
        raise SystemExit("el meta no trae pivote_mundo: corre render_sprites.py --solo-medir con los mismos argumentos")
    esc = meta["px_por_unidad"]
    W, H = meta["celda"]
    pivx, pivy = meta["pivote"]
    P = Vector(meta["pivote_mundo"])
    zmin, zr = meta["profundidad"]["zmin"], meta["profundidad"]["zr"]
    rots = {d: math.radians(45 + 45 * i) for i, d in enumerate(C.DIRECCIONES)}
    poses = []
    for it in args.poses.split(","):
        n, _, v = it.partition("=")
        a, f, d = v.split(":")
        poses.append((n, a, int(f), d))
    os.makedirs(args.salida, exist_ok=True)
    tmp = os.path.join(args.salida, "_tmp")
    os.makedirs(tmp, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=args.entrada)
    sc, cam = RS.preparar_escena(args)
    mallas = RS.objetos_malla()
    fx = RS.objetos_fx()
    arm = RS.armature_principal()
    acts = {RS.limpio(a.name): a for a in bpy.data.actions if not a.name.startswith("fx_")}
    R = np.array(RS.ROT_CAM.to_matrix())
    cam.location = Vector(P + Vector(R @ np.array([0, 0, 1.0])) * 50)
    piv = bpy.data.objects.new("pivote_pix", None)
    sc.collection.objects.link(piv)
    piv.location = P
    bpy.context.view_layer.update()
    for o in bpy.data.objects:
        if o.parent is None and o.type not in ("CAMERA", "LIGHT") and o is not piv:
            mw = o.matrix_world.copy()
            o.parent = piv
            o.matrix_parent_inverse = piv.matrix_world.inverted()
            o.matrix_world = mw
    originales = {o: o.data.materials[0] for o in mallas if o.data.materials}
    mat_prof = RS.material_datos_prof(zmin, zr)
    S = args.res / args.k  # lado de la ventana en px de sprite
    info = {}

    def poner_pose(a, f, d):
        act = acts[a]
        RS.asignar_accion(arm, act)
        RS.visibles_en(act.name, mallas, fx)
        sc.frame_set(f)
        piv.rotation_euler = (0, 0, rots[d])
        bpy.context.view_layer.update()

    def usar(mat):
        for o, m0 in originales.items():
            o.data.materials[0] = m0 if mat is None else mat
        sc.view_settings.view_transform = "Standard" if mat is None else "Raw"

    for n, a, f, d in poses:
        # 1) cuadro del sprite (escala 1) -> bbox de la silueta -> origen entero de la ventana
        usar(None)
        poner_pose(a, f, d)
        fijar_camara(cam, (W, H), esc, (pivx, pivy))
        im = render_a(os.path.join(tmp, n + "_spr.png"))
        ys, xs = np.nonzero(im[..., 3] > 127)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        ox = int(round((x0 + x1) / 2 - S / 2))
        oy = int(round((y0 + y1) / 2 - S / 2))
        # 2) guia a res x res: el pivote cae en ((pivx-ox)*k, (pivy-oy)*k)
        gp = ((pivx - ox) * args.k, (pivy - oy) * args.k)
        fijar_camara(cam, (args.res, args.res), esc * args.k, gp)
        col = render_a(os.path.join(tmp, n + "_col.png"))
        usar(mat_prof)
        for o in fx:
            o.hide_render = True
        pr = render_a(os.path.join(tmp, n + "_prof.png"))
        op = col[..., 3] > 127
        rgb = col[..., :3].astype(np.float32) / 255.0
        zc = zmin + (pr[..., 0].astype(np.float32) + pr[..., 1].astype(np.float32) / 255.0) / 255.0 * zr
        e = bordes_de(rgb, op, zc, args.umbral_color, args.umbral_prof, grosor=args.grosor)
        blanco = np.where(op[..., None], col[..., :3], 255).astype(np.uint8)
        C.escribir_png(os.path.join(args.salida, n + "_color.png"), blanco)
        C.escribir_png(os.path.join(args.salida, n + "_bordes.png"), np.repeat((e * 255).astype(np.uint8)[..., None], 3, 2))
        C.escribir_png(os.path.join(args.salida, n + "_prof.png"), np.repeat(prof_visual(op, zc)[..., None], 3, 2))
        gy0, gy1 = np.nonzero(op.any(1))[0][[0, -1]]
        gx0, gx1 = np.nonzero(op.any(0))[0][[0, -1]]
        idx = meta["acciones"][a]["lista_frames"].index(f)
        info[n] = {"accion": a, "frame": f, "dir": d, "sprite": {"accion": a, "dir": d, "frame_idx": idx},
                   "k": args.k, "res": args.res, "ventana_origen": [ox, oy], "ventana_lado_sprite": S,
                   "bbox_sprite": [x0, y0, x1, y1], "bbox_guia": [int(gx0), int(gy0), int(gx1) + 1, int(gy1) + 1],
                   "ocupa_alto": round(float(gy1 - gy0 + 1) / args.res, 3), "ocupa_ancho": round(float(gx1 - gx0 + 1) / args.res, 3)}
        print(n, info[n])
    json.dump({"celda": [W, H], "pivote": [pivx, pivy], "px_por_unidad": esc, "k": args.k, "res": args.res, "poses": info},
              open(os.path.join(args.salida, "guias.json"), "w"), indent=1)
    for fn in os.listdir(tmp):
        os.remove(os.path.join(tmp, fn))
    os.rmdir(tmp)


if __name__ == "__main__":
    main()
