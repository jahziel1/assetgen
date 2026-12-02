"""GLB -> .blend simplificado y listo para pixelar (malla de ~10-30k caras, color por vertice cuantizado, toon plano).

Uso (Blender 5.x, en segundo plano):
  Blender -b -P simplificar.py -- --entrada modelo.glb --salida modelo_pix.blend [opciones]

Que hace:
  1. Importa el GLB (ignora las mallas usadas solo como forma de hueso, p.ej. 'Icosphere' de los rigs).
  2. Reduce cada malla a ~--caras triangulos con Decimate (collapse), Voxel Remesh y un hibrido (voxel fino + decimate), mide cual conserva mejor
     las partes finas (alas, patas) y da normales mas limpias, y se queda con el mejor (--metodo auto) o el pedido.
  3. Si hay armature/pesos, los transfiere desde la malla original (superficie mas cercana, interpolacion
     baricentrica, maximo 4 influencias) y conserva armature y acciones (con fake user).
  4. Muestrea la textura original (BVH find_nearest sobre la malla original -> UV baricentrica -> pixel,
     textura promediada por bloques para quitar ruido) a un atributo de color por vertice, suaviza entre vecinos
     y cuantiza a K colores (k-means en OKLab) o a una paleta dada.
  5. Material plano 'pixel_toon': color del atributo x sombreado toon de 3 bandas (Shader to RGB + ColorRamp constante,
     EEVEE), sin especular.

Argumentos:
  --entrada GLB            archivo de entrada (obligatorio)
  --salida BLEND           .blend de salida (obligatorio)
  --caras N                triangulos objetivo por malla (defecto 20000)
  --metodo auto|decimate|voxel|hibrido   (defecto auto; hibrido = voxel fino x4 + decimate)
  --colores K              colores de la cuantizacion k-means (defecto 12)
  --paleta RUTA|hex,hex..  paleta fija (PNG, archivo con hex, o lista) en vez de k-means
  --suavizado N            iteraciones de suavizado de color entre vecinos (defecto 3)
  --bloque B               lado del bloque para promediar la textura antes de muestrear (defecto 4)
  --bandas N               bandas toon 2 o 3 (defecto 3)
  --zonas K                segmenta el color en K zonas planas (estilo dibujado, ver postproceso_sprites.py --estilo dibujado): k-means en
                           OKLab sobre el color MUY suavizado (--zonas-suavizado, defecto 12), filtro de moda por vecindad de malla
                           e islas pequenas (< --zonas-isla, fraccion de vertices, defecto 0.004) absorbidas por la zona vecina. Guarda
                           el id por vertice (atributo INT `zona`), por cara (atributo FLOAT de cara `zona_cara` = id*4/255, lo lee
                           render_sprites.py --pases) y la tabla de zonas (color medio) en la propiedad de escena `zonas` (JSON).
  --zonas-pintadas         las zonas son los COLORES PLANOS de la textura (modelo con la textura pintada a proposito, uno por zona): los
                           K mas pobladas y separados (> 0.025 en OKLab; los vertices de borde no crean zonas), SIN suavizado, filtro de moda ni islas (sobreviven ojos y detalles de pocos
                           vertices). Usar con `--suavizado 0 --bloque 1`. `--zonas-colores #hex,#hex,...` da los colores exactos pintados (recomendado: una
                           zona de pocos vertices, p. ej. el interior de las orejas, no sobrevive a la deteccion automatica).
  --zonas-rig              zonas SEMANTICAS (con --zonas K como presupuesto total): combina el color con los pesos del rig. Cada vertice
                           toma la region de su hueso dominante (semantica_rig.py: cabeza, cuerno, ala, cola, brazo, pierna, tronco,
                           deducidas de la geometria del rig, sin nombres de hueso) y el color se agrupa DENTRO de cada region, asi que
                           la cabeza, las alas, la cola... tienen zonas propias aunque compartan color con el cuerpo, y dentro del
                           tronco quedan separados hueso/armadura/escamas/vientre. Las zonas se reparten entre regiones segun
                           tamano x variedad de color. Requiere armature con pesos y acciones. El json de zonas anade `region`.
  --crudo                  no simplifica nada: conserva malla y textura originales con el mismo material toon (para
                           comparar "antes" vs "despues" renderizando a baja resolucion)
  --reporte JSON           escribe aqui las metricas de la comparacion decimate/voxel (defecto <salida>.json)
"""
import json
import os
import sys
import time

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse

import _comun as C


# ---------------------------------------------------------------- malla <-> numpy
def verts_np(mesh):
    v = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", v)
    return v.reshape(-1, 3).astype(np.float64)


def tris_np(mesh):
    mesh.calc_loop_triangles()
    n = len(mesh.loop_triangles)
    t = np.empty(n * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", t)
    lp = np.empty(n * 3, np.int32)
    mesh.loop_triangles.foreach_get("loops", lp)
    return t.reshape(-1, 3), lp.reshape(-1, 3)


def uv_np(mesh):
    capa = mesh.uv_layers.active
    if capa is None:
        return None
    n = len(mesh.loops)
    a = np.empty(n * 2, np.float32)
    try:
        capa.uv.foreach_get("vector", a)
    except Exception:
        capa.data.foreach_get("uv", a)
    return a.reshape(-1, 2).astype(np.float64)


def bvh_de(v, t):
    return BVHTree.FromPolygons([tuple(x) for x in v], [tuple(x) for x in t], all_triangles=True)


def baricentricas(p, a, b, c):
    """Coordenadas baricentricas del punto p (ya sobre el plano del triangulo) respecto a (a,b,c). Vectorizado."""
    v0, v1, v2 = b - a, c - a, p - a
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1)
    d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-20, 1e-20, den)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    u = 1 - v - w
    bar = np.stack([u, v, w], 1)
    bar = np.clip(bar, 0, None)
    return bar / np.maximum(bar.sum(1, keepdims=True), 1e-12)


def mas_cercano(bvh, puntos):
    """(índice de triángulo, punto más cercano) para cada punto."""
    idx = np.empty(len(puntos), np.int64)
    loc = np.empty((len(puntos), 3))
    for i, p in enumerate(puntos):
        l, _, ix, _ = bvh.find_nearest(Vector(p))
        idx[i] = ix
        loc[i] = l
    return idx, loc


# ---------------------------------------------------------------- textura
def imagen_color_base(mat):
    """Devuelve (imagen o None, color base RGB por defecto) del Principled del material."""
    if mat is None or not mat.use_nodes:
        return None, np.array([0.8, 0.8, 0.8])
    pr = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if pr is None:
        return None, np.array([0.8, 0.8, 0.8])
    base = pr.inputs["Base Color"]
    col = np.array(base.default_value[:3])

    def busca(sock, prof=0):
        for l in sock.links:
            n = l.from_node
            if n.type == "TEX_IMAGE" and n.image:
                return n.image
            if prof < 6:
                for s in n.inputs:
                    if s.type == "RGBA":
                        r = busca(s, prof + 1)
                        if r:
                            return r
        return None

    return busca(base), col


def pixeles_promediados(img, bloque):
    """Imagen -> array float (H', W', 3) en sRGB codificado, promediada por bloques (fila 0 = abajo, como UV)."""
    img.colorspace_settings.name = "Non-Color"  # valores tal cual estan guardados (sRGB codificado), sin conversion
    w, h = img.size
    a = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(a)
    a = a.reshape(h, w, 4)[..., :3]
    b = max(1, int(bloque))
    h2, w2 = h // b * b, w // b * b
    a = a[:h2, :w2].reshape(h2 // b, b, w2 // b, b, 3).mean((1, 3))
    return a


def muestrear(tex, uv):
    """Bilinear con repeticion; uv (N,2)."""
    h, w, _ = tex.shape
    x = (uv[:, 0] * w - 0.5) % w
    y = (uv[:, 1] * h - 0.5) % h
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x1, y1 = (x0 + 1) % w, (y0 + 1) % h
    x0, y0 = x0 % w, y0 % h
    return (tex[y0, x0] * (1 - fx) * (1 - fy) + tex[y0, x1] * fx * (1 - fy)
            + tex[y1, x0] * (1 - fx) * fy + tex[y1, x1] * fx * fy)


# ---------------------------------------------------------------- simplificar
def malla_evaluada(obj, modificador_fn):
    """Copia temporal de obj sin armature, aplica el modificador que crea modificador_fn(tmp) y devuelve Mesh."""
    tmp = obj.copy()
    tmp.data = obj.data.copy()
    bpy.context.collection.objects.link(tmp)
    for m in list(tmp.modifiers):
        tmp.modifiers.remove(m)
    soldar(tmp.data)
    modificador_fn(tmp)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = tmp.evaluated_get(dg)
    mesh = bpy.data.meshes.new_from_object(ev)
    bpy.data.objects.remove(tmp)
    return mesh


def soldar(mesh, dist=1e-5):
    """Une vertices coincidentes (el GLB los duplica en las costuras UV; sin soldar, Decimate deja grietas)."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=dist)
    bm.to_mesh(mesh)
    bm.free()


def triangular(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()


def limpiar_flotantes(mesh, frac=0.003):
    """Quita islas de geometria pequeñas (por n.º de caras < frac * isla mayor) que quedan tras remeshar/decimar."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    visto, islas = set(), []
    for f in bm.faces:
        if f.index in visto:
            continue
        pila, isla = [f], []
        visto.add(f.index)
        while pila:
            c = pila.pop()
            isla.append(c)
            for e in c.edges:
                for g in e.link_faces:
                    if g.index not in visto:
                        visto.add(g.index)
                        pila.append(g)
        islas.append(isla)
    if len(islas) > 1:
        mayor = max(len(i) for i in islas)
        borrar = [f for i in islas if len(i) < frac * mayor for f in i]
        print('   islas', len(islas), 'borradas', sum(1 for i in islas if len(i) < frac * mayor))
        if borrar:
            bmesh.ops.delete(bm, geom=borrar, context="FACES")
            bm.verts.ensure_lookup_table()
            sueltos = [v for v in bm.verts if not v.link_faces]
            bmesh.ops.delete(bm, geom=sueltos, context="VERTS")
    bm.to_mesh(mesh)
    bm.free()


def por_decimate(obj, objetivo, n_tris_orig):
    def f(tmp):
        m = tmp.modifiers.new("dec", "DECIMATE")
        m.decimate_type = "COLLAPSE"
        m.ratio = min(1.0, objetivo / max(n_tris_orig, 1))
        m.use_collapse_triangulate = True
    return malla_evaluada(obj, f)


def por_voxel(obj, objetivo, area):
    """Remesh voxel; ajusta el tamaño de voxel 2 veces para acercarse al objetivo de triangulos."""
    vox = (area / max(objetivo / 2.0, 1)) ** 0.5
    mesh = None
    for _ in range(3):
        def f(tmp, vox=vox):
            m = tmp.modifiers.new("rem", "REMESH")
            m.mode = "VOXEL"
            m.voxel_size = vox
            m.adaptivity = 0.0
        mesh = malla_evaluada(obj, f)
        n = len(mesh.polygons) * 2  # estimado en triangulos (quads)
        if n == 0:
            vox *= 0.5
            continue
        if 0.8 * objetivo <= n <= 1.25 * objetivo:
            break
        vox *= (n / objetivo) ** 0.5
        if _ < 2:
            bpy.data.meshes.remove(mesh)
    return mesh


def por_hibrido(obj, objetivo, area, mult=4):
    """Voxel remesh fino (mult x objetivo triangulos: topologia limpia y sin fragmentos) + Decimate hasta el objetivo."""
    fino = por_voxel(obj, objetivo * mult, area)
    triangular(fino)
    n = len(fino.polygons)
    tmp = bpy.data.objects.new("tmp_h", fino)
    bpy.context.collection.objects.link(tmp)

    def f(t):
        m = t.modifiers.new("dec", "DECIMATE")
        m.decimate_type = "COLLAPSE"
        m.ratio = min(1.0, objetivo / max(n, 1))
        m.use_collapse_triangulate = True
    mesh = malla_evaluada(tmp, f)
    bpy.data.objects.remove(tmp)
    bpy.data.meshes.remove(fino)
    return mesh


def metricas(orig_v, orig_n_tris, nuevo_mesh, diag, rng):
    """Desviacion orig->nuevo (partes finas perdidas) y rugosidad de normales del nuevo."""
    v = verts_np(nuevo_mesh)
    t, _ = tris_np(nuevo_mesh)
    r = {"caras": int(len(t)), "verts": int(len(v))}
    if len(t) == 0:
        r.update(frac_lejos=1.0, p99=1.0, max=1.0, rugosidad=1.0)
        return r
    bvh = bvh_de(v, t)
    muestra = orig_v[rng.choice(len(orig_v), min(60000, len(orig_v)), replace=False)]
    _, loc = mas_cercano(bvh, muestra)
    d = np.linalg.norm(loc - muestra, axis=1) / diag
    r["frac_lejos"] = float((d > 0.008).mean())  # fraccion de la malla original a >0.8 % de la diagonal
    r["p99"] = float(np.percentile(d, 99))
    r["max"] = float(d.max())
    # rugosidad: fraccion de aristas con angulo diedro > 50 grados (en la malla triangulada)
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-18
    n = n / np.where(ok, ln, 1)[:, None]
    ed = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    cara = np.tile(np.arange(len(t)), 3)
    clave = np.sort(ed, 1)
    clave = clave[:, 0].astype(np.int64) * (len(v) + 1) + clave[:, 1]
    o = np.argsort(clave)
    clave, cara = clave[o], cara[o]
    mismo = clave[1:] == clave[:-1]
    a, b = cara[:-1][mismo], cara[1:][mismo]
    cos = (n[a] * n[b]).sum(1)
    r["rugosidad"] = float((cos < np.cos(np.radians(50))).mean()) if len(cos) else 1.0
    r["aristas_abiertas"] = int(len(ed) - 2 * mismo.sum())
    return r


def elegir(met):
    """Regla: se descartan los metodos con rugosidad de normales > 0.25 (si queda alguno) y entre los restantes
    gana el que menos pierde de partes finas (frac_lejos); empate (+-0.3 %) -> el de normales mas limpias."""
    ok = [k for k, m in met.items() if m["rugosidad"] <= 0.25] or list(met)
    mejor = min(met[k]["frac_lejos"] for k in ok)
    cerca = [k for k in ok if met[k]["frac_lejos"] <= mejor + 0.003]
    return min(cerca, key=lambda k: met[k]["rugosidad"])


def transferir_pesos(obj_nuevo, mesh_nuevo, orig_obj, orig_v, orig_t, bvh):
    """Pesos de vertex groups de la malla original -> nueva (superficie mas cercana, baricentrica, 4 influencias)."""
    grupos = orig_obj.vertex_groups
    if len(grupos) == 0:
        return
    ng, nv = len(grupos), len(orig_obj.data.vertices)
    W = np.zeros((nv, ng), np.float32)
    for i, v in enumerate(orig_obj.data.vertices):
        for g in v.groups:
            W[i, g.group] = g.weight
    nvv = verts_np(mesh_nuevo)
    idx, loc = mas_cercano(bvh, nvv)
    tv = orig_t[idx]
    bar = baricentricas(loc, orig_v[tv[:, 0]], orig_v[tv[:, 1]], orig_v[tv[:, 2]])
    w = (W[tv[:, 0]] * bar[:, 0:1] + W[tv[:, 1]] * bar[:, 1:2] + W[tv[:, 2]] * bar[:, 2:3])
    # maximo 4 influencias por vertice, normalizadas
    orden = np.argsort(-w, 1)[:, :4]
    for g in grupos:
        obj_nuevo.vertex_groups.new(name=g.name)
    filas = np.arange(len(nvv))[:, None]
    wt = np.zeros_like(w)
    wt[filas, orden] = w[filas, orden]
    s = wt.sum(1, keepdims=True)
    wt = wt / np.where(s > 0, s, 1)
    for gi in range(ng):
        col = wt[:, gi]
        for vi in np.nonzero(col > 1e-4)[0]:
            obj_nuevo.vertex_groups[gi].add([int(vi)], float(col[vi]), "REPLACE")


# ---------------------------------------------------------------- color
def suavizar(col, tris, iteraciones):
    """Promedia cada vertice con sus vecinos (aristas de triangulos) en OKLab, `iteraciones` veces."""
    n = len(col)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    for _ in range(iteraciones):
        acc = col.copy()
        cnt = np.ones((n, 1))
        np.add.at(acc, e[:, 0], col[e[:, 1]])
        np.add.at(cnt, e[:, 0], 1)
        col = acc / cnt
    return col



def vecinos_malla(n, tris):
    """Aristas dirigidas (E,2) de los triangulos, sin duplicar."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    return np.unique(e, axis=0)


PESO_L = np.array([0.5, 1.0, 1.0])  # el brillo pesa menos que el matiz/croma: el sombreado ya viene cocido en la textura


def region_por_vertice(obj_nuevo, mesh, sem, tris):
    """(region (N,) como indice, nombres de region) por vertice: region con mas peso de rig, suavizada por vecindad de malla."""
    reg = {"cabeza": "cabeza", "cuerno": "cuerno", "ala": "ala", "cola": "cola", "brazo": "brazo", "pierna": "pierna",
           "tronco": "tronco", "tela": "tronco"}
    nombres = sorted(set(reg.values()))
    n = len(mesh.vertices)
    W = np.zeros((n, len(nombres)), np.float32)
    gi = {g.index: g.name for g in obj_nuevo.vertex_groups}
    for v in mesh.vertices:
        for g in v.groups:
            r = reg[sem["region"].get(gi[g.group], "tronco")]
            W[v.index, nombres.index(r)] += g.weight
    e = vecinos_malla(n, tris)
    for _ in range(3):
        acc = W.copy()
        np.add.at(acc, e[:, 0], W[e[:, 1]] * 0.5)
        W = acc / np.maximum(acc.sum(1, keepdims=True), 1e-9)
    return W.argmax(1), nombres


def zonas_por_region(lz, region, k):
    """k-means del color dentro de cada region; k zonas repartidas por tamano x variedad de color (minimo 1 por region, maximo 5).
    Devuelve (id global (N,), n zonas)."""
    nr = int(region.max()) + 1
    pts = lz * PESO_L
    peso = np.zeros(nr)
    for r in range(nr):
        m = region == r
        if m.sum() > 20:
            peso[r] = m.sum() ** 0.5 * (0.02 + pts[m].std(0).sum())
    k_r = np.where(peso > 0, 1, 0)
    for _ in range(max(0, k - int(k_r.sum()))):
        score = np.where((k_r > 0) & (k_r < 5), peso / (k_r + 0.5), -1)
        k_r[int(score.argmax())] += 1
    zid = np.zeros(len(lz), np.int64)
    base = 0
    for r in range(nr):
        m = np.nonzero(region == r)[0]
        if k_r[r] == 0 or len(m) == 0:
            zid[m] = base
            continue
        cen = C.kmeans(pts[m], int(k_r[r]), semilla=r + 1)
        zid[m] = base + C.asignar(pts[m], cen)
        base += len(cen)
    return zid, base


def zonas_pintadas(lab, k, colores=None, radio=0.05):
    """Zonas = colores planos de la textura: se agrupan los colores (OKLab redondeado a 1e-3) de mas a menos poblados; un color nuevo es centro de zona
    si esta a mas de `radio` de los centros ya elegidos (los vertices de borde, mezcla de dos colores, no crean zonas); maximo K.
    Cada vertice va al centro mas cercano. Devuelve (id (N,) por tamano, medias OKLab (K,3), conteos)."""
    if colores:        # colores exactos de las zonas pintadas (`--zonas-colores`): robusto con zonas de pocos vertices
        cen = C.srgb_a_oklab(np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in colores], float) / 255.0)
    else:
        q = np.round(lab * 1000).astype(np.int64)
        claves, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        cen = []
        for i in np.argsort(-cnt):
            c = claves[i] / 1000.0
            if all(np.linalg.norm(c - x) > radio for x in cen):
                cen.append(c)
                if len(cen) >= k:
                    break
        cen = np.array(cen)
    zid = C.asignar(lab, cen)
    cen = np.array([lab[zid == i].mean(0) if (zid == i).any() else cen[i] for i in range(len(cen))])
    cuentas = np.bincount(zid, minlength=len(cen))
    orden = [z for z in np.argsort(-cuentas) if cuentas[z] > 0]
    remap = np.full(len(cen), -1)
    for i, z in enumerate(orden):
        remap[z] = i
    zid = remap[zid]
    return zid, np.array([lab[zid == i].mean(0) for i in range(len(orden))]), np.bincount(zid, minlength=len(orden))


def segmentar_zonas(lab, tris, k, suav, isla_frac, region=None):
    """Zonas planas de color por vertice. Devuelve (id (N,), medias OKLab (K,3) por zona, conteos).
    Con `region` (N,) las zonas se calculan dentro de cada region (ver zonas_por_region)."""
    n = len(lab)
    lz = suavizar(lab, tris, suav)
    if region is None:
        cen = C.kmeans(lz * PESO_L, k)
        zid = C.asignar(lz * PESO_L, cen)
        kk = len(cen)
    else:
        zid, kk = zonas_por_region(lz, region, k)
    e = vecinos_malla(n, tris)
    # filtro de moda por vecindad (incluye el propio vertice)
    for _ in range(12):
        cnt = np.zeros((n, kk))
        cnt[np.arange(n), zid] += 1.5
        np.add.at(cnt, (e[:, 0], zid[e[:, 1]]), 1.0)
        zid = cnt.argmax(1)
    # islas (componentes conexas por zona) pequenas -> zona vecina mas frecuente
    minimo = max(4, int(isla_frac * n))
    for _ in range(6):
        padre = np.arange(n)

        def raiz(a):
            while padre[a] != a:
                padre[a] = padre[padre[a]]
                a = padre[a]
            return a
        same = e[zid[e[:, 0]] == zid[e[:, 1]]]
        for a, b in same:
            ra, rb = raiz(a), raiz(b)
            if ra != rb:
                padre[ra] = rb
        r = np.array([raiz(i) for i in range(n)])
        tam = np.bincount(r, minlength=n)
        peq = tam[r] < minimo
        if not peq.any():
            break
        # cada componente pequena toma la zona vecina mas frecuente (por aristas hacia fuera de la componente)
        votos = {}
        for a, b in e:
            if peq[a] and r[a] != r[b]:
                votos.setdefault(r[a], np.zeros(kk))[zid[b]] += 1
        nuevo = zid.copy()
        for comp, v in votos.items():
            nuevo[r == comp] = int(v.argmax())
        if (nuevo == zid).all():
            break
        zid = nuevo
    # reordenar por tamano (0 = la mayor) y descartar vacias
    cuentas = np.bincount(zid, minlength=kk)
    orden = [z for z in np.argsort(-cuentas) if cuentas[z] > 0]
    remap = np.full(kk, -1)
    for i, z in enumerate(orden):
        remap[z] = i
    zid = remap[zid]
    medias = np.array([lab[zid == i].mean(0) for i in range(len(orden))])
    return zid, medias, np.bincount(zid, minlength=len(orden))


def colorear(orig_obj, mesh_nuevo, orig_v, orig_t, orig_lp, bvh, args):
    """Devuelve (colores sRGB (N,3), paleta sRGB (K,3)) para los vertices de mesh_nuevo."""
    nv = verts_np(mesh_nuevo)
    nt, _ = tris_np(mesh_nuevo)
    idx, loc = mas_cercano(bvh, nv)
    tv = orig_t[idx]
    bar = baricentricas(loc, orig_v[tv[:, 0]], orig_v[tv[:, 1]], orig_v[tv[:, 2]])
    mat = orig_obj.data.materials[0] if orig_obj.data.materials else None
    img, base = imagen_color_base(mat)
    uv = uv_np(orig_obj.data)
    if img is not None and uv is not None:
        tex = pixeles_promediados(img, args.bloque)
        luv = orig_lp[idx]
        p = (uv[luv[:, 0]] * bar[:, 0:1] + uv[luv[:, 1]] * bar[:, 1:2] + uv[luv[:, 2]] * bar[:, 2:3])
        col = muestrear(tex, p)  # sRGB codificado
    else:
        col = np.tile(base, (len(nv), 1))
        col = C.lineal_a_srgb(col)
    lab = C.srgb_a_oklab(np.clip(col, 0, 1))
    lab = suavizar(lab, nt, args.suavizado)
    if args.paleta:
        pal = C.cargar_paleta(args.paleta)
        cen = C.srgb_a_oklab(pal)
    else:
        cen = C.kmeans(lab, args.colores)
    asg = C.asignar(lab, cen)
    pal = np.clip(C.oklab_a_srgb(cen), 0, 1) if not args.paleta else pal
    return pal[asg], pal, lab, nt


def material_toon(nombre_attr, bandas, imagen=None):
    """Material plano: color del atributo x banda toon (Shader to RGB + ColorRamp constante). Sin especular."""
    mat = bpy.data.materials.new("pixel_toon")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    salida = nt.nodes.new("ShaderNodeOutputMaterial")
    emi = nt.nodes.new("ShaderNodeEmission")
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs[0].default_value = 1.0
    if imagen is None:
        attr = nt.nodes.new("ShaderNodeVertexColor")
        attr.layer_name = nombre_attr
    else:  # modo --crudo: textura original sin tratar
        attr = nt.nodes.new("ShaderNodeTexImage")
        attr.image = imagen
    dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
    dif.inputs["Color"].default_value = (1, 1, 1, 1)
    s2r = nt.nodes.new("ShaderNodeShaderToRGB")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    els = ramp.color_ramp.elements
    if bandas == 2:
        els[0].position, els[0].color = 0.0, (0.55, 0.55, 0.55, 1)
        els[1].position, els[1].color = 0.45, (1.0, 1.0, 1.0, 1)
    else:
        els[0].position, els[0].color = 0.0, (0.5, 0.5, 0.5, 1)
        els[1].position, els[1].color = 0.28, (0.75, 0.75, 0.75, 1)
        e3 = els.new(0.6)
        e3.color = (1.0, 1.0, 1.0, 1)
    L = nt.links
    L.new(dif.outputs["BSDF"], s2r.inputs["Shader"])
    L.new(s2r.outputs["Color"], ramp.inputs["Fac"])
    L.new(attr.outputs["Color"], mul.inputs[6])
    L.new(ramp.outputs["Color"], mul.inputs[7])
    L.new(mul.outputs[2], emi.inputs["Color"])
    L.new(emi.outputs["Emission"], salida.inputs["Surface"])
    return mat


# ---------------------------------------------------------------- principal
def mallas_a_procesar(escena_objs):
    """Mallas del GLB que no son solo formas de hueso (custom_shape de algun hueso)."""
    formas = set()
    for o in escena_objs:
        if o.type == "ARMATURE" and o.pose:
            for pb in o.pose.bones:
                if pb.custom_shape:
                    formas.add(pb.custom_shape.name)
    return [o for o in escena_objs if o.type == "MESH" and o.name not in formas]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--caras", type=int, default=20000)
    ap.add_argument("--metodo", choices=["auto", "decimate", "voxel", "hibrido"], default="auto")
    ap.add_argument("--colores", type=int, default=12)
    ap.add_argument("--paleta", default=None)
    ap.add_argument("--suavizado", type=int, default=3)
    ap.add_argument("--bloque", type=int, default=4)
    ap.add_argument("--bandas", type=int, choices=[2, 3], default=3)
    ap.add_argument("--zonas", type=int, default=0)
    ap.add_argument("--zonas-suavizado", type=int, default=12)
    ap.add_argument("--zonas-isla", type=float, default=0.004)
    ap.add_argument("--zonas-rig", action="store_true")
    ap.add_argument("--zonas-pintadas", action="store_true")
    ap.add_argument("--zonas-colores", default=None)
    ap.add_argument("--crudo", action="store_true")
    ap.add_argument("--reporte", default=None)
    args = C.args_tras_guiones(ap)
    t0 = time.time()
    rng = np.random.default_rng(1)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=args.entrada)
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(o)
    originales = mallas_a_procesar(list(bpy.data.objects))
    # mallas que eran solo formas de hueso: fuera
    for o in list(bpy.data.objects):
        if o.type == "MESH" and o not in originales:
            bpy.data.objects.remove(o)
    if args.crudo:
        for obj in originales:
            img, _ = imagen_color_base(obj.data.materials[0] if obj.data.materials else None)
            img.pack()
            obj.data.materials.clear()
            obj.data.materials.append(material_toon("", args.bandas, img))
        for m in list(bpy.data.images):
            if m.users == 0 or m.name != img.name:
                bpy.data.images.remove(m)
        for a in bpy.data.actions:
            a.use_fake_user = True
        bpy.ops.wm.save_as_mainfile(filepath=args.salida, compress=True)
        print("OK crudo", args.salida)
        return
    sem = None
    if args.zonas_rig:
        import semantica_rig as S
        arm0 = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
        if arm0 is None or args.zonas <= 1:
            raise SystemExit("--zonas-rig necesita un armature con pesos y --zonas K")
        sem = S.analizar(arm0)
        print("   rig: columna", sem["columna"], "regiones", {r: sum(1 for v in sem["region"].values() if v == r)
                                                              for r in sorted(set(sem["region"].values()))})
    reporte = {"entrada": os.path.basename(args.entrada), "mallas": []}
    mat_global = None
    nombre_attr = "col_pix"
    paleta_global = None

    for obj in originales:
        print("== malla", obj.name, len(obj.data.polygons), "caras")
        t1 = time.time()
        orig_v = verts_np(obj.data)
        orig_t, orig_lp = tris_np(obj.data)
        bvh = bvh_de(orig_v, orig_t)
        diag = float(np.linalg.norm(orig_v.max(0) - orig_v.min(0)))
        a, b, c = orig_v[orig_t[:, 0]], orig_v[orig_t[:, 1]], orig_v[orig_t[:, 2]]
        area = float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())
        cand, met = {}, {}
        if args.metodo in ("auto", "decimate"):
            cand["decimate"] = por_decimate(obj, args.caras, len(orig_t))
        if args.metodo in ("auto", "voxel"):
            cand["voxel"] = por_voxel(obj, args.caras, area)
        if args.metodo in ("auto", "hibrido"):
            cand["hibrido"] = por_hibrido(obj, args.caras, area)
        for k, m in cand.items():
            limpiar_flotantes(m)
            triangular(m)
            met[k] = metricas(orig_v, len(orig_t), m, diag, rng)
            print("  ", k, met[k])
        elegido = args.metodo if args.metodo != "auto" else elegir(met)
        print("   elegido:", elegido, "(%.1fs)" % (time.time() - t1))
        mesh = cand[elegido]
        for k, m in cand.items():
            if m is not mesh:
                bpy.data.meshes.remove(m)

        # objeto nuevo en lugar del original
        nuevo = bpy.data.objects.new(obj.name, mesh)
        bpy.context.collection.objects.link(nuevo)
        nuevo.parent = obj.parent
        nuevo.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
        nuevo.matrix_basis = obj.matrix_basis.copy()
        transferir_pesos(nuevo, mesh, obj, orig_v, orig_t, bvh)
        for m in obj.modifiers:
            if m.type == "ARMATURE":
                n2 = nuevo.modifiers.new(m.name, "ARMATURE")
                n2.object = m.object
        # color
        col, pal, lab_suave, nt_ = colorear(obj, mesh, orig_v, orig_t, orig_lp, bvh, args)
        lin = C.srgb_a_lineal(col)
        rgba = np.concatenate([lin, np.ones((len(lin), 1))], 1).astype(np.float32)
        for l in list(mesh.color_attributes):
            mesh.color_attributes.remove(l)
        att = mesh.color_attributes.new(nombre_attr, "FLOAT_COLOR", "POINT")
        att.data.foreach_set("color", rgba.ravel())
        mesh.color_attributes.active_color = att
        mesh.color_attributes.render_color_index = list(mesh.color_attributes).index(att)
        if args.zonas > 1:
            reg_v = None
            if sem is not None:
                reg_v, nom_reg = region_por_vertice(nuevo, mesh, sem, nt_)
                print("   regiones (vertices):", {nom_reg[i]: int((reg_v == i).sum()) for i in range(len(nom_reg))})
            if args.zonas_pintadas:
                zid, medias, cnts = zonas_pintadas(lab_suave, args.zonas, args.zonas_colores.split(",") if args.zonas_colores else None)
            else:
                zid, medias, cnts = segmentar_zonas(lab_suave, nt_, args.zonas, args.zonas_suavizado, args.zonas_isla, reg_v)
            for nm in ("zona", "zona_cara"):
                if nm in mesh.attributes:
                    mesh.attributes.remove(mesh.attributes[nm])
            az = mesh.attributes.new("zona", "INT", "POINT")
            az.data.foreach_set("value", zid.astype(np.int32))
            # cara: moda de sus vertices (ids 0..K-1; el desempate toma el primero)
            tri_f, _ = tris_np(mesh)
            tz = zid[tri_f]
            if len(tri_f) != len(mesh.polygons):
                raise SystemExit("zonas: la malla debe estar triangulada (caras != triangulos)")
            cara = np.where(tz[:, 1] == tz[:, 2], tz[:, 1], tz[:, 0])
            azc = mesh.attributes.new("zona_cara", "FLOAT", "FACE")
            azc.data.foreach_set("value", (cara * 4 / 255.0).astype(np.float32))
            tabla = [{"id": i, "color": C.rgb_a_hex(np.clip(C.oklab_a_srgb(medias[i][None]), 0, 1)[0]),
                      "vertices": int(cnts[i])} for i in range(len(medias))]
            if reg_v is not None:
                for i in range(len(medias)):
                    tabla[i]["region"] = nom_reg[int(np.bincount(reg_v[zid == i], minlength=len(nom_reg)).argmax())]
            bpy.context.scene["zonas"] = json.dumps(tabla)
            reporte.setdefault("zonas", tabla)
            print("   zonas:", tabla)
        mesh.uv_layers.clear() if hasattr(mesh.uv_layers, "clear") else None
        mesh.materials.clear()
        if mat_global is None:
            mat_global = material_toon(nombre_attr, args.bandas)
        mesh.materials.append(mat_global)
        mesh.shade_smooth()
        paleta_global = pal
        reporte["mallas"].append({
            "nombre": obj.name, "caras_original": int(len(obj.data.polygons)), "caras_final": int(len(mesh.polygons)),
            "metodo": elegido, "metricas": met, "colores": [C.rgb_a_hex(c) for c in pal],
        })
        bpy.data.objects.remove(obj)

    # limpiar datos originales (texturas de 4096 etc.)
    for m in list(bpy.data.meshes):
        if m.users == 0:
            bpy.data.meshes.remove(m)
    for m in list(bpy.data.materials):
        if m.users == 0:
            bpy.data.materials.remove(m)
    for i in list(bpy.data.images):
        if i.users == 0:
            bpy.data.images.remove(i)
    for a in bpy.data.actions:
        a.use_fake_user = True
    reporte["acciones"] = [a.name for a in bpy.data.actions]
    reporte["segundos"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=args.salida, compress=True)
    rep = args.reporte or (os.path.splitext(args.salida)[0] + "_simplificar.json")
    json.dump(reporte, open(rep, "w"), indent=1)
    print("OK", args.salida, "%.1fs" % reporte["segundos"])


main()
