"""agarres.py -- marco de agarre por mano de un humanoide riggeado (para montar armas/herramientas en la mano).

Uso (dentro de Blender, con la armadura del destino en reposo y las mallas ya cargadas):
    from agarres import calcular_agarres, agarres_gltf
    ag = calcular_agarres(tgt, meshes, mt)       # mt = mapeo_auto.mapear(tgt)
    ...exportar el GLB...
    agarres_gltf(ag, "salida.glb")               # anade a `ag` el marco en el espacio local del nodo del hueso del GLB

Marco de agarre (por mano):
    origen = centro de la palma (donde iria un mango); +X a lo largo de los dedos; +Y hacia el pulgar; +Z = X x Y.
    Con la mano izquierda Z sale de la palma (normal de la palma); con la derecha Z queda del lado del dorso (el marco debe ser una
    rotacion propia); por eso tambien se guarda `normal_palma` (vector unitario que sale de la palma, mismo espacio que el marco).

Como se calcula (todo en espacio mundo del reposo, Z arriba):
  * con dedos (rigs de 52 huesos: la mano tiene 5 hijos, cada uno cabeza de una cadena de falanges):
      - X = media de las direcciones base->punta de los 4 dedos largos; el pulgar es el dedo de un extremo de la fila (eje principal de
        las bases de los dedos) cuya base esta mas cerca de la muñeca.
      - Y = (base del pulgar - media de las bases de los otros 4), ortogonalizado respecto a X.
      - largo de palma Lp = proyeccion en X de (media de las bases de los 4 dedos - cabeza de la mano).
  * sin dedos (rigs de 22 huesos: mano = un hueso hoja tipo manopla): X = cabeza->cola del hueso; la normal de la palma es el eje de menor
    varianza de la malla de la mano (perpendicular a X), orientado hacia delante (o hacia abajo si es el eje vertical); Y = n x X (izquierda)
    o (-n) x X (derecha), de modo que el pulgar queda donde estaria anatomicamente. Lp = extension de la malla de la mano en X.
  * origen: sobre X a 0.5*Lp de la muñeca; en Y/Z el centro de la caja de los vertices de la mano (pesos >= 0.5 en el hueso de la mano y sus
    dedos) que caen en una losa de X entre 0.25 y 0.75 de Lp (el centro del grosor de la palma). Sin malla: centro de las bases de los dedos.
"""
import json
import math
import struct

import numpy as np
from mathutils import Matrix, Vector

# Blender (Z arriba, -Y adelante) -> glTF (Y arriba, +Z adelante): (x, y, z) -> (x, z, -y)
C3 = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
C4 = np.eye(4)
C4[:3, :3] = C3


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _mat(R, o):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = o
    return M


def _quat_wxyz(R):
    m = Matrix(R.tolist())
    q = m.to_quaternion()
    return [round(q.w, 6), round(q.x, 6), round(q.y, 6), round(q.z, 6)]


def _descendientes(b):
    out = []
    for c in b.children:
        out.append(c)
        out += _descendientes(c)
    return out


def _cadena_punta(b):
    """Sigue la cadena (hijo mas largo) hasta la hoja; devuelve el hueso hoja."""
    while b.children:
        b = max(b.children, key=lambda c: (c.tail_local - c.head_local).length)
    return b


def _vertices_mano(tgt, meshes, nombres):
    """Vertices (mundo, reposo) con peso total >= 0.5 en los huesos `nombres`."""
    pts = []
    for m in meshes:
        idx = {g.index for g in m.vertex_groups if g.name in nombres}
        if not idx:
            continue
        W = np.array(m.matrix_world)
        co = []
        for v in m.data.vertices:
            w = sum(g.weight for g in v.groups if g.group in idx)
            if w >= 0.5:
                co.append(v.co[:])
        if co:
            co = np.array(co)
            pts.append((np.c_[co, np.ones(len(co))] @ W.T)[:, :3])
    return np.vstack(pts) if pts else np.zeros((0, 3))


def agarre_mano(tgt, meshes, mt, s, forward):
    """Calcula el marco de agarre de la mano `s` ('L' o 'R'). Devuelve dict (ver calcular_agarres)."""
    W = np.array(tgt.matrix_world)
    B = tgt.data.bones
    hb = B[mt[s]["hand"]]
    P = lambda v: (W @ np.array([*v, 1.0]))[:3]
    H = P(hb.head_local)
    T = P(hb.tail_local)
    desc = _descendientes(hb)
    pts = _vertices_mano(tgt, meshes, {hb.name} | {d.name for d in desc})
    metodo = "dedos"
    dedos = list(hb.children)
    fwd = np.array([forward[0], forward[1], 0.0])
    up = np.array([0.0, 0.0, 1.0])
    aviso = None
    if len(dedos) >= 4:
        bases = np.array([P(c.head_local) for c in dedos])
        puntas = np.array([P(_cadena_punta(c).tail_local) for c in dedos])
        X0 = _unit((puntas - H).mean(axis=0))
        # pulgar = el dedo cuya base esta mas cerca de la muñeca (medido en 14 rigs: siempre el de menor proyeccion en X0 y el que mas
        # diverge de la direccion de los demas); si no coincide con el de mayor divergencia se anota un aviso
        proy = [float((bases[i] - H) @ X0) for i in range(len(dedos))]
        pulgar = int(np.argmin(proy))
        dirs = [_unit(puntas[i] - bases[i]) for i in range(len(dedos))]
        div = [math.degrees(math.acos(max(-1, min(1, float(dirs[i] @ _unit(np.mean([dirs[k] for k in range(len(dedos)) if k != i], axis=0))))))) for i in range(len(dedos))]
        if int(np.argmax(div)) != pulgar:
            aviso = f"pulgar dudoso: menor proyeccion {dedos[pulgar].name}, mayor divergencia {dedos[int(np.argmax(div))].name}"
        largos = [i for i in range(len(dedos)) if i != pulgar]
        X = _unit(np.mean([puntas[i] - bases[i] for i in largos], axis=0))
        cb = bases[largos].mean(axis=0)
        # Y: eje de abanico de los 4 dedos largos (en el plano de la palma, perpendicular a X), orientado hacia la punta del pulgar.
        # (la base del pulgar queda casi sobre el eje de la mano; su punta si indica de que lado esta)
        rel = bases[largos] - cb
        rel = rel - np.outer(rel @ X, X)
        eje = np.linalg.svd(rel, full_matrices=False)[2][0]
        hacia = puntas[pulgar] - cb
        hacia = hacia - (hacia @ X) * X
        Y = _unit(eje if float(eje @ hacia) >= 0 else -eje)
        Y = _unit(Y - (Y @ X) * X)
        Lp = float((cb - H) @ X)
        pulgar_hueso = dedos[pulgar].name
    else:
        metodo = "manopla"
        X = _unit(T - H)
        pulgar_hueso = None
        if len(pts) >= 20:
            cen = pts.mean(axis=0)
            q = pts - cen
            q = q - np.outer(q @ X, X)
            ev, evec = np.linalg.eigh(np.cov(q.T))
            # eigenvectores perpendiculares a X: descartar el que va con X (varianza ~0 tras proyectar)
            cand = [evec[:, i] for i in range(3) if abs(evec[:, i] @ X) < 0.5]
            cand = sorted(cand, key=lambda v: float(np.var(q @ v)))
            n = cand[0]
            if abs(n @ fwd) >= abs(n @ up):
                n = n if n @ fwd > 0 else -n
            else:
                n = n if n @ up < 0 else -n  # palma hacia abajo
        else:
            n = fwd
            aviso = "sin malla: normal de palma = adelante"
        n = _unit(n - (n @ X) * X)
        Y = np.cross(n, X) if s == "L" else np.cross(-n, X)
        Y = _unit(Y)
        proyx = (pts - H) @ X if len(pts) else np.array([0.0, np.linalg.norm(T - H)])
        Lp = float(proyx.max())
    Z = _unit(np.cross(X, Y))
    # origen
    o = H + X * (0.5 * Lp)
    if len(pts) >= 10:
        px = (pts - H) @ X
        sel = pts[(px > 0.25 * Lp) & (px < 0.75 * Lp)]
        if len(sel) >= 4:
            ry, rz = sel @ Y, sel @ Z
            cy, cz = (ry.min() + ry.max()) / 2, (rz.min() + rz.max()) / 2
            o = o + Y * (cy - o @ Y) + Z * (cz - o @ Z)  # cy, cz absolutos: lleva el origen al centro de la caja de la palma
    elif metodo == "dedos":
        o = H + X * (0.5 * Lp) + (cb - H) - X * ((cb - H) @ X)
    R = np.stack([X, Y, Z], axis=1)
    F = _mat(R, o)
    Mb = W @ np.array(hb.matrix_local)
    loc = np.linalg.inv(Mb) @ F
    normal_palma = Z if s == "L" else -Z
    normal_palma_loc = np.linalg.inv(Mb)[:3, :3] @ normal_palma
    return {
        "hueso": hb.name, "lado": s, "metodo": metodo, "pulgar": pulgar_hueso, "aviso": aviso,
        "largo_palma": round(Lp, 5),
        "mundo_reposo": {"pos": [round(float(v), 5) for v in o], "ejes": {"x": [round(float(v), 4) for v in X], "y": [round(float(v), 4) for v in Y], "z": [round(float(v), 4) for v in Z]}},
        "local_blender": {"pos": [round(float(v), 5) for v in loc[:3, 3]], "quat_wxyz": _quat_wxyz(loc[:3, :3]),
                          "matriz": [[round(float(v), 5) for v in r] for r in loc], "normal_palma": [round(float(v), 4) for v in normal_palma_loc]},
        "_F": F, "_Mb": Mb, "_H": H,
    }


def calcular_agarres(tgt, meshes, mt, forward=None):
    forward = forward or mt.get("forward", [0.0, -1.0])
    out = {}
    for s in "LR":
        if mt[s].get("hand"):
            out["mano_" + s.lower()] = agarre_mano(tgt, meshes, mt, s, forward)
    return out


# ---------------------------------------------------------------- glTF (espacio local del nodo del hueso, el que ve Godot)

def _leer_glb(path):
    with open(path, "rb") as f:
        magic, ver, ln = struct.unpack("<4sII", f.read(12))
        clen, ctype = struct.unpack("<I4s", f.read(8))
        return json.loads(f.read(clen))


def nodos_mundo(gj):
    """{nombre: matriz mundo 4x4} de los nodos de un glTF (json)."""
    nodes = gj["nodes"]
    padre = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            padre[c] = i
    cache = {}

    def local(n):
        if "matrix" in n:
            return np.array(n["matrix"]).reshape(4, 4).T
        t = np.array(n.get("translation", [0, 0, 0]))
        q = n.get("rotation", [0, 0, 0, 1])
        s = np.array(n.get("scale", [1, 1, 1]))
        from mathutils import Quaternion
        R = np.array(Quaternion((q[3], q[0], q[1], q[2])).to_matrix())
        M = np.eye(4)
        M[:3, :3] = R * s
        M[:3, 3] = t
        return M

    def mundo(i):
        if i in cache:
            return cache[i]
        M = local(nodes[i])
        if i in padre:
            M = mundo(padre[i]) @ M
        cache[i] = M
        return M

    return {n.get("name", str(i)): mundo(i) for i, n in enumerate(nodes)}


def agarres_gltf(ag, glb_path):
    """Anade a cada agarre `local_gltf` (pos + quat xyzw + matriz) en el espacio local del nodo del hueso del GLB exportado, y `error_hueso_m`
    (diferencia entre la posicion del nodo en el GLB y la de Blender convertida; debe ser ~0)."""
    nm = nodos_mundo(_leer_glb(glb_path))
    for k, a in ag.items():
        Hn = nm[a["hueso"]]
        Fg = C4 @ a["_F"]
        err = float(np.linalg.norm(Hn[:3, 3] - C3 @ a["_H"]))
        loc = np.linalg.inv(Hn) @ Fg
        # quitar escala residual del nodo (si la hubiera) para que quede una rotacion limpia
        Rl = loc[:3, :3]
        sc = np.linalg.norm(Rl, axis=0)
        Rl = Rl / sc
        q = Matrix(Rl.tolist()).to_quaternion()
        n_pal = loc[:3, :3] @ np.array([0, 0, 1.0]) * (1 if a["lado"] == "L" else -1)
        a["local_gltf"] = {"pos": [round(float(v), 5) for v in loc[:3, 3]], "quat_xyzw": [round(q.x, 6), round(q.y, 6), round(q.z, 6), round(q.w, 6)],
                           "matriz": [[round(float(v), 5) for v in r] for r in loc], "normal_palma": [round(float(v), 4) for v in _unit(n_pal)],
                           "escala_nodo": [round(float(v), 4) for v in sc]}
        a["error_hueso_m"] = round(err, 6)
    return ag


def limpiar(ag):
    return {k: {kk: vv for kk, vv in a.items() if not kk.startswith("_")} for k, a in ag.items()}
