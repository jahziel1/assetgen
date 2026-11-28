"""Semantica de un rig humanoide/criatura SIN nombres de hueso: que huesos se mueven en las acciones y que parte del cuerpo es cada
uno (solo geometria del rig). Modulo para Blender (bpy), lo usan `secundario.py` y `simplificar.py --zonas-rig`.

Sistema de coordenadas: el del armature (tras importar un GLB de assetgen: Z arriba, frente hacia -Y; ver --frente).

`analizar(arm, frente=-1)` devuelve un dict:
  mov        {hueso: True/False}   el hueso cambia de pose en alguna accion
  raiz       nombre del hueso raiz de la cadera
  columna    hueso alto del tronco (del que cuelgan hombros/cuello): el hueso que se mueve, con >= 4 hijos, mas alto
  region     {hueso: region}       tronco, pierna, brazo, ala, cola, cabeza, cuerno, tela (los huesos del tronco: 'tronco')
  cadenas    {region_raiz: [[huesos de la cadena principal], ...]}   (alas, cola, brazos, tela), cada cadena ordenada de raiz a punta
  ala_con_brazo  [(cadena_ala_animada, cadena_brazo_estatica), ...]   alas que el retarget humanoide animo como si fueran un brazo
                 y el brazo real que quedo sin animar (se traspasa la animacion; ver secundario.py)

Reglas (por cada rama que cuelga de la columna o de la cadera):
  * de la cadera: hacia atras (>0.12) -> cola; hacia abajo -> pierna; lo demas -> tela (faldon, colgantes).
  * de la columna: la rama mas centrada -> cabeza (sus huesos laterales y altos -> cuerno); si la punta queda por encima de la raiz y
    es lateral -> ala; si cuelga -> brazo.
"""
import fnmatch  # noqa: F401  (reservado)

import numpy as np
from mathutils import Vector


def cabeza_hueso(arm, nombre):
    return arm.matrix_world @ arm.data.bones[nombre].head_local


def hijos_mas_largo(b):
    """Cadena principal: sigue siempre al hijo cuyo subarbol es mas profundo."""
    def prof(x):
        return 1 + max([prof(c) for c in x.children] or [0])
    cad = [b]
    while cad[-1].children:
        cad.append(max(cad[-1].children, key=prof))
    return cad


def subarbol(b):
    out = [b]
    for c in b.children:
        out += subarbol(c)
    return out


def huesos_que_se_mueven(arm, acciones, paso=3, umbral=0.02):
    import bpy
    sc = bpy.context.scene
    mov = {b.name: False for b in arm.data.bones}
    arm.animation_data_create()
    previa = arm.animation_data.action
    for a in acciones:
        arm.animation_data.action = a
        f0, f1 = int(a.frame_range[0]), int(a.frame_range[1])
        for f in list(range(f0, f1 + 1, paso)) + [f1]:
            sc.frame_set(f)
            for pb in arm.pose.bones:
                if not mov[pb.name]:
                    if np.abs(np.array(pb.matrix_basis) - np.eye(4)).sum() > umbral:
                        mov[pb.name] = True
    arm.animation_data.action = previa
    return mov


def analizar(arm, acciones=None, frente=-1):
    """Ver docstring del modulo. `frente` = signo de Y hacia donde mira el personaje (-1 = -Y)."""
    import bpy
    acciones = list(acciones if acciones is not None else bpy.data.actions)
    mov = huesos_que_se_mueven(arm, acciones)
    bones = arm.data.bones
    raices = [b for b in bones if b.parent is None]
    raiz = max(raices, key=lambda b: len(subarbol(b)))
    H = {b.name: np.array(cabeza_hueso(arm, b.name)) for b in bones}
    cand = [b for b in bones if mov[b.name] and len(b.children) >= 4 and b != raiz]
    if not cand:
        cand = [b for b in bones if len(b.children) >= 3 and b != raiz]
    columna = max(cand, key=lambda b: H[b.name][2])
    c0 = H[raiz.name][0]
    hip = H[raiz.name]
    region = {b.name: "tronco" for b in bones}
    cadenas = {}
    ala_animada = []

    def marca(rama, reg):
        for x in subarbol(rama):
            region[x.name] = reg

    def punta(rama):
        sub = subarbol(rama)
        return max(sub, key=lambda x: np.linalg.norm(H[x.name] - H[rama.name]))

    # tronco: raiz -> columna
    ruta, x = [], columna
    while x is not None:
        ruta.append(x)
        x = x.parent
    en_tronco = {x.name for x in ruta}
    # ramas que cuelgan de la cadera (y de los huesos del tronco entre cadera y columna)
    for padre in ruta:
        ramas = [c for c in padre.children if c.name not in en_tronco]
        if padre == columna:
            continue
        for r in ramas:
            p = punta(r)
            d = H[p.name] - H[r.name]
            atras = -frente * (H[p.name][1] - hip[1])
            if atras > 0.12 and H[p.name][2] < H[columna.name][2]:
                reg = "cola"
            elif d[2] < -0.1:
                reg = "pierna"
            else:
                reg = "tela"
            marca(r, reg)
            if reg in ("cola", "tela"):
                cadenas.setdefault(reg, []).append([x.name for x in hijos_mas_largo(r)])
    # ramas de la columna
    ramas = [c for c in columna.children]
    cab = min(ramas, key=lambda r: abs(H[r.name][0] - c0)) if ramas else None
    marca_cabeza = {}
    for r in ramas:
        if r is cab:
            marca(r, "cabeza")
            for x in subarbol(r):
                if abs(H[x.name][0] - c0) > 0.03 and H[x.name][2] >= H[r.name][2] + 0.1:
                    region[x.name] = "cuerno"
            continue
        p = punta(r)
        d = H[p.name] - H[r.name]
        lat = abs(H[p.name][0] - c0)
        reg = "ala" if (d[2] > 0.05 and lat > 0.1) else "brazo"
        marca(r, reg)
        cad = [x.name for x in hijos_mas_largo(r)]
        cadenas.setdefault(reg, []).append(cad)
    # alas animadas por el retarget como brazos: ala con huesos que se mueven cuyo espejo es un ala estatica
    alas = cadenas.get("ala", [])
    brazos = cadenas.get("brazo", [])
    for ca in alas:
        if all(mov[n] for n in ca):
            lado = np.sign(H[ca[-1]][0] - c0)
            # brazo estatico del mismo lado (todos sus huesos sin moverse salvo quiza el primero)
            for cb in brazos:
                est = [n for n in cb if not mov[n]]
                if len(est) >= len(ca) - 1 and np.sign(H[cb[-1]][0] - c0) == lado and len(cb) >= 2:
                    # la cadena brazo del retarget puede incluir la clavicula (que se mueve): quedarse con la parte estatica
                    ala_animada.append((ca, est[:len(ca)]))
    return {"mov": mov, "raiz": raiz.name, "columna": columna.name, "region": region, "cadenas": cadenas,
            "ala_con_brazo": ala_animada, "centro_x": float(c0)}
