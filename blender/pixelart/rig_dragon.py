"""Rig de plantilla 'dragon' (criatura alada de 4 patas) + animaciones procedurales, sobre un .blend simplificado.

Uso (Blender 5.x, en segundo plano):
  Blender -b -P rig_dragon.py -- --entrada dragon_pix.blend --salida dragon_rig.blend [opciones]

Entrada: .blend de simplificar.py con UNA malla (frente -Y, arriba Z, alas abiertas a los lados en X, cola hacia +Y).
Salida:  el mismo .blend con armature 'rig_dragon' + pesos + 4 acciones (24 fps, fake user): volar, avanzar, fuego (bucle),
         morir (sin bucle, acaba tendido en el suelo con las alas caidas a los lados; propiedad `loop`=False).
         El fuego de la accion `fuego` lo anade efecto_fuego.py (script aparte, sobre este .blend). Los frames se keyean uno por uno (24 fps) para que el muestreo de render_sprites sea exacto.

Analisis de la malla (solo geometria; sin rutas fijas; todo se puede forzar con argumentos):
  * alas   = vertices con |x| grande (> --ala-x * semienvergadura) y por encima de --ala-z del alto. Punta de ala = vertice
             mas lejano del hombro; codo y muneca a 38 % y 68 % del segmento hombro-punta (3 huesos por ala).
  * tronco = hombro (raiz del ala) y cadera (detras del tronco, atras ~ 55 % de la distancia hombro-pata trasera).
  * cuello/cabeza = vertices altos y centrados; 3 huesos de cuello + cabeza hasta el hocico (min y).
  * cola   = vertices bajos y atras / lejos del eje; linea central por distancia geodesica (Dijkstra por aristas) desde la
             cadera, 5 huesos de igual longitud.
  * patas  = 4 grupos de vertices al nivel del suelo (por y: delanteras/traseras, por x: L/R); 2 huesos por pata.
Huesos (prefijos L/R = lado -X / +X... ver nombres en la salida): cadera(raiz), columna1-3, cuello1-3, cabeza, cola1-5,
  ala_humero.L/.R, ala_antebrazo.L/.R, ala_punta.L/.R, pata_del_sup/inf.L/.R, pata_tra_sup/inf.L/.R.
Pesos: ARMATURE_AUTO (bone heat) y se valida (el torso no debe moverse al aletear). Si falla (membranas finas, malla no
  manifold) se calculan pesos por distancia a las capsulas de los huesos con mascaras por region (alas solo para vertices de
  ala, rampa en la raiz) y suavizado por vecindad.

Argumentos:
  --entrada BLEND  --salida BLEND            (obligatorios)
  --pesos auto|distancia|auto-o-distancia   (defecto auto-o-distancia)
  --ala-x F        umbral lateral de ala (fraccion de la semienvergadura, defecto 0.28)
  --ala-z F        z minima de ala (fraccion del alto desde el suelo, defecto 0.40)
  --altura-vuelo F elevacion de la cadera en vuelo en fraccion del alto (defecto 0.22)
  --prueba-pose DIR  renderiza vistas de poses de prueba (alas arriba/abajo) a DIR/pose_*.png y sale tras guardar
  --debug-json RUTA  vuelca vertices/huesos/regiones para dibujar el analisis
"""
import heapq
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse

import _comun as C

FPS = 24

# pose final de `morir` (grados): ala_* = elevacion de humero/antebrazo/punta respecto al reposo (negativo = cae),
# ala_sw = barrido hacia atras; el resto son giros del cuerpo, cuello, cabeza, cola y patas (sup, inf)
MORIR_DEF = dict(ala_h=-10, ala_a=-25, ala_p=-30, ala_sw=10, cuerpo_rx=4, cuerpo_ry=-12, cuerpo_rz=12,
                 cuello_rx=16, cuello_rz=-18, cabeza_rx=22, cabeza_rz=-12, cola_rx=-2, cola_rz=-14,
                 pata_del=(30, 70), pata_tra=(25, 60))


# ------------------------------------------------------------------ geometria
def malla_principal():
    ms = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    return max(ms, key=lambda o: len(o.data.vertices))


def aristas(me):
    a = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", a)
    return a.reshape(-1, 2)


def dijkstra(n, ed, v, semillas, permitido):
    """Distancia geodesica por aristas (solo por vertices permitidos) desde las semillas."""
    adj = [[] for _ in range(n)]
    for a, b in ed:
        if permitido[a] and permitido[b]:
            d = float(np.linalg.norm(v[a] - v[b]))
            adj[a].append((b, d))
            adj[b].append((a, d))
    dist = np.full(n, np.inf)
    h = []
    for s in semillas:
        dist[s] = 0.0
        h.append((0.0, int(s)))
    heapq.heapify(h)
    while h:
        d, u = heapq.heappop(h)
        if d > dist[u]:
            continue
        for w, l in adj[u]:
            nd = d + l
            if nd < dist[w]:
                dist[w] = nd
                heapq.heappush(h, (nd, w))
    return dist


def dist_segmento(p, a, b):
    """Distancia de cada punto de p (N,3) al segmento a-b."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


# ------------------------------------------------------------------ analisis
def analizar(v, ed, args):
    n = len(v)
    zmin, zmax = v[:, 2].min(), v[:, 2].max()
    H = zmax - zmin
    cx = (v[:, 0].min() + v[:, 0].max()) / 2
    semi = (v[:, 0].max() - v[:, 0].min()) / 2
    ax = np.abs(v[:, 0] - cx)
    L = {}  # landmarks

    # --- alas
    ala = (ax > args.ala_x * semi) & (v[:, 2] > zmin + args.ala_z * H)
    lado = np.where(v[:, 0] > cx, 1, -1)  # +1 = +X
    L["ala_mask"] = ala
    for s, nom in ((1, "R"), (-1, "L")):
        m = ala & (lado == s)
        pts = v[m]
        # raiz: vertices del ala mas cercanos al eje
        rx = np.sort(np.abs(pts[:, 0] - cx))[: max(20, len(pts) // 50)].mean()
        raiz = pts[np.abs(pts[:, 0] - cx) < rx + 0.04]
        r = raiz.mean(0)
        sh = np.array([cx + s * 0.55 * abs(r[0] - cx), r[1], r[2]])
        L["hombro." + nom] = sh
        tip = pts[np.argmax(np.linalg.norm(pts - sh, axis=1))]
        L["tip." + nom] = tip
        L["codo." + nom] = sh + 0.38 * (tip - sh)
        L["muneca." + nom] = sh + 0.68 * (tip - sh)
    shm = (L["hombro.R"] + L["hombro.L"]) / 2

    # --- cabeza / cuello
    alto_c = (ax < 0.12 * semi * 2) & (v[:, 2] > zmax - 0.2 * H)
    cab = v[alto_c]
    hocico = cab[np.argmin(cab[:, 1])]
    cab_c = cab.mean(0)
    L["cabeza_centro"] = cab_c
    L["hocico"] = hocico

    # --- patas: vertices al nivel del suelo
    bajo = (v[:, 2] < zmin + 0.07 * H) & (ax < 0.2 * semi * 2)
    # cola: bajo, no ala, y (detras del tronco o lejos del eje). Se define tras estimar la cadera.
    yb = v[bajo, 1]
    # separar delanteras/traseras por el hueco mayor de y entre los puntos bajos centrados
    ys = np.sort(yb)
    gap = np.argmax(np.diff(ys[len(ys) // 20: -len(ys) // 20 or None])) + len(ys) // 20
    ycorte = (ys[gap] + ys[gap + 1]) / 2
    L["ycorte_patas"] = ycorte
    patas = {}
    for fr, nf in ((True, "del"), (False, "tra")):
        for s, nom in ((-1, "L"), (1, "R")):
            m = bajo & ((v[:, 1] < ycorte) == fr) & (lado == s)
            if nf == "tra":
                m &= v[:, 1] < ycorte + 0.35 * H  # no coger la cola
            if m.sum() >= 5:
                patas[nf + "." + nom] = v[m].mean(0)
            else:
                patas[nf + "." + nom] = None  # se sintetiza espejando la del otro lado
    for nf in ("del", "tra"):
        for nom, otra in (("L", "R"), ("R", "L")):
            if patas[nf + "." + nom] is None:
                o = patas[nf + "." + otra]
                if o is None:
                    raise SystemExit("no encuentro las patas %s" % nf)
                p = o.copy()
                p[0] = 2 * cx - o[0]
                patas[nf + "." + nom] = p
                print("AVISO: pata %s.%s no existe en la malla (pose asimetrica); se sintetiza espejando %s" % (nf, nom, otra))
    L["patas"] = patas
    yf = np.mean([patas["del.L"][1], patas["del.R"][1]])
    yt = np.mean([patas["tra.L"][1], patas["tra.R"][1]])
    # --- cadera: sobre las patas traseras, algo por detras
    cad = np.array([cx, yt + 0.08 * H, zmin + 0.40 * H])
    # z de la cadera: altura media de los vertices del torso cerca de la cadera
    cerca = (np.abs(v[:, 1] - cad[1]) < 0.06) & (ax < 0.1) & (v[:, 2] > zmin + 0.2 * H) & (v[:, 2] < zmin + 0.55 * H)
    if cerca.sum() > 10:
        cad[2] = np.median(v[cerca, 2])
    L["cadera"] = cad
    pecho = np.array([cx, shm[1] - 0.02, shm[2] - 0.03])
    L["pecho"] = pecho

    # --- cola: region + geodesica
    cola = (v[:, 2] < zmin + 0.45 * H) & ~ala & ((v[:, 1] > cad[1] + 0.01) | (ax > 0.19)) & (v[:, 1] > ycorte)
    L["cola_mask"] = cola
    d_cad = np.linalg.norm(v - cad, axis=1)
    sem = np.where(cola)[0]
    sem = sem[np.argsort(d_cad[sem])[:15]]
    dist = dijkstra(n, ed, v, sem, cola)
    fin = np.isfinite(dist) & cola
    dmax = dist[fin].max()
    # eliminar atipicos del extremo: tomar el percentil 99.5
    dmax = np.percentile(dist[fin], 99.5)
    L["cola_largo"] = dmax
    puntos = [cad.copy()]
    for k in range(1, 6):
        a, b = dmax * (k - 0.5) / 5, dmax * (k + 0.5) / 5
        m = fin & (dist >= a) & (dist < b)
        puntos.append(v[m].mean(0) if m.sum() else puntos[-1] + np.array([0, 0.03, 0]))
    L["cola_pts"] = puntos
    L["cola_geo"] = dist
    return L


# ------------------------------------------------------------------ armature
def crear_armature(L, args):
    me_o = args.obj
    arm_d = bpy.data.armatures.new("rig_dragon")
    arm = bpy.data.objects.new("rig_dragon", arm_d)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_d.edit_bones
    huesos = {}  # nombre -> (cabeza, cola, padre)

    def add(nombre, a, b, padre=None):
        huesos[nombre] = (np.array(a, float), np.array(b, float), padre)

    cad, pecho = L["cadera"], L["pecho"]
    # columna: cadera -> pecho (3 tramos); cadera es el hueso raiz y cubre el primer tramo
    t = [cad + (pecho - cad) * k / 3 for k in range(4)]
    add("cadera", cad - (pecho - cad) * 0.0, t[1], None)
    add("columna1", t[1], t[2], "cadera")
    add("columna2", t[2], t[3], "columna1")
    # cuello: del pecho a la base de la cabeza (curva suave)
    cc, hoc = L["cabeza_centro"], L["hocico"]
    base_cab = np.array([cc[0], cc[1] + 0.35 * (cc[1] - hoc[1]), cc[2] - 0.10 * (cc[2] - pecho[2])])
    nb = pecho + np.array([0, 0, 0.35 * (base_cab[2] - pecho[2])]) * 0.0
    ncur = []
    for k in range(4):
        u = k / 3
        p = pecho * (1 - u) + base_cab * u
        p = p + np.array([0, -0.02 * math.sin(math.pi * u), 0])
        ncur.append(p)
    add("columna3", t[3], ncur[0], "columna2")
    add("cuello1", ncur[0], ncur[1], "columna3")
    add("cuello2", ncur[1], ncur[2], "cuello1")
    add("cuello3", ncur[2], ncur[3], "cuello2")
    add("cabeza", ncur[3], np.array([hoc[0], hoc[1], hoc[2]]), "cuello3")
    # cola
    cp = L["cola_pts"]
    prev = "cadera"
    for k in range(5):
        add("cola%d" % (k + 1), cp[k], cp[k + 1], prev)
        prev = "cola%d" % (k + 1)
    # alas
    for nom in ("L", "R"):
        sh, co, mu, ti = L["hombro." + nom], L["codo." + nom], L["muneca." + nom], L["tip." + nom]
        add("ala_humero." + nom, sh, co, "columna2")
        add("ala_antebrazo." + nom, co, mu, "ala_humero." + nom)
        add("ala_punta." + nom, mu, ti, "ala_antebrazo." + nom)
    # patas
    for nf, padre, ytop in (("del", "columna2", pecho), ("tra", "cadera", cad)):
        for nom, s in (("L", -1), ("R", 1)):
            pie = L["patas"][nf + "." + nom]
            alto = np.array([ytop[0] + 0.55 * (pie[0] - ytop[0]), ytop[1] + (0.0 if nf == "del" else 0.01), ytop[2] - 0.02])
            alto[0] = ytop[0] + 0.85 * (pie[0] - ytop[0]) if nf == "tra" else alto[0]
            med = (alto + pie) / 2 + np.array([0, -0.025 if nf == "del" else -0.035, 0.0])
            add("pata_%s_sup.%s" % (nf, nom), alto, med, padre)
            add("pata_%s_inf.%s" % (nf, nom), med, pie, "pata_%s_sup.%s" % (nf, nom))
    for nombre, (a, b, padre) in huesos.items():
        e = eb.new(nombre)
        e.head, e.tail = Vector(a), Vector(b)
        if (e.tail - e.head).length < 1e-4:
            e.tail = e.head + Vector((0, 0, 0.01))
    for nombre, (a, b, padre) in huesos.items():
        if padre:
            eb[nombre].parent = eb[padre]
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm, huesos


# ------------------------------------------------------------------ pesos
def pesos_distancia(obj, arm, huesos, v, ed, L, args):
    n = len(v)
    nombres = list(huesos.keys())
    nb = len(nombres)
    D = np.zeros((n, nb))
    for j, nm in enumerate(nombres):
        a, b, _ = huesos[nm]
        D[:, j] = dist_segmento(v, a, b)
    cx = L["cadera"][0]
    ala = L["ala_mask"]
    lado = np.where(v[:, 0] > cx, "R", "L")
    pos = np.zeros((n, nb))
    eps = 0.012
    for j, nm in enumerate(nombres):
        w = 1.0 / (D[:, j] + eps) ** 3.5
        if nm.startswith("ala_"):
            ok = lado == nm[-1]
            # rampa: 0 en el eje del hombro, 1 pasada la raiz del ala
            sh = L["hombro." + nm[-1]]
            dx = np.abs(v[:, 0] - sh[0])
            rampa = np.clip((np.abs(v[:, 0] - cx) - abs(sh[0] - cx) - 0.01) / 0.07, 0, 1)
            rampa = np.where(ala, np.maximum(rampa, 0.35), rampa)
            w = w * ok * rampa
        elif nm.startswith("pata_"):
            # las patas no deben tirar de vertices de ala ni de cola lejana
            w = w * (~ala)
            w = w * (D[:, j] < 0.22)
        elif nm.startswith("cola"):
            w = w * (~ala)
        elif nm.startswith("cuello") or nm == "cabeza":
            w = w * (~ala)
        pos[:, j] = w
    # normalizar quedandose con las 4 mayores
    idx = np.argsort(-pos, axis=1)[:, :4]
    W = np.zeros_like(pos)
    r = np.arange(n)[:, None]
    W[r, idx] = pos[r, idx]
    s = W.sum(1, keepdims=True)
    sin = (s[:, 0] < 1e-9)
    if sin.any():  # fallback: hueso mas cercano
        W[sin, np.argmin(D[sin], axis=1)] = 1.0
        s = W.sum(1, keepdims=True)
    W /= s
    # suavizado por vecindad (2 pasadas), conservando maximo 4 influencias
    A = ed[:, 0], ed[:, 1]
    for _ in range(2):
        acc = W.copy()
        cnt = np.ones(n)
        np.add.at(acc, A[0], W[A[1]])
        np.add.at(acc, A[1], W[A[0]])
        np.add.at(cnt, A[0], 1)
        np.add.at(cnt, A[1], 1)
        Wn = acc / cnt[:, None]
        # no mezclar alas con cuerpo mas alla de lo que ya tenian
        Wn = 0.5 * W + 0.5 * Wn
        idx = np.argsort(-Wn, axis=1)[:, :4]
        W2 = np.zeros_like(Wn)
        W2[r, idx] = Wn[r, idx]
        W = W2 / W2.sum(1, keepdims=True)
    for g in list(obj.vertex_groups):
        obj.vertex_groups.remove(g)
    vgs = [obj.vertex_groups.new(name=nm) for nm in nombres]
    for j in range(nb):
        for i in np.where(W[:, j] > 1e-3)[0]:
            vgs[j].add([int(i)], float(W[i, j]), "REPLACE")


def pesos_auto(obj, arm):
    for g in list(obj.vertex_groups):
        obj.vertex_groups.remove(g)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")


def asegurar_modifier(obj, arm):
    mods = [m for m in obj.modifiers if m.type == "ARMATURE"]
    if not mods:
        m = obj.modifiers.new("Armature", "ARMATURE")
    else:
        m = mods[0]
    m.object = arm
    obj.parent = arm


# ------------------------------------------------------------------ poses
def rest3(arm, nombre):
    return arm.data.bones[nombre].matrix_local.to_3x3()


def rotar(arm, nombre, rx=0.0, ry=0.0, rz=0.0):
    """Rotacion (grados) sobre ejes del ARMATURE (mundo) aplicada al hueso, expresada en su base de reposo."""
    pb = arm.pose.bones[nombre]
    A = Matrix.Rotation(math.radians(rz), 3, "Z") @ Matrix.Rotation(math.radians(ry), 3, "Y") @ Matrix.Rotation(math.radians(rx), 3, "X")
    M = rest3(arm, nombre)
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = (M.inverted() @ A @ M).to_quaternion()


def mover(arm, nombre, vec):
    pb = arm.pose.bones[nombre]
    M = rest3(arm, nombre)
    pb.location = M.inverted() @ Vector(vec)


def reset_pose(arm):
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)


def key_pose(arm, frame):
    for pb in arm.pose.bones:
        pb.keyframe_insert("rotation_quaternion", frame=frame)
        pb.keyframe_insert("location", frame=frame)


def ala_pose(arm, nom, elev_h=0.0, elev_a=0.0, elev_p=0.0, sw_h=0.0, sw_a=0.0, sw_p=0.0):
    """elev_*: grados que SUBE cada segmento respecto al reposo (acumulativo por la jerarquia). sw_*: barrido hacia atras."""
    s = 1 if nom == "R" else -1
    rotar(arm, "ala_humero." + nom, ry=-s * elev_h, rz=s * sw_h)
    rotar(arm, "ala_antebrazo." + nom, ry=-s * elev_a, rz=s * sw_a)
    rotar(arm, "ala_punta." + nom, ry=-s * elev_p, rz=s * sw_p)


def ease(t):
    return t * t * (3 - 2 * t)


def curva(keys, t):
    """keys: [(t,val)...] interpolacion suave por tramos."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            u = (t - t0) / max(t1 - t0, 1e-9)
            return v0 + (v1 - v0) * ease(u)
    return keys[-1][1]


ORDEN = ["volar", "avanzar", "fuego", "morir"]


def nueva_accion(arm, nombre):
    act = bpy.data.actions.new(nombre)
    act["orden"] = ORDEN.index(nombre) if nombre in ORDEN else 99  # render_sprites ordena por esto (teclas 1-9 de la demo)
    act.use_fake_user = True
    arm.animation_data_create()
    arm.animation_data.action = act
    reset_pose(arm)
    return act


# --- animaciones
def cuerpo_vuelo(arm, ph, L, p, extra_pitch=0.0, amp=1.0):
    """Aleteo + bob + cola + cuello + patas recogidas. ph en ciclos (0..1)."""
    w = 2 * math.pi * ph
    # alas: 0 = arriba del todo, 0.5 = abajo del todo
    up = math.cos(w)
    for nom in ("L", "R"):
        eh = p["h_off"] + p["h_amp"] * amp * math.cos(w)
        ea = p["a_amp"] * amp * math.cos(w - 2 * math.pi * 0.10)
        ep = p["p_amp"] * amp * math.cos(w - 2 * math.pi * 0.22)
        ala_pose(arm, nom, eh, ea, ep, sw_h=p["sw"] * (0.5 - 0.5 * up), sw_a=0.0, sw_p=0.0)
    # cuerpo: sube en la bajada de las alas (desfase de 0.08 ciclos)
    bob = p["bob"] * amp * (-math.cos(w - 2 * math.pi * 0.08))
    mover(arm, "cadera", (0, 0, p["hover"] + bob))
    pitch = extra_pitch + p["pitch"] * amp * math.sin(w - 2 * math.pi * 0.08)
    rotar(arm, "cadera", rx=pitch)
    # cola: onda que viaja hacia la punta
    for k in range(1, 6):
        ph_k = w - 0.9 * k
        rotar(arm, "cola%d" % k, rx=p["cola_pitch"] * math.sin(ph_k + 1.2) * (0.6 + 0.2 * k),
              rz=p["cola_yaw"] * math.sin(ph_k) * (0.5 + 0.25 * k))
    # cuello / cabeza: contrabalancea el cuerpo
    for k in range(1, 4):
        rotar(arm, "cuello%d" % k, rx=p["cuello_pitch"] * math.sin(w - 0.6 * k - 2 * math.pi * 0.08 + 0.5) - 0.0,
              rz=p["cuello_yaw"] * math.sin(w - 0.8 * k))
    rotar(arm, "cabeza", rx=-pitch * 0.6 + 4 * math.sin(w + 1.0))
    # patas recogidas
    for nom in ("L", "R"):
        rotar(arm, "pata_del_sup." + nom, rx=-p["pata_del"][0] + 5 * math.sin(w))
        rotar(arm, "pata_del_inf." + nom, rx=p["pata_del"][1])
        rotar(arm, "pata_tra_sup." + nom, rx=p["pata_tra"][0] + 6 * math.sin(w + 0.7))
        rotar(arm, "pata_tra_inf." + nom, rx=p["pata_tra"][1])


def anim_volar(arm, L, args, p):
    act = nueva_accion(arm, "volar")
    N = 20
    for i in range(N + 1):
        reset_pose(arm)
        cuerpo_vuelo(arm, i / N, L, p)
        key_pose(arm, 1 + i)
    return act


def anim_avanzar(arm, L, args, p):
    act = nueva_accion(arm, "avanzar")
    N = 16
    for i in range(N + 1):
        reset_pose(arm)
        cuerpo_vuelo(arm, i / N, L, dict(p, cola_yaw=p["cola_yaw"] * 0.4, cola_pitch=p["cola_pitch"] * 0.4,
                                         pata_tra=(p["pata_tra"][0] + 12, p["pata_tra"][1] + 10),
                                         h_off=p["h_off"] - 5, sw=p["sw"] * 1.5), extra_pitch=args.pitch_avanzar, amp=1.30)
        # cola estirada hacia atras: contrarresta la inclinacion y la levanta un poco
        for k in range(1, 6):
            rotar(arm, "cola%d" % k, rx=-args.pitch_avanzar * 0.35 + 2 * math.sin(2 * math.pi * i / N - 0.9 * k),
                  rz=3 * math.sin(2 * math.pi * i / N - 0.9 * k))
        # cuello extendido hacia delante
        for k in range(1, 4):
            rotar(arm, "cuello%d" % k, rx=7 + 4 * math.sin(2 * math.pi * i / N - 0.6 * k))
        key_pose(arm, 1 + i)
    return act


def anim_fuego(arm, L, args, p):
    act = nueva_accion(arm, "fuego")
    N = 20
    # k: -1 cuello atras (anticipacion), +1 golpe adelante, 0 neutro
    kc = [(0, 0.0), (7, -1.0), (10, 1.0), (13, 0.85), (N, 0.0)]
    for i in range(N + 1):
        reset_pose(arm)
        k = curva(kc, i)
        w = 2 * math.pi * i / N
        # alas abiertas y arriba, aleteo suave de sustentacion
        for nom in ("L", "R"):
            ala_pose(arm, nom, 18 + 10 * math.cos(w) - 6 * max(k, 0), 8 * math.cos(w - 0.6), 10 * math.cos(w - 1.3),
                     sw_h=0)
        bob = 0.02 * (-math.cos(w - 0.5))
        mover(arm, "cadera", (0, 0, p["hover"] + bob))
        rotar(arm, "cadera", rx=-4 * max(-k, 0) + 6 * max(k, 0))
        # anticipacion: cabeza atras y arriba; golpe: el hocico queda casi nivelado hacia delante (el chorro de
        # efecto_fuego.py sale por el eje de la cabeza; antes bajaba la cabeza en picado)
        for j in range(1, 4):
            rotar(arm, "cuello%d" % j, rx=(-17 * max(-k, 0) + p["fuego_cuello"] * max(k, 0)) * (0.8 + 0.2 * j))
        rotar(arm, "cabeza", rx=-30 * max(-k, 0) + p["fuego_cabeza"] * max(k, 0), rz=0)
        for j in range(1, 6):
            rotar(arm, "cola%d" % j, rx=-3 * k * j * 0.4, rz=8 * math.sin(w - 0.7 * j) * (0.5 + 0.2 * j))
        for nom in ("L", "R"):
            rotar(arm, "pata_del_sup." + nom, rx=-p["pata_del"][0])
            rotar(arm, "pata_del_inf." + nom, rx=p["pata_del"][1])
            rotar(arm, "pata_tra_sup." + nom, rx=p["pata_tra"][0])
            rotar(arm, "pata_tra_inf." + nom, rx=p["pata_tra"][1])
        key_pose(arm, 1 + i)
    return act


def anim_morir(arm, L, args, p, obj, zmin):
    """Cae girando un poco y acaba TENDIDO en el suelo: vientre abajo, alas extendidas y caidas a los lados (silueta
    legible, no plegadas), cuello y cabeza apoyados hacia un lado, cola curvada sobre el suelo."""
    act = nueva_accion(arm, "morir")
    act["loop"] = False  # accion sin bucle: se queda en la ultima pose (la leen render_sprites / godot_export)
    N = 24
    m = args.morir

    def pose_morir(i):
        t = i / (N - 1)
        reset_pose(arm)
        # alas: dejan de aletear y se extienden/caen a los lados (humero, antebrazo y punta bajan en abanico)
        f = ease(min(1, max(0, (t - 0.08) / 0.62)))
        for nom in ("L", "R"):
            ala_pose(arm, nom, p["h_off"] * (1 - f) + m["ala_h"] * f, m["ala_a"] * f, m["ala_p"] * f,
                     sw_h=m["ala_sw"] * f, sw_a=4 * f, sw_p=0)
        # cuerpo: ligero giro de lado y cabeceo en la caida
        g = ease(min(1, max(0, (t - 0.05) / 0.75)))
        rotar(arm, "cadera", rx=m["cuerpo_rx"] * g, ry=m["cuerpo_ry"] * g, rz=m["cuerpo_rz"] * g)
        for j in range(1, 4):
            rotar(arm, "cuello%d" % j, rx=m["cuello_rx"] * g, rz=m["cuello_rz"] * g)
        rotar(arm, "cabeza", rx=m["cabeza_rx"] * g, rz=m["cabeza_rz"] * g)
        for j in range(1, 6):
            rotar(arm, "cola%d" % j, rx=m["cola_rx"] * g, rz=m["cola_rz"] * g * (0.5 + 0.2 * j))
        for nom in ("L", "R"):
            rotar(arm, "pata_del_sup." + nom, rx=-p["pata_del"][0] * (1 - g) + m["pata_del"][0] * g)
            rotar(arm, "pata_del_inf." + nom, rx=p["pata_del"][1] * (1 - g) + m["pata_del"][1] * g)
            rotar(arm, "pata_tra_sup." + nom, rx=p["pata_tra"][0] * (1 - g) + m["pata_tra"][0] * g)
            rotar(arm, "pata_tra_inf." + nom, rx=p["pata_tra"][1] * (1 - g) + m["pata_tra"][1] * g)

    # altura final: lo mas bajo del CUERPO (sin las alas, que pueden caer por debajo) en la pose final = suelo
    pose_morir(N - 1)
    mover(arm, "cadera", (0, 0, 0))
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    z = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", z)
    zz = (z.reshape(-1, 3) @ np.array(obj.matrix_world)[:3, :3].T)[:, 2]
    zm = zz[~L["ala_mask"]].min()
    ev.to_mesh_clear()
    z_fin = zmin - zm
    for i in range(N):
        t = i / (N - 1)
        pose_morir(i)
        caida = min(1.0, t / 0.78)
        # gravedad: cae con aceleracion; rebote pequeno al final
        h = p["hover"] * (1 - caida * caida) + z_fin * caida * caida
        h += 0.03 * max(0.0, math.sin(math.pi * (t - 0.78) / 0.22)) if t > 0.78 else 0.0
        mover(arm, "cadera", (0, 0, h))
        key_pose(arm, 1 + i)
    return act


# ------------------------------------------------------------------ validacion de pesos
def mover_malla(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    a = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", a)
    ev.to_mesh_clear()
    return a.reshape(-1, 3)


def validar_pesos(obj, arm, v0, L, huesos):
    """Alas abajo (-70 grados): el torso no debe moverse; las puntas si. Devuelve (desp_torso_p95, desp_punta_media)."""
    reset_pose(arm)
    for nom in ("L", "R"):
        ala_pose(arm, nom, -70, -30, -30)
    bpy.context.view_layer.update()
    v1 = mover_malla(obj)
    reset_pose(arm)
    bpy.context.view_layer.update()
    d = np.linalg.norm(v1 - v0, axis=1)
    cad, pe = L["cadera"], L["pecho"]
    dd = np.array([dist_segmento(v0, cad, pe)]).ravel()
    torso = dd < 0.045
    ala = L["ala_mask"]
    ex = np.abs(v0[:, 0] - cad[0]) > 0.7 * (np.abs(v0[:, 0] - cad[0]).max())
    return float(np.percentile(d[torso], 95)), float(d[ala & ex].mean())


# ------------------------------------------------------------------ prueba de poses (render)
def render_pruebas(obj, arm, carpeta, L):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "SINGLE"
    sc.display.shading.single_color = (0.8, 0.25, 0.2)
    sc.view_settings.view_transform = "Standard"
    sc.render.film_transparent = False
    w = bpy.data.worlds.new("wp") if not sc.world else sc.world
    sc.world = w
    w.color = (0.85, 0.85, 0.85)
    sc.render.resolution_x = sc.render.resolution_y = 360
    cam = bpy.data.objects.new("cp", bpy.data.cameras.new("cp"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 1.9
    c = Vector((0, -0.05, 0.1))
    poses = {"reposo": (0, 0, 0), "arriba": (35, 20, 25), "abajo": (-70, -35, -35), "plegada": (-35, -25, -40)}
    os.makedirs(carpeta, exist_ok=True)
    for nom, (a, b, d) in poses.items():
        reset_pose(arm)
        for lado in ("L", "R"):
            sw = 55 if nom == "plegada" else 0
            ala_pose(arm, lado, a, b, d, sw_h=sw, sw_a=sw * 1.3, sw_p=sw * 0.7)
        bpy.context.view_layer.update()
        for vn, dvec in (("f", Vector((0, -1, 0.35))), ("q", Vector((1, -1, 0.7)))):
            cam.location = c + dvec.normalized() * 20
            cam.rotation_euler = (-dvec).to_track_quat("-Z", "Y").to_euler()
            sc.render.filepath = os.path.join(carpeta, "pose_%s_%s.png" % (nom, vn))
            bpy.ops.render.render(write_still=True)
    reset_pose(arm)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--pesos", default="auto-o-distancia", choices=["auto", "distancia", "auto-o-distancia"])
    ap.add_argument("--ala-x", type=float, default=0.28)
    ap.add_argument("--ala-z", type=float, default=0.40)
    ap.add_argument("--altura-vuelo", type=float, default=0.22)
    ap.add_argument("--pitch-avanzar", type=float, default=16.0)
    ap.add_argument("--fuego-cuello", type=float, default=7.0, help="cabeceo (grados/hueso) del cuello en el golpe de fuego")
    ap.add_argument("--fuego-cabeza", type=float, default=10.0, help="cabeceo de la cabeza en el golpe de fuego")
    ap.add_argument("--morir", default=None, help="JSON con parametros de la pose final de morir (ver MORIR_DEF)")
    ap.add_argument("--prueba-pose", default=None)
    ap.add_argument("--debug-json", default=None)
    args = C.args_tras_guiones(ap)
    args.morir = dict(MORIR_DEF, **(json.loads(args.morir) if args.morir else {}))
    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=args.entrada)
    obj = malla_principal()
    args.obj = obj
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # quitar rigs previos
    for o in [o for o in bpy.data.objects if o.type == "ARMATURE"]:
        bpy.data.objects.remove(o)
    obj.parent = None
    for m in [m for m in obj.modifiers if m.type == "ARMATURE"]:
        obj.modifiers.remove(m)
    me = obj.data
    n = len(me.vertices)
    a = np.empty(n * 3)
    me.vertices.foreach_get("co", a)
    v = a.reshape(-1, 3)
    ed = aristas(me)
    zmin, zmax = v[:, 2].min(), v[:, 2].max()
    H = zmax - zmin

    L = analizar(v, ed, args)
    print("analisis: H=%.3f semi=%.3f cadera=%s pecho=%s hocico=%s cola_largo=%.3f" % (
        H, (v[:, 0].max() - v[:, 0].min()) / 2, np.round(L["cadera"], 3), np.round(L["pecho"], 3), np.round(L["hocico"], 3),
        L["cola_largo"]))
    arm, huesos = crear_armature(L, args)
    asegurar_modifier(obj, arm)

    # pesos
    metodo = None
    if args.pesos in ("auto", "auto-o-distancia"):
        try:
            pesos_auto(obj, arm)
            asegurar_modifier(obj, arm)
            bpy.context.view_layer.update()
            sin = 0
            tot = np.zeros(n)
            for i, vv in enumerate(me.vertices):
                tot[i] = sum(g.weight for g in vv.groups)
            sin = int((tot < 1e-4).sum())
            dt, dp = validar_pesos(obj, arm, v, L, huesos)
            print("pesos AUTO: sin_peso=%d (%.2f%%) torso_p95=%.4f punta=%.3f" % (sin, 100 * sin / n, dt, dp))
            ok = sin < 0.005 * n and dt < 0.015 and dp > 0.15
            if ok:
                metodo = "auto"
            else:
                print("  -> AUTO no pasa la validacion")
        except Exception as e:
            print("pesos AUTO fallo:", e)
    if metodo is None:
        if args.pesos == "auto":
            raise SystemExit("pesos auto fallaron")
        pesos_distancia(obj, arm, huesos, v, ed, L, args)
        asegurar_modifier(obj, arm)
        bpy.context.view_layer.update()
        dt, dp = validar_pesos(obj, arm, v, L, huesos)
        print("pesos DISTANCIA: torso_p95=%.4f punta=%.3f" % (dt, dp))
        metodo = "distancia"

    # parametros de animacion (grados; exagerados para pixel art)
    p = dict(h_off=-14, h_amp=42, a_amp=30, p_amp=34, sw=10, bob=0.035, pitch=3.0, hover=args.altura_vuelo * H,
             cola_pitch=7, cola_yaw=9, cuello_pitch=5, cuello_yaw=4, pata_del=(48, 95), pata_tra=(38, 75),
             fuego_cuello=args.fuego_cuello, fuego_cabeza=args.fuego_cabeza)

    if args.prueba_pose:
        render_pruebas(obj, arm, args.prueba_pose, L)
    anim_volar(arm, L, args, p)
    anim_avanzar(arm, L, args, p)
    anim_fuego(arm, L, args, p)
    anim_morir(arm, L, args, p, obj, zmin)
    reset_pose(arm)
    arm.animation_data.action = bpy.data.actions["volar"]
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, 25
    sc.frame_set(1)

    if args.debug_json:
        json.dump({
            "v": np.round(v, 4).tolist(),
            "ala": L["ala_mask"].tolist(), "cola": L["cola_mask"].tolist(),
            "huesos": {k: [np.round(a, 4).tolist(), np.round(b, 4).tolist()] for k, (a, b, _) in huesos.items()},
            "ycorte": float(L["ycorte_patas"]),
        }, open(args.debug_json, "w"))
    bpy.ops.wm.save_as_mainfile(filepath=args.salida)
    print("OK %s metodo_pesos=%s huesos=%d %.1fs" % (args.salida, metodo, len(huesos), time.time() - t0))


main()
