"""Movimiento secundario (alas, cola, faldones) para rigs cuyo retarget humanoide NO anima esos huesos. Generico: no usa nombres de hueso.

Uso (Blender 5.x, en segundo plano), sobre el .blend de simplificar.py (armature + acciones) o directamente un GLB:
  Blender -b -P secundario.py -- --entrada modelo.blend --salida modelo_sec.blend [opciones]

Que hace (ver semantica_rig.py para la clasificacion de huesos):
  1. Detecta que huesos NO cambian de pose en ninguna accion y los clasifica por posicion: alas (ramas laterales altas que parten
     del hombro), cola (detras y abajo de la cadera), faldones/colgantes (delante, abajo) y cabeza/cuernos (no se tocan).
  2. Alas mal animadas: si el retarget humanoide metio la animacion de un brazo en los huesos de un ala (ala animada, brazo real
     quieto), se TRASPASA esa animacion al brazo (delta de rotacion en el espacio del armature) y el ala pasa a la animacion
     secundaria. Se desactiva con --no-traspasar.
  3. Anade, en cada accion y en cada frame entero (keys uno por uno), rotaciones SOBRE la pose existente de esos huesos
     (valores en grados, exagerados a proposito: es pixel art). El tipo de accion sale del nombre (idle/reposo, walk/caminar,
     run/correr, attack|sword|golpe, death|morir); otro nombre = reposo.
       reposo:   alas respiran lento (1 ciclo), cola ondula suave, faldon se mece
       caminar:  alas rebotan 2 veces por ciclo y se echan un poco atras; cola barre de lado; faldon se mece
       correr:   alas mas rapidas y plegadas atras, cola alzada con onda de 2 ciclos
       golpe:    alas bajan en la anticipacion y se abren/aletean en el golpe (el golpe = frame de mayor velocidad angular total,
                 o --golpe FRAME), la cola azota en sentido contrario con onda amortiguada
       morir:    alas se pliegan hacia abajo y atras al caer, la cola queda floja
     Tambien fija en cada accion las propiedades `orden` (reposo, caminar, correr, golpe, morir) y `loop` (no para golpe ni morir) que
     lee render_sprites.py, si no estaban ya.
     Cada hueso de una cadena rota un poco mas y con desfase respecto al anterior (onda), para que no se mueva como un bloque.

Argumentos:
  --entrada BLEND|GLB   --salida BLEND            (obligatorios)
  --amp-ala F  --amp-cola F  --amp-tela F         escala de las amplitudes (defecto 1.0)
  --abrir-ala G         grados extra que se abren las alas hacia los lados (en TODA la cadena, reparto 1/n por hueso), para que de frente
                        se vean como alas y no de canto; se aplica a todas las acciones salvo muerte (en correr, 60 %). Defecto 0.
  --elevar-ala G        grados extra de subida de las alas (misma idea; defecto 0). Signo negativo = a la inversa.
  --golpe FRAME         frame del golpe en las acciones de ataque (defecto: automatico)
  --frente +Y|-Y        hacia donde mira el modelo en el armature (defecto -Y, como importa un GLB de assetgen)
  --no-traspasar        no traspasa la animacion del brazo metida en el ala
  --renombrar a=b,c=d   renombra acciones al terminar (por ejemplo Idle_Loop=reposo,Walk_Loop=caminar), p.ej. para nombres en espanol en Godot
  --reporte JSON        resumen (huesos por region, golpe detectado, etc.)
"""
import json
import math
import os
import re
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse

import _comun as C
import semantica_rig as S


def tipo_accion(nombre):
    n = nombre.lower()
    if re.search(r"death|die|morir|muerte|dead", n):
        return "muerte"
    if re.search(r"attack|sword|golpe|ataque|slash|punch|hit|strike", n):
        return "golpe"
    if re.search(r"run|correr|sprint", n):
        return "correr"
    if re.search(r"walk|caminar|avanzar", n):
        return "caminar"
    return "reposo"


def liso(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def g(t, c, s):
    return math.exp(-((t - c) / s) ** 2)


# ---------------------------------------------------------------- curvas (grados) por tipo de accion y hueso de la cadena
ABRIR_ALA = 0.0  # grados extra de apertura lateral (se fija desde --abrir-ala)
ELEVAR_ALA = 0.0


def ala(tipo, f, f0, f1, golpe, i, n):
    """(subida, atras) en grados del hueso i de n de un ala; subida>0 = el ala sube."""
    ph = (f - f0) / max(1, f1 - f0)
    lag = 0.07 * i
    w = 2 * math.pi
    if tipo == "reposo":
        up, back = 9 * math.sin(w * (ph - lag)), 3 * math.sin(w * (ph - lag) + 1.0) + 2
    elif tipo == "caminar":
        up, back = 8 * math.sin(2 * w * (ph - lag) + 0.6), 6 + 3 * math.sin(w * ph)
    elif tipo == "correr":
        up, back = 14 * math.sin(2 * w * (ph - lag) + 0.6) - 6, 16 + 4 * math.sin(2 * w * ph)
    elif tipo == "golpe":
        tt = f - golpe - 1.5 * i
        up = (-16 * g(tt, -9, 5) + 52 * g(tt, 2, 6) + (14 * math.exp(-tt / 11) * math.sin(w * tt / 9) if tt > 0 else 0))
        back = 8 * g(tt, 2, 9)
    else:  # muerte
        s = liso((ph - 0.18 - 0.05 * i) / 0.55)
        up, back = -50 * s + 6 * g(ph, 0.15, 0.08), 14 * s
    fr = [0.7, 0.6, 0.7] if n == 3 else list(np.linspace(0.7, 0.6, n))
    k = fr[i] if i < len(fr) else 0.6
    ex = 0.0 if tipo == "muerte" else (0.6 if tipo == "correr" else 1.0)
    return up * k + ELEVAR_ALA * ex / n, back * k - ABRIR_ALA * ex / n


def cola(tipo, f, f0, f1, golpe, i, n):
    """(guiñada, cabeceo) en grados del hueso i de n de la cola; cabeceo>0 = sube."""
    ph = (f - f0) / max(1, f1 - f0)
    w = 2 * math.pi
    a = 0.5 + 0.2 * i
    if tipo == "reposo":
        yaw, pit = 5 * math.sin(w * (ph - 0.12 * i)), 1.5 * math.sin(w * (ph - 0.1 * i) + 1)
    elif tipo == "caminar":
        yaw, pit = 9 * math.sin(w * (ph - 0.1 * i) + 0.8), 1.5 * math.sin(2 * w * ph)
    elif tipo == "correr":
        yaw, pit = 8 * math.sin(2 * w * (ph - 0.1 * i)), 3 + 2 * math.sin(2 * w * (ph - 0.1 * i) + 1)
    elif tipo == "golpe":
        tt = f - golpe - 2 * i
        yaw = -22 * g(tt, 0, 6) + (14 * math.exp(-tt / 12) * math.sin(w * tt / 12 - 0.6 * i) if tt > 0 else 0)
        pit = 6 * g(tt, 0, 8)
    else:
        s = liso((ph - 0.15 - 0.03 * i) / 0.6)
        yaw, pit = 14 * s + 3 * math.sin(w * ph * 2 - i), -6 * s
    return yaw * a, pit * (0.4 + 0.15 * i)


def tela(tipo, f, f0, f1, golpe, i, n):
    """Cabeceo (grados) del hueso i de n de un faldon/colgante."""
    ph = (f - f0) / max(1, f1 - f0)
    w = 2 * math.pi
    if tipo == "reposo":
        return 4 * math.sin(w * (ph - 0.15 * i))
    if tipo == "caminar":
        return 10 * math.sin(2 * w * (ph - 0.12 * i))
    if tipo == "correr":
        return 12 + 8 * math.sin(2 * w * (ph - 0.12 * i))
    if tipo == "golpe":
        tt = f - golpe - 2 * i
        return 20 * g(tt, 1, 5) + (8 * math.exp(-tt / 9) * math.sin(w * tt / 8) if tt > 0 else 0)
    return 6 * liso((ph - 0.2) / 0.5)


# ---------------------------------------------------------------- cadenas
def aplicar_cadena(arm, nombres, P_padre, deltas):
    """deltas[i]: matriz 3x3 de rotacion (espacio del armature) que se aplica sobre la pose heredada del hueso i. Devuelve [cuaternion
    local (rotation_quaternion) por hueso] y la pose final (ultimo)."""
    P = P_padre
    qs = []
    for nm, D in zip(nombres, deltas):
        b = arm.data.bones[nm]
        rest_p = b.parent.matrix_local if b.parent else Matrix.Identity(4)
        pose0 = P @ rest_p.inverted() @ b.matrix_local
        R0 = pose0.to_3x3().normalized()
        Rd = D @ R0
        qs.append((R0.inverted() @ Rd).to_quaternion())
        t = pose0.translation.copy()
        P = Rd.to_4x4()
        P.translation = t
    return qs


def aplicar_absoluta(arm, nombres, P_padre, rots):
    """Como aplicar_cadena pero cada hueso recibe una rotacion ABSOLUTA del armature (3x3) para su pose."""
    P = P_padre
    qs = []
    for nm, Rd in zip(nombres, rots):
        b = arm.data.bones[nm]
        rest_p = b.parent.matrix_local if b.parent else Matrix.Identity(4)
        pose0 = P @ rest_p.inverted() @ b.matrix_local
        R0 = pose0.to_3x3().normalized()
        qs.append((R0.inverted() @ Rd).to_quaternion())
        t = pose0.translation.copy()
        P = Rd.to_4x4()
        P.translation = t
    return qs


def Rz(a):
    return Matrix.Rotation(math.radians(a), 3, "Z")


def Ry(a):
    return Matrix.Rotation(math.radians(a), 3, "Y")


def Rx(a):
    return Matrix.Rotation(math.radians(a), 3, "X")


def fcurves_de(act):
    """Lista de (contenedor, fcurve) de una accion (API con capas de 5.x o antigua)."""
    out = []
    if hasattr(act, "layers"):
        for ly in act.layers:
            for st in ly.strips:
                for cb in getattr(st, "channelbags", []):
                    out += [(cb, fc) for fc in cb.fcurves]
        return out
    return [(act.fcurves, fc) for fc in act.fcurves]


def quitar_huesos(act, huesos):
    pref = tuple('pose.bones["%s"]' % h for h in huesos)
    n = 0
    for cont, fc in fcurves_de(act):
        if fc.data_path.startswith(pref):
            (cont.fcurves if hasattr(cont, "fcurves") else cont).remove(fc)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--amp-ala", type=float, default=1.0)
    ap.add_argument("--amp-cola", type=float, default=1.0)
    ap.add_argument("--amp-tela", type=float, default=1.0)
    ap.add_argument("--abrir-ala", type=float, default=0.0)
    ap.add_argument("--elevar-ala", type=float, default=0.0)
    ap.add_argument("--golpe", type=float, default=None)
    ap.add_argument("--frente", default="-Y")
    ap.add_argument("--no-traspasar", action="store_true")
    ap.add_argument("--renombrar", default=None)
    ap.add_argument("--reporte", default=None)
    args = C.args_tras_guiones(ap)
    t0 = time.time()
    global ABRIR_ALA, ELEVAR_ALA
    ABRIR_ALA, ELEVAR_ALA = args.abrir_ala, args.elevar_ala
    if args.entrada.lower().endswith((".glb", ".gltf")):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=args.entrada)
        for o in list(bpy.data.objects):
            if o.type == "MESH" and len(o.data.vertices) < 100 and not o.parent:
                bpy.data.objects.remove(o)
    else:
        bpy.ops.wm.open_mainfile(filepath=args.entrada)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    acciones = [a for a in bpy.data.actions]
    if not acciones:
        raise SystemExit("secundario: el .blend no tiene acciones")
    sem = S.analizar(arm, acciones, frente=-1 if args.frente.strip() in ("-Y", "-y") else 1)
    cad = sem["cadenas"]
    print("columna", sem["columna"], "raiz", sem["raiz"])
    for k, v in cad.items():
        print("  cadenas", k, v)
    print("  ala animada como brazo:", sem["ala_con_brazo"])
    malla_ocultar = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in malla_ocultar:
        o.hide_viewport = True  # el calculo no necesita evaluar la malla
    arm.animation_data_create()
    sc = bpy.context.scene
    traspasos = [] if args.no_traspasar else sem["ala_con_brazo"]
    alas_mal = {tuple(ca) for ca, _ in traspasos}
    c0 = sem["centro_x"]
    H = {b.name: arm.matrix_world @ b.head_local for b in arm.data.bones}
    rep = {"region": {r: [k for k, v in sem["region"].items() if v == r] for r in set(sem["region"].values())},
           "cadenas": cad, "traspasos": [[a, b] for a, b in traspasos], "acciones": {}}

    for act in acciones:
        tipo = tipo_accion(act.name)
        f0, f1 = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
        arm.animation_data.action = act
        frames = list(range(f0, f1 + 1))
        # fase 1: leer pose del padre de cada cadena, poses de origen del traspaso y velocidad total (para el golpe)
        raices = []
        for r in ("ala", "cola", "tela"):
            for ch in cad.get(r, []):
                raices.append((r, ch))
        padres = {}
        src = {}
        vel = []
        prev = None
        for f in frames:
            sc.frame_set(f)
            for r, ch in raices:
                p = arm.data.bones[ch[0]].parent
                padres[(ch[0], f)] = arm.pose.bones[p.name].matrix.copy() if p else Matrix.Identity(4)
            src[f] = []
            for ca, cb in traspasos:
                p = arm.data.bones[cb[0]].parent
                padres[(cb[0], f)] = arm.pose.bones[p.name].matrix.copy() if p else Matrix.Identity(4)
                rots = []
                for n_s, n_d in zip(ca, cb):
                    Rp = arm.pose.bones[n_s].matrix.to_3x3().normalized()
                    Rr = arm.data.bones[n_s].matrix_local.to_3x3().normalized()
                    Rrd = arm.data.bones[n_d].matrix_local.to_3x3().normalized()
                    rots.append((Rp @ Rr.inverted()) @ Rrd)
                src[f].append(rots)
            qs = {pb.name: pb.rotation_quaternion.copy() for pb in arm.pose.bones if sem["mov"][pb.name]}
            if prev is not None:
                vel.append(sum(2 * math.acos(min(1.0, abs(qs[k].dot(prev[k])))) for k in qs))
            else:
                vel.append(0.0)
            prev = qs
        v = np.convolve(np.array(vel), np.ones(3) / 3, mode="same")
        lo = f0 + int(0.15 * (f1 - f0))
        golpe = args.golpe if args.golpe is not None else float(frames[max(range(len(frames)), key=lambda i: v[i] if frames[i] >= lo else -1)])
        # fase 2: quitar las curvas que se sustituyen y escribir las nuevas
        quitar = [n for ca, cb in traspasos for n in list(ca) + list(cb)]
        if quitar:
            quitar_huesos(act, quitar)
        nk = 0
        for f in frames:
            sc.frame_set(f)
            res = {}  # hueso -> quaternion
            for ch in cad.get("ala", []):
                lado = -1 if H[ch[-1]][0] < c0 else 1
                n = len(ch)
                D = []
                for i in range(n):
                    up, back = ala(tipo, f, f0, f1, golpe, i, n)
                    D.append(Rz(lado * back * args.amp_ala) @ Ry(-lado * up * args.amp_ala))
                for nm, q in zip(ch, aplicar_cadena(arm, ch, padres[(ch[0], f)], D)):
                    res[nm] = q
            for ch in cad.get("cola", []):
                n = len(ch)
                D = []
                for i in range(n):
                    yaw, pit = cola(tipo, f, f0, f1, golpe, i, n)
                    D.append(Rz(yaw * args.amp_cola) @ Rx(pit * args.amp_cola))
                for nm, q in zip(ch, aplicar_cadena(arm, ch, padres[(ch[0], f)], D)):
                    res[nm] = q
            for ch in cad.get("tela", []):
                n = len(ch)
                D = [Rx(tela(tipo, f, f0, f1, golpe, i, n) * args.amp_tela) for i in range(n)]
                for nm, q in zip(ch, aplicar_cadena(arm, ch, padres[(ch[0], f)], D)):
                    res[nm] = q
            for (ca, cb), rots in zip(traspasos, src[f]):
                for nm, q in zip(cb, aplicar_absoluta(arm, cb, padres[(cb[0], f)], rots)):
                    res[nm] = q
            for nm, q in res.items():
                pb = arm.pose.bones[nm]
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = q
                pb.keyframe_insert("rotation_quaternion", frame=f)
                nk += 1
        # propiedades que lee render_sprites.py: orden de las acciones y si hacen bucle
        if "orden" not in act:
            act["orden"] = {"reposo": 0, "caminar": 1, "correr": 2, "golpe": 3, "muerte": 4}[tipo]
        if "loop" not in act:
            act["loop"] = tipo in ("reposo", "caminar", "correr")
        rep["acciones"][act.name] = {"tipo": tipo, "frames": [f0, f1], "golpe": golpe, "keys": nk}
        print("accion %-14s tipo %-8s frames %d-%d golpe %.0f keys %d" % (act.name, tipo, f0, f1, golpe, nk))
    for o in malla_ocultar:
        o.hide_viewport = False
    if args.renombrar:
        for par in args.renombrar.split(","):
            a_, _, b_ = par.partition("=")
            if a_ in bpy.data.actions and b_:
                bpy.data.actions[a_].name = b_
    sc.frame_set(0)
    arm.animation_data.action = acciones[0]
    for a in acciones:
        a.use_fake_user = True
    bpy.ops.wm.save_as_mainfile(filepath=args.salida, compress=True)
    rep["segundos"] = round(time.time() - t0, 1)
    json.dump(rep, open(args.reporte or os.path.splitext(args.salida)[0] + "_secundario.json", "w"), indent=1)
    print("OK", args.salida, "%.1fs" % rep["segundos"])


main()
