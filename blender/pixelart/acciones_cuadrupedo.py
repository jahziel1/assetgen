"""Acciones de CUADRUPEDO (rig de Quaternius "Ultimate Animated Animals" tras `retarget_animal.py`), GENERICAS: construye acciones nuevas del .blend a
partir de poses de los clips que ya trae el rig (Idle_Loop, Walk_Loop, Gallop_Loop, Attack, Gallop_Jump, Jump_ToIdle, Idle_HitReact1, Death...). Es el
equivalente de `acciones_extra.py` (que solo entiende bipedos/criaturas con brazos) para perros, lobos, zorros, caballos...

Uso (Blender 5.x), igual que acciones_extra.py (assetgen lo corre solo con `acciones_extra_script: acciones_cuadrupedo.py` en el yaml de sprites):
  Blender -b -P acciones_cuadrupedo.py -- --entrada sec.blend --salida sec_extra.blend --acciones reposo,caminar,... --params '{...}'
  --listar: imprime las acciones (clips) del .blend, sus frames y los huesos, y sale.

Cada accion se define en `--params` (JSON, obligatorio; no hay valores por defecto: cada animal/enemigo decide sus poses):
  {"salto": {"orden": 4, "loop": false,
             "frames": [0, 3, 9, 12, 16, 22, 27], "duraciones": [1, 4, 1, 2, 2, 5, 2],     # frames de la accion NUEVA (donde quedan las poses) y su duracion en 1/fps (informativo)
             "poses": [{"clip": "Jump_ToIdle", "frame": 6,                                  # pose base: la del clip en ese frame
                        "mezcla": [{"clip": "Idle_2_HeadLow_Loop", "frame": 30, "huesos": ["Neck", "Head", "Ear"]}],   # huesos (por prefijo de nombre) tomados de OTRA pose
                        "mod": {"Body": {"loc": [0, 0, -0.04]}, "Neck1": {"rot": [10, 0, 0], "esc": [1, 1.2, 1]}}},  # ajuste local: loc en m (marco del hueso), rot en grados (Euler XYZ local), esc = escala (numero o [x,y,z]; el hueso mide en y)
                       ...]},
   "reposo": {"copiar": "Idle_Loop", "loop": true}}                                         # copiar = duplicar un clip entero con otro nombre (sin tocar sus frames)
`_global`: {"mod": {...}} se suma al `mod` de TODAS las poses (exageracion mitica: espalda arqueada, patas finas, cuello largo... igual en cada frame; con eso un `copiar` se hornea frame a frame).
`frames`/`poses`/`duraciones` deben tener la misma longitud. Las poses se hornean (rotacion, posicion y escala de TODOS los huesos, tambien los objetivos de IK) en
la accion nueva, asi que no dependen de que el clip fuente siga en el .blend. `orden` y `loop` son las propiedades que lee render_sprites.py.
"""
import argparse
import json
import os
import sys

import bpy
from mathutils import Euler, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C


def asignar(arm, act):
    ad = arm.animation_data_create()
    for t in list(ad.nla_tracks):
        ad.nla_tracks.remove(t)
    ad.action = act
    if hasattr(ad, "action_slot") and getattr(act, "slots", None):
        try:
            ad.action_slot = act.slots[0]
        except Exception:
            pass


def leer_pose(arm, clip, frame):
    """{hueso: (quat, loc, escala)} de la accion `clip` evaluada en `frame`."""
    act = bpy.data.actions.get(clip)
    if act is None:
        raise SystemExit(f"acciones_cuadrupedo: no existe el clip '{clip}' (disponibles: {sorted(a.name for a in bpy.data.actions)})")
    asignar(arm, act)
    bpy.context.scene.frame_set(int(frame))
    bpy.context.view_layer.update()
    out = {}
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        out[pb.name] = [pb.rotation_quaternion.copy(), pb.location.copy(), pb.scale.copy()]
    return out


def mezclar_mod(a, b):
    """Suma dos diccionarios `mod` (por hueso: rot y loc se suman, esc se multiplica)."""
    out = {n: dict(m) for n, m in (a or {}).items()}
    for n, m in (b or {}).items():
        o = out.setdefault(n, {})
        for k, v in m.items():
            if k not in o:
                o[k] = v
            elif k == "esc":
                x = o[k] if isinstance(o[k], (list, tuple)) else [o[k]] * 3
                y = v if isinstance(v, (list, tuple)) else [v] * 3
                o[k] = [x[i] * y[i] for i in range(3)]
            else:
                o[k] = [o[k][i] + v[i] for i in range(3)]
    return out


GLOBAL_MOD = {}     # `_global.mod` de los params: se suma al `mod` de CADA pose de CADA accion (exageracion del personaje, igual en todos los frames)


def construir_pose(arm, spec):
    spec = dict(spec, mod=mezclar_mod(GLOBAL_MOD, spec.get("mod")))
    pose = leer_pose(arm, spec["clip"], spec["frame"])
    for mz in spec.get("mezcla", []):
        otra = leer_pose(arm, mz["clip"], mz["frame"])
        pref = tuple(mz["huesos"])
        k = float(mz.get("peso", 1.0))
        for n, (q, l, s) in otra.items():
            if n.startswith(pref):
                q0, l0, s0 = pose[n]
                pose[n] = [q0.slerp(q, k), l0.lerp(l, k), s0.lerp(s, k)]
    for n, m in spec.get("mod", {}).items():
        if n not in pose:
            raise SystemExit(f"acciones_cuadrupedo: 'mod' pide el hueso '{n}', que no existe")
        q, l, s = pose[n]
        if "rot" in m:
            q = q @ Euler([x * 3.14159265358979 / 180 for x in m["rot"]], "XYZ").to_quaternion()
        if "loc" in m:
            l = l + Vector(m["loc"])
        if "esc" in m:
            e = m["esc"] if isinstance(m["esc"], (list, tuple)) else [m["esc"]] * 3
            s = Vector((s.x * e[0], s.y * e[1], s.z * e[2]))
        pose[n] = [q, l, s]
    return pose


def construir(arm, nombre, P, orden):
    if "copiar" in P and not (GLOBAL_MOD or P.get("mod") or P.get("mezcla")):
        src = bpy.data.actions.get(P["copiar"])
        if src is None:
            raise SystemExit(f"acciones_cuadrupedo: '{nombre}': no existe el clip '{P['copiar']}'")
        act = src.copy()
        act.name = nombre
    else:
        if "copiar" in P:       # copia con ajustes: se hornea frame a frame (mismos frames que el clip)
            src = bpy.data.actions.get(P["copiar"])
            if src is None:
                raise SystemExit(f"acciones_cuadrupedo: '{nombre}': no existe el clip '{P['copiar']}'")
            f0, f1 = int(round(src.frame_range[0])), int(round(src.frame_range[1]))
            fr = list(range(f0, f1 + 1))
            po = [{"clip": P["copiar"], "frame": f, "mezcla": P.get("mezcla", []), "mod": P.get("mod", {})} for f in fr]
        else:
            fr, po = P["frames"], P["poses"]
        if len(fr) != len(po) or ("duraciones" in P and len(P["duraciones"]) != len(fr)):
            raise SystemExit(f"acciones_cuadrupedo: '{nombre}': frames, poses y duraciones deben tener la misma longitud")
        poses = [construir_pose(arm, p) for p in po]     # se leen TODAS antes de crear la accion (los clips fuente siguen intactos)
        act = bpy.data.actions.new(nombre)
        asignar(arm, act)
        for f, pose in zip(fr, poses):
            for pb in arm.pose.bones:
                q, l, s = pose[pb.name]
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion, pb.location, pb.scale = q, l, s
                pb.keyframe_insert("rotation_quaternion", frame=f)
                pb.keyframe_insert("location", frame=f)
                pb.keyframe_insert("scale", frame=f)
        # entre poses clave el render solo toma los frames explicitos
        for fc in (getattr(act, "fcurves", None) or []):
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    act["orden"] = P.get("orden", orden)
    act["loop"] = bool(P.get("loop", False))
    act.use_fake_user = True
    return act


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", default=None)
    ap.add_argument("--acciones", default="")
    ap.add_argument("--frente", type=float, default=-1)      # compat con acciones_extra.py (no se usa)
    ap.add_argument("--params", default=None, help="JSON {accion: definicion}")
    ap.add_argument("--listar", action="store_true")
    args = C.args_tras_guiones(ap)
    bpy.ops.wm.open_mainfile(filepath=args.entrada)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    if args.listar:
        for a in bpy.data.actions:
            print("accion", a.name, [round(x) for x in a.frame_range])
        print("huesos", [b.name for b in arm.data.bones])
        return
    params = json.loads(args.params) if args.params else {}
    GLOBAL_MOD.update((params.pop("_global", None) or {}).get("mod", {}))
    nombres = [n for n in args.acciones.split(",") if n]
    faltan = [n for n in nombres if n not in params]
    if faltan:
        raise SystemExit(f"acciones_cuadrupedo: faltan definiciones en 'acciones_extra_params' para: {', '.join(faltan)}")
    for i, nombre in enumerate(nombres):
        if bpy.data.actions.get(nombre):
            bpy.data.actions.remove(bpy.data.actions[nombre])
        construir(arm, nombre, params[nombre], i)
        print("accion", nombre, params[nombre].get("frames", "(copia de %s)" % params[nombre].get("copiar")), "duraciones", params[nombre].get("duraciones"))
    ad = arm.animation_data
    ad.action = None
    for pb in arm.pose.bones:
        pb.rotation_quaternion, pb.location, pb.scale = (1, 0, 0, 0), (0, 0, 0), (1, 1, 1)
    bpy.ops.wm.save_as_mainfile(filepath=args.salida)
    print("OK", args.salida)


main()
