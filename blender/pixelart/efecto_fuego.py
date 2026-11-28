"""Efecto de fuego procedural para una accion de un .blend con rig (p. ej. `fuego` de rig_dragon.py).

Uso (Blender 5.x, en segundo plano):
  Blender -b -P efecto_fuego.py -- --entrada dragon_rig.blend --salida dragon_rig_fx.blend [opciones]

Que crea (todo dentro del .blend, sin rutas fijas):
  * `fx_fuego`  malla de chorro (tubo que se ensancha y termina redondeado) emparentada al hueso de la cabeza, con su
                eje apuntando desde la boca (cola del hueso) en la direccion del hueso. Un modificador Displace con una
                textura de nubes la deforma con ruido; el ruido fluye hacia la punta (empty `fx_ruido`, hijo del chorro).
                Largo y ancho se animan (clave de escala): empieza en el golpe (--golpe), crece en ~2 frames y se disipa.
  * material `fx_fuego_mat` emisivo de 3 BANDAS planas (nucleo claro cerca de la boca y del eje, medio, borde) con
                colores CLAVE puros: nucleo 00ff00, medio 0000ff, borde ff00ff. postproceso_sprites.py reconoce esos
                colores y los cambia por colores de la propia paleta (el mas claro calido, naranja y rojo), distintos en
                cada paleta; asi el mismo render sirve para todas.
  * propiedad personalizada `fx_accion` en el objeto: render_sprites.py solo lo muestra (y lo mide) en esa accion.
  Las acciones de animacion del efecto se llaman `fx_*` (render_sprites.py las ignora como acciones del personaje).

Argumentos:
  --entrada BLEND --salida BLEND   (obligatorios)
  --accion NOMBRE    accion del rig en la que aparece (defecto fuego)
  --hueso NOMBRE     hueso de la cabeza al que se empareja (defecto cabeza; su cola = hocico)
  --largo F          largo maximo del chorro, en alturas del modelo (defecto 0.65)
  --radio F          radio de la punta respecto al largo (defecto 0.30)
  --golpe N          frame del golpe (defecto: mitad del rango de la accion)
  --ruido F          fuerza del ruido (fraccion del largo, defecto 0.24)
"""
import math
import os
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse

import _comun as C

COL_NUCLEO, COL_MEDIO, COL_BORDE = (0, 1, 0), (0, 0, 1), (1, 0, 1)

# (desplazamiento en frames respecto al golpe, crecimiento 0..1): sube rapido, aguanta y se disipa
CURVA = [(-3, 0.0), (-2, 0.0), (-1, 0.25), (0, 0.7), (1, 1.0), (2, 1.05), (3, 1.0), (4, 0.95), (5, 0.85), (6, 0.65),
         (7, 0.45), (8, 0.25), (9, 0.1), (10, 0.0)]


def malla_chorro(anillos=28, lados=14, r0=0.05, r1=0.26):
    """Tubo de longitud 1 a lo largo de +Z: r0 en la boca, r1 hacia la punta, punta redondeada. Devuelve (verts, caras, s)."""
    v, s_v = [], []
    for i in range(anillos + 1):
        s = i / anillos
        r = r0 + (r1 - r0) * (s ** 0.75)
        if s > 0.80:  # punta redondeada
            r *= math.sqrt(max(0.0, 1.0 - ((s - 0.80) / 0.20) ** 2))
        for j in range(lados):
            a = 2 * math.pi * j / lados
            v.append((r * math.cos(a), r * math.sin(a), s))
            s_v.append(s)
    f = []
    for i in range(anillos):
        for j in range(lados):
            a, b = i * lados + j, i * lados + (j + 1) % lados
            f.append((a, b, b + lados, a + lados))
    # tapa de la boca (abanico al centro)
    v.append((0, 0, 0))
    s_v.append(0.0)
    c = len(v) - 1
    for j in range(lados):
        f.append(((j + 1) % lados, c, j))
    return v, f, s_v


def material_fuego():
    mat = bpy.data.materials.new("fx_fuego_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N = nt.nodes.new
    sal, emi = N("ShaderNodeOutputMaterial"), N("ShaderNodeEmission")
    geo, tco = N("ShaderNodeNewGeometry"), N("ShaderNodeTexCoord")
    sep = N("ShaderNodeSeparateXYZ")
    dot = N("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    ab = N("ShaderNodeMath")
    ab.operation = "ABSOLUTE"
    cara = N("ShaderNodeMath")  # 0.55 * frente
    cara.operation = "MULTIPLY"
    cara.inputs[1].default_value = 0.55
    inv = N("ShaderNodeMath")   # 1 - s
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    lar = N("ShaderNodeMath")   # 0.55 * (1 - s)
    lar.operation = "MULTIPLY"
    lar.inputs[1].default_value = 0.55
    suma = N("ShaderNodeMath")
    suma.operation = "ADD"
    # ruido del propio fuego (coordenadas del empty que fluye) para romper el borde entre bandas
    ruido = N("ShaderNodeTexNoise")
    ruido.noise_dimensions = "3D"
    ruido.inputs["Scale"].default_value = 3.0
    ruido.inputs["Detail"].default_value = 1.0
    rm = N("ShaderNodeMath")    # (ruido - 0.5) * 0.35
    rm.operation = "MULTIPLY_ADD"
    rm.inputs[1].default_value = 0.35
    rm.inputs[2].default_value = -0.175
    suma2 = N("ShaderNodeMath")
    suma2.operation = "ADD"
    ramp = N("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.0, (*COL_BORDE, 1)
    e[1].position, e[1].color = 0.52, (*COL_MEDIO, 1)
    e2 = e.new(0.80)
    e2.color = (*COL_NUCLEO, 1)
    tco_ruido = N("ShaderNodeTexCoord")
    L = nt.links
    L.new(geo.outputs["Normal"], dot.inputs[0])
    L.new(geo.outputs["Incoming"], dot.inputs[1])
    L.new(dot.outputs["Value"], ab.inputs[0])
    L.new(ab.outputs["Value"], cara.inputs[0])
    L.new(tco.outputs["Object"], sep.inputs[0])
    L.new(sep.outputs["Z"], inv.inputs[1])
    L.new(inv.outputs["Value"], lar.inputs[0])
    L.new(cara.outputs["Value"], suma.inputs[0])
    L.new(lar.outputs["Value"], suma.inputs[1])
    L.new(tco_ruido.outputs["Object"], ruido.inputs["Vector"])
    L.new(ruido.outputs["Fac"], rm.inputs[0])
    L.new(suma.outputs["Value"], suma2.inputs[0])
    L.new(rm.outputs["Value"], suma2.inputs[1])
    L.new(suma2.outputs["Value"], ramp.inputs["Fac"])
    L.new(ramp.outputs["Color"], emi.inputs["Color"])
    L.new(emi.outputs["Emission"], sal.inputs["Surface"])
    emi.inputs["Strength"].default_value = 1.0
    return mat, tco_ruido


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--accion", default="fuego")
    ap.add_argument("--hueso", default="cabeza")
    ap.add_argument("--largo", type=float, default=0.65)
    ap.add_argument("--radio", type=float, default=0.30)
    ap.add_argument("--golpe", type=int, default=None)
    ap.add_argument("--ruido", type=float, default=0.24)
    args = C.args_tras_guiones(ap)

    bpy.ops.wm.open_mainfile(filepath=args.entrada)
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        raise SystemExit("el .blend no tiene armature")
    if args.hueso not in arm.data.bones:
        raise SystemExit("hueso no encontrado: %s" % args.hueso)
    act = bpy.data.actions.get(args.accion)
    if act is None:
        raise SystemExit("accion no encontrada: %s" % args.accion)
    for o in [o for o in bpy.data.objects if o.name.startswith("fx_")]:  # re-ejecutable
        bpy.data.objects.remove(o)
    malla = max((o for o in bpy.data.objects if o.type == "MESH" and "fx_accion" not in o),
                key=lambda o: len(o.data.vertices))
    zs = [(malla.matrix_world @ Vector(c)).z for c in malla.bound_box]
    Hm = max(zs) - min(zs)
    largo = args.largo * Hm
    f0, f1 = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
    golpe = args.golpe if args.golpe is not None else int(round(f0 + 0.5 * (f1 - f0)))

    # ---- geometria
    v, f, s_v = malla_chorro(r0=0.05 * args.radio / 0.26 * 1.0, r1=args.radio)
    me = bpy.data.meshes.new("fx_fuego")
    me.from_pydata(v, [], f)
    me.update()
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new("fx_fuego", me)
    bpy.context.scene.collection.objects.link(obj)
    obj["fx_accion"] = act.name
    vg = obj.vertex_groups.new(name="fx_peso")  # el ruido casi no mueve la boca
    for i, s in enumerate(s_v):
        vg.add([i], min(1.0, s * 2.5), "REPLACE")

    # ---- colocacion: boca = cola del hueso de la cabeza; eje = direccion del hueso
    hb = arm.data.bones[args.hueso]
    cab, col = arm.matrix_world @ hb.head_local, arm.matrix_world @ hb.tail_local
    dire = (col - cab).normalized()
    boca = col - dire * 0.12 * (col - cab).length
    rot = dire.to_track_quat("Z", "Y").to_matrix().to_4x4()
    deseada = Matrix.Translation(boca) @ rot @ Matrix.Diagonal((largo, largo, largo, 1.0))
    # parent a hueso: el padre es matrix_world(arm) @ pose_bone.matrix @ T(0, largo_hueso, 0); en reposo se cancela
    obj.parent = arm
    obj.parent_type = "BONE"
    obj.parent_bone = args.hueso
    pm = arm.matrix_world @ hb.matrix_local @ Matrix.Translation((0, hb.length, 0))
    obj.matrix_parent_inverse = pm.inverted()
    obj.matrix_basis = deseada
    obj.rotation_mode = "QUATERNION"

    # ---- ruido fluyente: empty hijo del chorro, desplazandose a lo largo del eje
    emp = bpy.data.objects.new("fx_ruido", None)
    bpy.context.scene.collection.objects.link(emp)
    emp.parent = obj
    emp.empty_display_size = 0.05
    tex = bpy.data.textures.new("fx_nubes", "CLOUDS")
    tex.noise_scale = 0.22
    tex.noise_depth = 2
    md = obj.modifiers.new("fx_desplaza", "DISPLACE")
    md.texture = tex
    md.texture_coords = "OBJECT"
    md.texture_coords_object = emp
    md.direction = "NORMAL"
    md.mid_level = 0.5
    md.strength = args.ruido
    md.vertex_group = "fx_peso"

    # ---- material
    mat, tco_ruido = material_fuego()
    tco_ruido.object = emp
    me.materials.append(mat)

    # ---- animacion: crecimiento (escala) y flujo del ruido (interpolacion lineal: movimiento seco de sprite)
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    obj.animation_data_create()
    emp.animation_data_create()
    desde, hasta = golpe + CURVA[0][0], golpe + CURVA[-1][0]
    for df, g in CURVA:
        fr = golpe + df
        gl = max(g, 0.001)
        obj.scale = (largo * gl ** 0.6, largo * gl ** 0.6, largo * gl)
        obj.keyframe_insert("scale", frame=fr)
    for fr in range(desde, hasta + 1):
        u = (fr - desde)
        emp.location = (0.18 * math.sin(u * 1.3), 0.18 * math.cos(u * 1.7), 0.22 * u)
        emp.keyframe_insert("location", frame=fr)
    if obj.animation_data.action:
        obj.animation_data.action.name = "fx_fuego_anim"
        obj.animation_data.action.use_fake_user = True
    if emp.animation_data.action:
        emp.animation_data.action.name = "fx_ruido_anim"
        emp.animation_data.action.use_fake_user = True
    print("OK fx_fuego: largo %.3f (H=%.3f) golpe=%d frames %d..%d" % (largo, Hm, golpe, desde, hasta))
    bpy.ops.wm.save_as_mainfile(filepath=args.salida)


main()
