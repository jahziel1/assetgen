"""`.blend` simplificado -> frames PNG isometricos 2:1 (8 direcciones, todas las acciones).

Uso (Blender 5.x):
  Blender -b -P render_sprites.py -- --entrada modelo_pix.blend --salida carpeta_out [opciones]

Salida:  <salida>/frames/<accion>_<dir>_<nnn>.png  +  <salida>/meta.json

Camara fija ortografica con rotacion (60, 0, 45) grados (suelo 2:1); las 8 direcciones se obtienen girando un empty
pivote (padre de todos los objetos raiz) en pasos de 45 grados sobre Z. Direcciones (hacia donde mira el personaje en
pantalla): s, se, e, ne, n, nw, w, sw  (frente del modelo = -Y en Blender, como importa un GLB de assetgen).

Escala unica: la escala (px por unidad de mundo) se fija desde una POSE DE REFERENCIA (--escala-desde): su lado mayor
(maximo de las direcciones) mide --alto px. Despues se evaluan TODAS las poses (acciones x frames muestreados) x 8
direcciones y la celda se agranda lo necesario para que quepan sin recortar (union de siluetas + margen). El
ortho_scale/pivote son los mismos para todo. El pivote (centro del cuerpo a la altura del suelo = punto mas bajo
de todas las poses) cae siempre en el mismo pixel de la celda (campo `pivote` de meta.json, [x, y desde arriba]).

Efectos (fuego, etc.): los objetos de malla con la propiedad personalizada `fx_accion` = <accion> (los crea
efecto_fuego.py) solo son visibles, y solo cuentan para la silueta, al renderizar esa accion.

Argumentos:
  --entrada BLEND        .blend (obligatorio)
  --salida DIR           carpeta de salida (obligatorio)
  --alto N               lado mayor, en px, de la pose de referencia (defecto 128); la celda resultante es mayor
  --escala-desde A:F     pose de referencia: ACCION:FRAME (por ejemplo volar:1), o `reposo` = pose de reposo del rig
                         (sin accion). Defecto: frame inicial de la primera accion.
  --paso N               renderiza 1 de cada N frames de cada accion (defecto 2)
  --acciones a,b         solo esas acciones (defecto todas). Sin acciones en el .blend se renderiza una pose 'idle'.
  --direcciones s,se,..  subconjunto de direcciones (defecto las 8)
  --margen N             px libres alrededor de la silueta maxima (defecto 3)
  --fps N                fps de reproduccion sugeridos (defecto fps de la escena / paso)
  --luz AZ,EL            direccion de la luz principal respecto a la camara en grados (defecto 30,35: arriba-izquierda)
  --fuerza F             fuerza del sol principal (defecto calibrada para toon: 3.0)
  --relleno AZ,EL,REL    luz de relleno (opuesta, mas baja) con fuerza REL x --fuerza (defecto -70,15,0.45; REL=0 la quita)
  --banda-min V          gris (0..1) de la banda toon mas oscura del material 'pixel_toon' (defecto 0.62; vacio = no tocar)
  --pases                ademas del color, renderiza por frame los pases de datos para `postproceso_sprites.py --estilo dibujado`:
                         <salida>/zn/ (R = id de zona*4 + banda de luz 0/1/2, G/B = normal x,y en espacio de camara *0.5+0.5)
                         y <salida>/prof/ (R,G = profundidad en 16 bit, ver meta.json `profundidad`), sin AA, vista Raw (los bytes son
                         los datos). Requiere zonas en la malla (simplificar.py --zonas K). Si no hay zonas, todo es zona 0.
  --umbrales-luz A,B     umbrales (Fac del difuso) de las bandas de luz 0/1/2 del pase de datos (defecto 0.5,0.85: ~30 % de sombra, ~40 % de luz con la luz principal + relleno por defecto)
  --poses-clave N        (tambien ACCION=N,ACCION=N,*=N para un N distinto por accion) por accion, en vez de todos los frames, renderiza solo las N POSES CLAVE: las mas distintas (muestreo del
                         punto mas lejano sobre el desplazamiento de vertices, partiendo del primer frame) sobre todos los frames
                         (usa --paso 1 para tener todos de candidatos). Cada una recibe una duracion en unidades de 1/fps
                         (meta.json `duracion` por accion) proporcional al tiempo que representa (el de los frames mas cercanos a
                         ella; clips con bucle = ciclico). godot_export.py la escribe como `duration` de cada frame.
  --frames-clave A=f,f,..;B=f,..   frames de escena EXPLICITOS por accion (en vez de elegir poses distintas): `garra=0,8,12,14,24;morir2=0,10,20,30,40`.
                         Cuenta como --poses-clave (meta.json `duracion`, fps = fps de escena / 2). Los frames no tienen que estar en el muestreo (--paso).
  --duraciones A=d,d,..;B=..      duracion de cada frame clave explicito, en unidades de 1/fps: `garra=2,3,1,4,3` (sin esto se calcula por tiempo
                         hasta los puntos medios, como --poses-clave)
  --solo-medir           no renderiza, solo imprime/escribe meta.json

CAPAS (equipo.py): las mallas con la propiedad personalizada `capa_nombre` (+ `capa_orden` y `capa_principal`) forman CAPAS apilables: props de equipo
con `capa: true` y regiones del cuerpo (`capas_cuerpo`: piernas < torso < brazos < cabeza). El pase normal (`frames/`, `zn/`, `prof/`) es el
personaje COMPLETO de referencia (cuerpo + equipo sin capa; las capas con `capa_principal` = 0, es decir los props en capa cuando el cuerpo no
esta dividido, no salen). Por cada capa NOMBRE se hacen pases propios `frames_NOMBRE/`, `zn_NOMBRE/`, `prof_NOMBRE/` con solo esa capa
visible y como HOLDOUT (transparentes pero tapan) todo lo que no es capa (cuerpo sin dividir, equipo sin capa) y las capas de ORDEN MENOR
(las que se dibujan debajo): el holdout por profundidad deja solo los pixeles de la capa que no tapa algo que va por debajo en la pila. Las
capas de orden mayor se ignoran (se dibujan encima y su propia hoja ya recorta lo que las tapa). Asi, al apilar por orden se obtiene
exactamente el render completo, y quitar o cambiar una capa SUPERIOR no deja huecos (sus pixeles siguen en las inferiores). Misma
camara, celda, pivote, frames y duraciones para todas las hojas. meta.json `capas`: {NOMBRE: {frames, zn, prof, orden}}.
--celda W,H / --pivote-px X,Y: fijan la celda y el pivote en px (la silueta debe caber; si no, falla diciendo la celda necesaria). Con igual_que
todos los modelos que se mezclan salen con la MISMA celda y pivote (Godot apila las hojas por indice de celda, sin realinear).
--escala-px F / --pivote-mundo X,Y,Z: fijan la escala (px por unidad) y el punto de mundo del pivote en vez de medirlos (para que modelos distintos con el
mismo esqueleto, renderizados con --frames-clave/--duraciones iguales, queden alineados al pixel y se puedan mezclar capas).
"""
import json
import math
import os
import re
import sys
import time

import bpy
import numpy as np
from mathutils import Euler, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse

import _comun as C
import compat_hojas as CH

# colores clave del efecto (emision pura, ver efecto_fuego.py): postproceso_sprites.py los cambia por colores de la paleta
FX_COLORES = {"nucleo": "00ff00", "medio": "0000ff", "borde": "ff00ff"}
ROT_CAM = Euler((math.radians(60), 0, math.radians(45)), "XYZ")


def limpio(n):
    return re.sub(r"[^A-Za-z0-9\-]+", "-", n).strip("-") or "accion"


def preparar_escena(args):
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(o)
    try:
        sc.render.engine = "BLENDER_EEVEE"
    except TypeError:
        sc.render.engine = "BLENDER_EEVEE_NEXT"
    sc.eevee.taa_render_samples = 1
    sc.render.filter_size = 0.0
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "8"
    sc.render.image_settings.compression = 15
    sc.render.dither_intensity = 0.0
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    sc.display_settings.display_device = "sRGB"
    # mundo negro: solo cuenta el sol
    w = bpy.data.worlds.new("w_pix") if not sc.world else sc.world
    w.use_nodes = True
    sc.world = w
    bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs["Color"].default_value = (0, 0, 0, 1)
        bg.inputs["Strength"].default_value = 0.0

    cam_d = bpy.data.cameras.new("cam_pix")
    cam_d.type = "ORTHO"
    cam_d.clip_start, cam_d.clip_end = 0.01, 1000
    cam = bpy.data.objects.new("cam_pix", cam_d)
    sc.collection.objects.link(cam)
    cam.rotation_euler = ROT_CAM
    sc.camera = cam

    sun_d = bpy.data.lights.new("sol_pix", "SUN")
    sun_d.energy = args.fuerza
    sun_d.use_shadow = False
    sun = bpy.data.objects.new("sol_pix", sun_d)
    sc.collection.objects.link(sun)
    az, el = args.luz
    sun.parent = cam
    sun.rotation_euler = Euler((-math.radians(el), 0, math.radians(az)), "XYZ")
    # luz de relleno: opuesta y mas baja, para que las membranas finas no queden negras por detras
    faz, fel, frel = args.relleno
    if frel > 0:
        fd = bpy.data.lights.new("relleno_pix", "SUN")
        fd.energy = args.fuerza * frel
        fd.use_shadow = False
        fill = bpy.data.objects.new("relleno_pix", fd)
        sc.collection.objects.link(fill)
        fill.parent = cam
        fill.rotation_euler = Euler((-math.radians(fel), 0, math.radians(faz)), "XYZ")
    # banda toon minima mas clara (primer elemento de la rampa constante del material toon)
    if args.banda_min is not None:
        for m in bpy.data.materials:
            if m.use_nodes and m.name.startswith("pixel_toon"):
                for n in m.node_tree.nodes:
                    if n.type == "VALTORGB" and n.color_ramp.interpolation == "CONSTANT":
                        v = args.banda_min
                        n.color_ramp.elements[0].color = (v, v, v, 1)
    return sc, cam


def objetos_malla():
    """Mallas del personaje (sin efectos)."""
    return [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render and "fx_accion" not in o]


def objetos_fx():
    return [o for o in bpy.data.objects if o.type == "MESH" and "fx_accion" in o]


def visibles_en(accion_nombre, mallas, fx):
    """Mallas visibles en una accion: el personaje + los efectos de esa accion (el resto se oculta del render)."""
    out = list(mallas)
    for o in fx:
        activo = o["fx_accion"] == accion_nombre
        o.hide_render = not activo
        if activo:
            out.append(o)
    return out


def armature_principal():
    return next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)


def asignar_accion(arm, act):
    ad = arm.animation_data_create()
    for t in list(ad.nla_tracks):
        ad.nla_tracks.remove(t)
    ad.action = act
    if hasattr(ad, "action_slot") and getattr(act, "slots", None):
        try:
            ad.action_slot = act.slots[0]
        except Exception:
            pass


def vertices_mundo(depsgraph, mallas):
    """Vertices evaluados (con armature) de todas las mallas, en coordenadas de mundo. Array (N,3)."""
    out = []
    for o in mallas:
        ev = o.evaluated_get(depsgraph)
        me = ev.to_mesh()
        a = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", a)
        m = np.array(ev.matrix_world)
        v = a.reshape(-1, 3).astype(np.float64)
        out.append(v @ m[:3, :3].T + m[:3, 3])
        ev.to_mesh_clear()
    return np.concatenate(out)


def _nodo(nt, tipo, **kw):
    n = nt.nodes.new(tipo)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def _math(nt, op, a=None, b=None, c=None):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    for i, v in enumerate((a, b, c)):
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        elif v is not None:
            nt.links.new(v, n.inputs[i])
    return n


def material_datos_zn(umbrales):
    """Emision plana (se lee en vista Raw): R = zona*4 + banda (0/1/2), G/B = normal de camara x,y *0.5+0.5."""
    mat = bpy.data.materials.new("pase_zn")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    L = nt.links
    salida = nt.nodes.new("ShaderNodeOutputMaterial")
    emi = nt.nodes.new("ShaderNodeEmission")
    attr = _nodo(nt, "ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="zona_cara")
    dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
    dif.inputs["Color"].default_value = (1, 1, 1, 1)
    s2r = nt.nodes.new("ShaderNodeShaderToRGB")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (0, 0, 0, 1)
    els[1].position, els[1].color = umbrales[0], (1 / 255.0,) * 3 + (1,)
    e3 = els.new(umbrales[1])
    e3.color = (2 / 255.0,) * 3 + (1,)
    L.new(dif.outputs["BSDF"], s2r.inputs["Shader"])
    L.new(s2r.outputs["Color"], ramp.inputs["Fac"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    L.new(ramp.outputs["Color"], sep.inputs["Color"])
    suma = _math(nt, "ADD", attr.outputs["Fac"], sep.outputs["Red"])
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vt = _nodo(nt, "ShaderNodeVectorTransform", vector_type="NORMAL", convert_from="WORLD", convert_to="CAMERA")
    L.new(geo.outputs["Normal"], vt.inputs["Vector"])
    sx = nt.nodes.new("ShaderNodeSeparateXYZ")
    L.new(vt.outputs["Vector"], sx.inputs["Vector"])
    nx = _math(nt, "MULTIPLY_ADD", sx.outputs["X"], 0.5, 0.5)
    ny = _math(nt, "MULTIPLY_ADD", sx.outputs["Y"], 0.5, 0.5)
    comb = nt.nodes.new("ShaderNodeCombineColor")
    L.new(suma.outputs[0], comb.inputs["Red"])
    L.new(nx.outputs[0], comb.inputs["Green"])
    L.new(ny.outputs[0], comb.inputs["Blue"])
    L.new(comb.outputs["Color"], emi.inputs["Color"])
    L.new(emi.outputs["Emission"], salida.inputs["Surface"])
    return mat


def material_datos_prof(zmin, zr):
    """Emision plana (vista Raw): R,G = profundidad de camara normalizada en 16 bit (R = parte entera de t, G = fraccion;
    t = (z - zmin)/zr*255; profundidad = zmin + (R + G/255)/255*zr)."""
    mat = bpy.data.materials.new("pase_prof")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    L = nt.links
    salida = nt.nodes.new("ShaderNodeOutputMaterial")
    emi = nt.nodes.new("ShaderNodeEmission")
    cam = nt.nodes.new("ShaderNodeCameraData")
    t = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", cam.outputs["View Z Depth"], zmin).outputs[0], 255.0 / zr)
    t.use_clamp = False
    f = _math(nt, "FLOOR", t.outputs[0])
    hi = _math(nt, "DIVIDE", f.outputs[0], 255.0)
    lo = _math(nt, "SUBTRACT", t.outputs[0], f.outputs[0])
    comb = nt.nodes.new("ShaderNodeCombineColor")
    L.new(hi.outputs[0], comb.inputs["Red"])
    L.new(lo.outputs[0], comb.inputs["Green"])
    L.new(comb.outputs["Color"], emi.inputs["Color"])
    L.new(emi.outputs["Emission"], salida.inputs["Surface"])
    return mat


def elegir_poses(vs, n):
    """Indices (ordenados) de las n poses mas distintas: muestreo del punto mas lejano partiendo de la primera.
    vs: lista de arrays (V,3) con el mismo V; distancia = desplazamiento RMS de vertices."""
    m = len(vs)
    if n >= m:
        return list(range(m))
    X = np.stack([v.astype(np.float32).ravel() for v in vs])
    def dist(i):
        return np.sqrt(((X - X[i]) ** 2).reshape(m, -1, 3).sum(2).mean(1))
    elegidas = [0]
    dmin = dist(0)
    while len(elegidas) < n:
        j = int(dmin.argmax())
        elegidas.append(j)
        dmin = np.minimum(dmin, dist(j))
    return sorted(elegidas)


def duraciones(tiempos, T, ciclico, unidad):
    """Duracion de cada pose clave = tiempo (en frames de escena) hasta los puntos medios con sus vecinas, en unidades de
    `unidad` frames de escena (= 1/fps). tiempos ordenados, relativos al inicio del clip; T = longitud del clip."""
    n = len(tiempos)
    out = []
    for i, t in enumerate(tiempos):
        if ciclico:
            ant = tiempos[i - 1] - (T if i == 0 else 0)
            sig = tiempos[(i + 1) % n] + (T if i == n - 1 else 0)
            izq, der = (ant + t) / 2.0, (t + sig) / 2.0
        else:
            izq = 0.0 if i == 0 else (tiempos[i - 1] + t) / 2.0
            der = float(T) if i == n - 1 else (t + tiempos[i + 1]) / 2.0
        out.append(round((der - izq) / unidad * 4) / 4.0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--alto", type=int, default=128)
    ap.add_argument("--paso", type=int, default=2)
    ap.add_argument("--acciones", default=None)
    ap.add_argument("--direcciones", default=",".join(C.DIRECCIONES))
    ap.add_argument("--margen", type=int, default=3)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--luz", default="30,35")
    ap.add_argument("--fuerza", type=float, default=3.0)
    ap.add_argument("--escala-desde", default=None)
    ap.add_argument("--relleno", default="-70,15,0.45")
    ap.add_argument("--banda-min", type=float, default=0.62)
    ap.add_argument("--solo-medir", action="store_true")
    ap.add_argument("--pases", action="store_true")
    ap.add_argument("--umbrales-luz", default="0.5,0.85")
    ap.add_argument("--poses-clave", default="0")
    ap.add_argument("--frames-clave", default="")
    ap.add_argument("--duraciones", default="")
    ap.add_argument("--escala-px", type=float, default=None)
    ap.add_argument("--pivote-mundo", default=None)
    ap.add_argument("--celda", default=None, help="W,H: celda FIJA (con --pivote-px); si la silueta no cabe falla diciendo la celda necesaria")
    ap.add_argument("--pivote-px", default=None, help="X,Y desde arriba: pivote FIJO de la celda (con --celda)")
    args = C.args_tras_guiones(ap)
    args.luz = [float(x) for x in args.luz.split(",")]
    args.relleno = [float(x) for x in args.relleno.split(",")]
    args.umbrales_luz = [float(x) for x in args.umbrales_luz.split(",")]
    dirs = [d for d in args.direcciones.split(",") if d]
    t0 = time.time()

    bpy.ops.wm.open_mainfile(filepath=args.entrada)
    sc, cam = preparar_escena(args)
    mallas = objetos_malla()
    arm = armature_principal()

    # ---- lista de (accion, [frames])
    # solo acciones del rig (las de los efectos, prefijo fx_, las mueven sus propios objetos)
    acts = [a for a in bpy.data.actions if not a.name.startswith("fx_")] if arm else []
    acts.sort(key=lambda a: (a.get("orden", 99), a.name))  # propiedad `orden` (rig_dragon.py) o alfabetico
    if args.acciones:
        pedidas = args.acciones.split(",")
        acts = [a for a in acts if a.name in pedidas]
        faltan = [p for p in pedidas if p not in [a.name for a in acts]]
        if faltan:
            raise SystemExit("acciones no encontradas: %s" % faltan)
    trabajos = []  # (nombre, accion|None, [frames])
    for a in acts:
        f0, f1 = int(round(a.frame_range[0])), int(round(a.frame_range[1]))
        frames = list(range(f0, f1 + 1, args.paso))
        trabajos.append([limpio(a.name), a, frames, f0, f1])
    if not trabajos:
        trabajos.append(["idle", None, [sc.frame_current], sc.frame_current, sc.frame_current])

    fx = objetos_fx()

    def evaluar(nombre, act, f):
        """Vertices de mundo del personaje (+ efectos de la accion) en (accion, frame)."""
        if act is not None:
            asignar_accion(arm, act)
        vis = visibles_en(act.name if act else None, mallas, fx)
        sc.frame_set(f)
        bpy.context.view_layer.update()
        return vertices_mundo(bpy.context.evaluated_depsgraph_get(), vis)

    # ---- pasada 1: vertices por (accion, frame) para medir
    poses = {}  # (nombre, frame) -> vertices mundo
    for nombre, act, frames, f0, f1 in trabajos:
        for f in frames:
            poses[(nombre, f)] = evaluar(nombre, act, f)
    # loop cerrado: si la ultima pose muestreada == primera, se descarta (evita duplicar al hacer bucle)
    for tr in trabajos:
        nombre, act, frames, f0, f1 = tr[:5]
        tr.append(False)
        if len(frames) > 2:
            a, b = poses[(nombre, frames[0])], poses[(nombre, frames[-1])]
            if a.shape == b.shape and np.abs(a - b).max() < 1e-4:
                poses.pop((nombre, frames[-1]))
                tr[2] = frames[:-1]
                tr[5] = True

    # poses clave: solo las N mas distintas de cada accion (con su duracion); las demas se descartan
    pk_por_accion = {}  # accion -> N ('*' = las demas); --poses-clave 5  o  --poses-clave Idle_Loop=4,Walk_Loop=6,*=5
    for it in str(args.poses_clave).split(","):
        k_, _, n_ = it.partition("=")
        if n_:
            pk_por_accion[limpio(k_) if k_ != "*" else "*"] = int(n_)
        elif k_.strip():
            pk_por_accion["*"] = int(k_)
    def _por_accion(txt, tipo):
        out = {}
        for it in [x for x in txt.split(";") if x.strip()]:
            k_, _, v_ = it.partition("=")
            out[limpio(k_.strip())] = [tipo(x) for x in v_.split(",") if x.strip()]
        return out
    fk_por_accion = _por_accion(args.frames_clave, int)
    dur_por_accion = _por_accion(args.duraciones, float)
    args.poses_clave = int(any(pk_por_accion.values()) or bool(fk_por_accion))
    for tr in trabajos:
        nombre, act, frames, f0, f1 = tr[:5]
        loop = bool(act.get("loop", True)) if act else True
        cerrado = tr[5]
        T = (f1 - f0) if (loop and cerrado) else (f1 - f0 + 1)
        tr.append(T)
        tr.append(None)  # duraciones
        npk = pk_por_accion.get(nombre, pk_por_accion.get("*", 0))
        if nombre in fk_por_accion:
            keys = fk_por_accion[nombre]
            for f in keys:
                if (nombre, f) not in poses:
                    poses[(nombre, f)] = evaluar(nombre, act, f)
            for f in frames:
                if f not in keys:
                    poses.pop((nombre, f), None)
            tr[2] = keys
        elif npk and len(frames) > npk:
            sel = elegir_poses([poses[(nombre, f)] for f in frames], npk)
            keys = [frames[i] for i in sel]
            for f in frames:
                if f not in keys:
                    poses.pop((nombre, f))
            tr[2] = keys
        if args.poses_clave:
            unidad = sc.render.fps / (args.fps or sc.render.fps / 2.0)  # frames de escena por unidad de duracion (1/fps)
            tr[7] = duraciones([f - f0 for f in tr[2]], T, loop, unidad)
            if nombre in dur_por_accion:
                if len(dur_por_accion[nombre]) != len(tr[2]):
                    raise SystemExit("--duraciones %s: hay %d valores y %d frames clave" % (nombre, len(dur_por_accion[nombre]), len(tr[2])))
                tr[7] = dur_por_accion[nombre]
            print("poses clave", nombre, tr[2], "duracion", tr[7])

    todos = np.concatenate(list(poses.values()))
    cuerpo = np.array([(p.min(0) + p.max(0)) / 2 for p in poses.values()]).mean(0)
    pivote = Vector((cuerpo[0], cuerpo[1], todos[:, 2].min()))
    if args.pivote_mundo:
        pivote = Vector([float(x) for x in args.pivote_mundo.split(",")])
    P = np.array(pivote)

    # ejes de la camara (mundo)
    R = np.array(ROT_CAM.to_matrix())
    der, arr = R[:, 0], R[:, 1]
    rots = {d: math.radians(45 + 45 * i) for i, d in enumerate(C.DIRECCIONES)}

    def proyectar(v, ang):
        c, s = math.cos(ang), math.sin(ang)
        rel = v - P
        x = rel[:, 0] * c - rel[:, 1] * s
        y = rel[:, 0] * s + rel[:, 1] * c
        rel = np.stack([x, y, rel[:, 2]], 1)
        return rel @ der, rel @ arr

    # ---- pose de referencia -> escala (px por unidad de mundo)
    ref = args.escala_desde or ("%s:%d" % (trabajos[0][0], trabajos[0][3]))
    if ref == "reposo":
        if arm:
            arm.animation_data_create().action = None
            for pb in arm.pose.bones:
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = (1, 0, 0, 0)
                pb.location = (0, 0, 0)
                pb.scale = (1, 1, 1)
        for o in fx:
            o.hide_render = True
        sc.frame_set(sc.frame_start)
        bpy.context.view_layer.update()
        # la escala sale del cuerpo (sin el equipo): un arma larga no encoge al personaje
        vref = vertices_mundo(bpy.context.evaluated_depsgraph_get(), [o for o in mallas if "equipo" not in o] or mallas)
    else:
        an, _, fr = ref.partition(":")
        tr = next((t for t in trabajos if t[0] == limpio(an) or (t[1] and t[1].name == an)), None)
        if tr is None:
            raise SystemExit("--escala-desde: accion no encontrada: %s" % an)
        fr = int(fr or tr[3])
        vref = poses.get((tr[0], fr))
        if vref is None:
            vref = evaluar(tr[0], tr[1], fr)
    lado_ref = 0.0
    for d in dirs:
        px, py = proyectar(vref, rots[d])
        lado_ref = max(lado_ref, max(px.max() - px.min(), py.max() - py.min()))
    esc = args.escala_px or (args.alto / lado_ref)  # px por unidad de mundo: la pose de referencia mide --alto px de lado mayor

    # ---- celda = union de siluetas de todas las poses y direcciones + margen
    izq = der_ = abajo = arriba = 0.0
    for v in poses.values():
        for d in dirs:
            px, py = proyectar(v, rots[d])
            izq, der_ = max(izq, -px.min()), max(der_, px.max())
            abajo, arriba = max(abajo, -py.min()), max(arriba, py.max())
    mg = args.margen
    W = int(math.ceil(2 * max(izq, der_) * esc + 2 * mg))
    W += W % 2
    pivy_abajo = int(round(abajo * esc + mg))
    H = pivy_abajo + int(math.ceil(arriba * esc + mg))
    H += H % 2
    pivx = W // 2
    pivy = H - pivy_abajo  # desde arriba
    if args.celda or args.pivote_px:
        # celda y pivote impuestos (render.igual_que / render.celda): todos los modelos que se mezclan comparten celda, pivote y frames
        if not (args.celda and args.pivote_px):
            raise SystemExit("--celda y --pivote-px van juntos")
        W, H = [int(x) for x in args.celda.split(",")]
        pivx, pivy = [int(x) for x in args.pivote_px.split(",")]
        CH.comprobar_celda(izq * esc + mg, der_ * esc + mg, abajo * esc + mg, arriba * esc + mg, (W, H), (pivx, pivy))
        pivy_abajo = H - pivy
    lado = max(W, H)
    cam.data.ortho_scale = lado / esc
    cam.data.shift_x = -(pivx - W / 2) / lado
    cam.data.shift_y = -(pivy_abajo - H / 2) / lado
    # camara apuntando al pivote desde lejos
    fwd = R @ np.array([0, 0, 1.0])
    cam.location = Vector(P + fwd * 50)
    sc.render.resolution_x, sc.render.resolution_y = W, H
    # huella para la sombra (elipse 2:1 en el suelo): radio horizontal ~ percentil 60 de la distancia al pivote
    rad = float(np.percentile(np.hypot(vref[:, 0] - P[0], vref[:, 1] - P[1]), 60))
    sombra = [round(rad * esc, 1), round(rad * esc * 0.5, 1)]

    meta = {
        "celda": [W, H], "pivote": [pivx, pivy], "alto": args.alto, "referencia": ref, "px_por_unidad": esc,
        "sombra": sombra, "fx_colores": FX_COLORES,
        "ortho_scale": cam.data.ortho_scale, "paso": args.paso,
        "fps": args.fps or round(sc.render.fps / (2 if args.poses_clave else args.paso), 3),
        "direcciones": dirs,
        "acciones": {t[0]: {"accion_blender": t[1].name if t[1] else None, "frames": len(t[2]),
                            "frame_inicio": t[3], "frame_fin": t[4], "loop_cerrado": t[5], "lista_frames": t[2],
                            "loop": bool(t[1].get("loop", True)) if t[1] else True,
                            **({"duracion": t[7]} if t[7] else {})}
                     for t in trabajos},
        "archivo": "frames/<accion>_<dir>_<nnn>.png",
        "poses_clave": args.poses_clave,
        "pivote_mundo": [round(float(x), 6) for x in P],  # punto de mundo bajo el que cae `pivote` (render_guias.py lo reutiliza)
    }
    # pases de datos (profundidad: 16 bit en R,G; radio = distancia maxima de un vertice al pivote, vale para todas las direcciones)
    zr_ = float(np.sqrt(((todos - P) ** 2).sum(1)).max()) * 1.05 + 0.02
    zmin_ = 50.0 - zr_
    if args.pases:
        meta["pases"] = {"color": "frames", "zn": "zn", "prof": "prof"}
        meta["profundidad"] = {"zmin": zmin_, "zr": 2 * zr_, "px_por_unidad": esc}
        meta["umbrales_luz"] = args.umbrales_luz
        meta["zonas"] = json.loads(sc["zonas"]) if "zonas" in sc else []
    os.makedirs(args.salida, exist_ok=True)
    json.dump(meta, open(os.path.join(args.salida, "meta.json"), "w"), indent=1)
    print("celda", W, "x", H, "pivote", pivx, pivy, "px/u %.2f" % esc, "ortho", cam.data.ortho_scale,
          "medicion %.1fs" % (time.time() - t0))
    if args.solo_medir:
        return

    # ---- pasada 2: render
    piv = bpy.data.objects.new("pivote_pix", None)
    sc.collection.objects.link(piv)
    piv.location = pivote
    bpy.context.view_layer.update()
    for o in bpy.data.objects:
        if o.parent is None and o.type not in ("CAMERA", "LIGHT") and o is not piv:
            mw = o.matrix_world.copy()
            o.parent = piv
            o.matrix_parent_inverse = piv.matrix_world.inverted()
            o.matrix_world = mw
    t1 = time.time()
    n = 0
    pases = [("frames", None)]
    if args.pases:
        pases += [("zn", material_datos_zn(args.umbrales_luz)), ("prof", material_datos_prof(zmin_, 2 * zr_))]
    originales = {o: o.data.materials[0] for o in mallas if o.data.materials}
    capas = {}
    for o in mallas:
        if o.get("capa_nombre"):
            capas.setdefault(str(o["capa_nombre"]), {"orden": int(o.get("capa_orden", 0)), "objs": []})["objs"].append(o)
    if capas and args.pases:
        meta["capas"] = {n: {"frames": "frames_" + n, "zn": "zn_" + n, "prof": "prof_" + n, "orden": c["orden"]} for n, c in capas.items()}
        json.dump(meta, open(os.path.join(args.salida, "meta.json"), "w"), indent=1)
    elif capas:
        print("AVISO: hay capas pero sin --pases: se renderizan junto con el cuerpo")
        capas = {}
    en_capa = {o for c in capas.values() for o in c["objs"]}
    conjuntos = [(None, "")] + [(n, "_" + n) for n in sorted(capas, key=lambda k: capas[k]["orden"])]
    for capa, suf in conjuntos:
        for o in mallas:        # visibilidad del conjunto (ver docstring: holdout de lo que no es capa y de las capas de orden menor)
            o.is_holdout = False
            if capa is None:
                o.hide_render = bool(o in en_capa and not o.get("capa_principal"))
            elif o in capas[capa]["objs"]:
                o.hide_render = False
            elif o in en_capa:
                menor = int(o.get("capa_orden", 0)) < capas[capa]["orden"]
                o.hide_render, o.is_holdout = (not menor), menor
            else:
                o.hide_render, o.is_holdout = False, True
        for carpeta, mat in pases:
            carpeta_out = carpeta + suf
            os.makedirs(os.path.join(args.salida, carpeta_out), exist_ok=True)
            for o, m0 in originales.items():
                o.data.materials[0] = m0 if mat is None else mat
            sc.view_settings.view_transform = "Standard" if mat is None else "Raw"
            for nombre, act, frames, f0, f1, *_ in trabajos:
                if act is not None:
                    asignar_accion(arm, act)
                visibles_en(act.name if act else None, mallas, fx)
                if mat is not None or capa is not None:  # pases de datos y capas: solo el personaje (el fuego se lee del pase de color del cuerpo)
                    for o in fx:
                        o.hide_render = True
                for i, f in enumerate(frames):
                    sc.frame_set(f)
                    for d in dirs:
                        piv.rotation_euler = (0, 0, rots[d])
                        bpy.context.view_layer.update()
                        sc.render.filepath = os.path.join(args.salida, carpeta_out, "%s_%s_%03d.png" % (nombre, d, i))
                        bpy.ops.render.render(write_still=True)
                        n += 1
    print("renderizados", n, "frames en %.1fs (total %.1fs)" % (time.time() - t1, time.time() - t0))


if __name__ == "__main__":
    main()
