"""`.blend` riggeado -> `.blend` con EQUIPO pegado a huesos y proporciones EXAGERADAS (antes de renderizar los sprites).

Uso (Blender 5.x):
  Blender -b -P equipo.py -- --entrada sec.blend --salida equipo.blend --config equipo_cfg.json

equipo_cfg.json (lo escribe `assetgen sprites`; rutas ya absolutas):
  {"equipo":  [{"nombre": "escudo", "glb": "/ruta/escudo.glb", "hueso": "mano_l", "offset": [0, 0, 0], "rot": [0, 0, 0],
                "escala": 1.0, "capa": false, "color": "#8a5a2b"}, ...],
   "exagerar": {"cabeza": 1.25, "manos": 1.1, "equipo": 1.3}}

EQUIPO. Cada GLB se importa, sus mallas se hornean al marco del mundo con el rig EN REPOSO y se hacen hijas del hueso
(parentesco de hueso con la inversa del padre en reposo): el prop sigue al hueso en cada clip del retarget. Los props son
rigidos (se ignoran armature/pesos del GLB). Marco de `offset` (metros, respecto a la cabeza del hueso) y `rot` (grados, XYZ):
ejes del MUNDO con el rig en reposo (Z arriba, el personaje mira a -Y; +X = su izquierda, -X = su derecha). El origen del GLB es el
punto de agarre y su +Z (Blender; +Y en glTF) es "arriba" del prop (la punta de la macana). `escala` multiplica el prop.
`hueso`: `mano_r` / `mano_l` (derecha/izquierda del personaje; sin depender de nombres: se deduce de la semantica del rig, ver
semantica_rig.py: el hueso de la palma = primer hueso de la cadena del brazo que se ramifica en dedos), `cabeza`, o el
nombre exacto de un hueso (`--listar-huesos` los muestra).
COLOR/ZONAS: cada material del GLB (o `color` si se da: una sola zona) pasa a ser una ZONA de color nueva (id tras las del cuerpo, en
la propiedad de escena `zonas` con `region: "equipo:<nombre>"` y `nombre: "<nombre>.<material>"`), con el mismo material toon del
cuerpo y el atributo `zona_cara`, de modo que el pase `--pases` y el estilo dibujado los tratan como cualquier otra parte.
Propiedades personalizadas en las mallas: `equipo` (nombre del prop) y, si van en capa, `capa_nombre`, `capa_orden` (10 + posicion en la lista) y
`capa_principal` (ver render_sprites.py).

CAPAS DE CUERPO (`capas_cuerpo`: subconjunto de cabeza, torso, brazos, piernas). La malla del cuerpo se PARTE en una malla por region (objetos
`cuerpo.<region>`, con el mismo armature, pesos y atributos de zona), reutilizando semantica_rig.py: cada vertice va a la region de su hueso con
mas peso total y cada cara a la region que tenga mas de sus vertices. Mapa de regiones del rig -> capa:
  cabeza  = region `cabeza` + `cuerno` (el hueso raiz de la cabeza y sus hijos: CORTA EN EL CUELLO, entre la columna y el hueso de la cabeza)
  brazos  = region `brazo`: DE LA CLAVICULA/HOMBRO HASTA LOS DEDOS (corta en el hombro, ya dentro del tronco superior, y en el codo no hay corte)
  piernas = region `pierna` (+ `tela`: faldones): desde la CADERA (el hueso raiz queda en el torso, asi el corte esta en la cintura-cadera) hasta los pies
  torso   = region `tronco` (pelvis, columna, pecho) + `cola` + `ala`
Las regiones no pedidas se funden en el torso (o, si no se pide torso, en la primera capa pedida). Orden de pila (abajo -> arriba):
piernas < torso < brazos < cabeza < props (en el orden del yaml).

EXAGERAR. Escala en espacio de pose, igual en TODOS los frames (restriccion Limit Scale local con min = max = f en el hueso: manda
sobre la animacion y los pies no se mueven): `cabeza` = hueso raiz de la region cabeza (y sus hijos), `manos` = los dos huesos de
palma, `equipo` = factor extra de escala de los props (se multiplica con `escala`).
"""
import argparse
import json
import os
import re
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C
import semantica_rig as S

LADOS = {"mano_r": -1, "mano_d": -1, "mano_l": 1, "mano_i": 1}   # signo de X (rig en reposo, el personaje mira a -Y)


def armature_principal():
    return next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)


def _hueso_por_nombre(arm, patron):
    for b in arm.data.bones:
        if re.search(patron, b.name, re.I):
            return b
    return None


def hueso_palma(sem, arm, cadena):
    """Palma de una cadena de brazo (de la raiz a la punta): primer hueso (no el primero) que se ramifica en >= 2 hijos (dedos)."""
    bones = arm.data.bones
    for i, nom in enumerate(cadena):
        if i >= 1 and len(bones[nom].children) >= 2:
            return bones[nom]
    return bones[cadena[max(0, len(cadena) - 3)]]


def resolver_hueso(arm, sem, spec):
    """spec -> hueso (arm.data.bones). Falla en voz alta con las opciones."""
    bones = arm.data.bones
    if spec in bones:
        return bones[spec]
    s = spec.lower()
    if s in LADOS:
        lado = "r" if LADOS[s] < 0 else "l"
        pat = r"(^|[._\-])(hand|mano)([._\-]?%s|[._\-]?(right|left|derecha|izquierda)$)" % lado
        b = None
        for cand in bones:
            n = cand.name.lower()
            if re.search(r"(hand|mano)", n) and not re.search(r"(handle|finger|dedo|thumb|index|middle|ring|pinky)", n):
                if (lado == "r" and re.search(r"(^|[._\-])(r|right|derecha|d)$|(^|[._\-])(r|right)[._\-]|_r_|\.r$", n)) or \
                   (lado == "l" and re.search(r"(^|[._\-])(l|left|izquierda|i)$|(^|[._\-])(l|left)[._\-]|_l_|\.l$", n)):
                    b = cand
                    break
        if b is not None:
            return b
        cadenas = sem["cadenas"].get("brazo", [])
        if len(cadenas) < 2:
            raise SystemExit("equipo: no encuentro los dos brazos del rig para resolver '%s' (cadenas de brazo: %d); usa el nombre exacto de un hueso (--listar-huesos)" % (spec, len(cadenas)))
        x = lambda cad: (arm.matrix_world @ bones[cad[-1]].head_local)[0] - sem["centro_x"]
        cad = min(cadenas, key=x) if LADOS[s] < 0 else max(cadenas, key=x)
        return hueso_palma(sem, arm, cad)
    if s in ("cabeza", "head"):
        b = _hueso_por_nombre(arm, r"^(head|cabeza)$")
        if b is not None:
            return b
        reg = sem["region"]
        raices = [bones[n] for n, r in reg.items() if r == "cabeza" and (bones[n].parent is None or reg[bones[n].parent.name] != "cabeza")]
        if not raices:
            raise SystemExit("equipo: el rig no tiene region de cabeza; usa el nombre exacto de un hueso")
        return raices[0]
    raise SystemExit("equipo: hueso '%s' no existe. Usa mano_r | mano_l | cabeza o uno de: %s" % (spec, ", ".join(b.name for b in bones)))


# ---------------------------------------------------------------- color de materiales
def color_material(mat):
    """Color base (lineal RGB) de un material importado: valor del Principled o media de su textura."""
    if mat is None or not mat.use_nodes:
        return (0.6, 0.6, 0.6)
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return (0.6, 0.6, 0.6)
    ent = bsdf.inputs["Base Color"]
    if ent.is_linked and ent.links[0].from_node.type == "TEX_IMAGE" and ent.links[0].from_node.image:
        img = ent.links[0].from_node.image
        try:
            px = np.array(img.pixels[:], dtype=np.float32).reshape(-1, img.channels)
            px = px[px[:, 3] > 0.5] if img.channels == 4 else px
            return tuple(float(v) for v in C.srgb_a_lineal(px[:, :3].mean(0)))
        except Exception:
            pass
    return tuple(float(v) for v in ent.default_value[:3])


def material_toon_global():
    for m in bpy.data.materials:
        if m.use_nodes and m.name.startswith("pixel_toon") and any(n.type == "VERTEX_COLOR" and n.layer_name == "col_pix" for n in m.node_tree.nodes):
            return m
    raise SystemExit("equipo: el .blend no tiene el material toon del cuerpo (pixel_toon con atributo col_pix); corre `simplificar.py` antes")


# ---------------------------------------------------------------- importar un prop
def importar_prop(arm, hueso, it, mat_toon, tabla, factor_equipo, orden_prop=10, capas_cuerpo=False):
    """Importa el GLB de `it`, hornea el prop (offset, rot, escala) y lo pega a `hueso`. Devuelve [objetos]."""
    antes = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=it["glb"])
    nuevos = [o for o in bpy.data.objects if o not in antes]
    mallas = [o for o in nuevos if o.type == "MESH"]
    if not mallas:
        raise SystemExit("equipo '%s': el GLB %s no trae mallas" % (it["nombre"], it["glb"]))
    bpy.context.view_layer.update()
    cab = arm.matrix_world @ hueso.head_local
    off = Vector(it.get("offset") or (0, 0, 0))
    rot = Euler([np.radians(a) for a in (it.get("rot") or (0, 0, 0))], "XYZ")
    esc = float(it.get("escala", 1.0)) * factor_equipo
    M = Matrix.Translation(cab + off) @ rot.to_matrix().to_4x4() @ Matrix.Diagonal((esc, esc, esc, 1.0))
    padre_reposo = arm.matrix_world @ hueso.matrix_local @ Matrix.Translation((0, hueso.length, 0))
    mpi = padre_reposo.inverted()
    base_id = len(tabla)
    zonas_de = {}         # clave (material) -> id de zona
    forzado = it.get("color")
    cuentas = {}
    for o in mallas:
        me = o.data
        me.transform(o.matrix_world)           # al marco del mundo (el importador ya aplico Y-up -> Z-up en las transformaciones)
        o.parent = None
        o.matrix_basis = Matrix.Identity(4)
        for m in list(o.modifiers):
            o.modifiers.remove(m)
        o.vertex_groups.clear()
        me.transform(M)
        mats = list(me.materials)
        ids = np.zeros(len(me.polygons), np.int32)
        mi = np.zeros(len(me.polygons), np.int32)
        me.polygons.foreach_get("material_index", mi)
        for k in sorted(set(int(x) for x in mi)):
            mat = mats[k] if k < len(mats) else None
            clave = "color" if forzado else (mat.name if mat else "sin_material")
            if clave not in zonas_de:
                if forzado:
                    lin = tuple(float(v) for v in C.srgb_a_lineal(C.hex_a_rgb(forzado)))
                else:
                    lin = color_material(mat)
                zid = base_id + len(zonas_de)
                if zid > 63:
                    raise SystemExit("equipo: demasiadas zonas de color (maximo 64 contando las del cuerpo)")
                zonas_de[clave] = (zid, lin)
            ids[mi == k] = zonas_de[clave][0]
        # atributos: zona_cara (cara) y col_pix (esquinas) para el material toon
        for nm in ("zona_cara", "col_pix"):
            if nm in me.attributes:
                me.attributes.remove(me.attributes[nm])
        azc = me.attributes.new("zona_cara", "FLOAT", "FACE")
        azc.data.foreach_set("value", (ids * 4 / 255.0).astype(np.float32))
        for l in list(me.color_attributes):
            me.color_attributes.remove(l)
        ac = me.color_attributes.new("col_pix", "FLOAT_COLOR", "CORNER")
        lin_por_zona = {z: lin for z, lin in zonas_de.values()}
        col = np.zeros((len(me.loops), 4), np.float32)
        col[:, 3] = 1.0
        starts = np.zeros(len(me.polygons), np.int32)
        tot = np.zeros(len(me.polygons), np.int32)
        me.polygons.foreach_get("loop_start", starts)
        me.polygons.foreach_get("loop_total", tot)
        for p in range(len(me.polygons)):
            col[starts[p]:starts[p] + tot[p], :3] = lin_por_zona[int(ids[p])]
        ac.data.foreach_set("color", col.ravel())
        me.color_attributes.active_color = ac
        me.color_attributes.render_color_index = list(me.color_attributes).index(ac)
        me.uv_layers.clear() if hasattr(me.uv_layers, "clear") else None
        me.materials.clear()
        me.materials.append(mat_toon)
        me.polygons.foreach_set("material_index", np.zeros(len(me.polygons), np.int32))
        for z in set(int(x) for x in ids):
            cuentas[z] = cuentas.get(z, 0) + int((ids == z).sum())
        o.name = "%s.%s" % (it["nombre"], o.name.split(".")[0][:20])
        o["equipo"] = it["nombre"]
        if it.get("capa") or capas_cuerpo:          # con el cuerpo dividido en capas, todos los props van en capa
            o["capa_nombre"] = it["nombre"]
            o["capa_orden"] = orden_prop
            o["capa_principal"] = 1 if capas_cuerpo else 0
        o.parent = arm
        o.parent_type = "BONE"
        o.parent_bone = hueso.name
        o.matrix_parent_inverse = mpi
    for o in nuevos:      # empties/armature del GLB
        if o.type != "MESH":
            bpy.data.objects.remove(o)
    for clave, (zid, lin) in sorted(zonas_de.items(), key=lambda kv: kv[1][0]):
        tabla.append({"id": zid, "color": C.rgb_a_hex(np.clip(C.lineal_a_srgb(lin), 0, 1)), "vertices": cuentas.get(zid, 0),
                      "region": "equipo:" + it["nombre"], "nombre": "%s.%s" % (it["nombre"], clave)})
    return mallas, [z for z, _ in zonas_de.values()]


REGION_A_CAPA = {"cabeza": "cabeza", "cuerno": "cabeza", "brazo": "brazos", "tronco": "torso", "cola": "torso", "ala": "torso", "pierna": "piernas", "tela": "piernas"}
ORDEN_CUERPO = ["piernas", "torso", "brazos", "cabeza"]


def dividir_cuerpo(arm, sem, pedidas):
    """Parte las mallas del cuerpo en una malla por capa de cuerpo (ver docstring). Devuelve {capa: n_caras}."""
    import bmesh
    for c in pedidas:
        if c not in ORDEN_CUERPO:
            raise SystemExit("capas_cuerpo: '%s' no es una capa valida (%s)" % (c, ", ".join(ORDEN_CUERPO)))
    pedidas = [c for c in ORDEN_CUERPO if c in pedidas]
    refugio = "torso" if "torso" in pedidas else pedidas[0]
    mapa = {r: (c if c in pedidas else refugio) for r, c in REGION_A_CAPA.items()}
    ncap = len(ORDEN_CUERPO)
    cuerpo = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render and "equipo" not in o and "fx_accion" not in o]
    cuentas = {}
    for obj in cuerpo:
        me = obj.data
        grupo_capa = {}
        for g in obj.vertex_groups:
            r = sem["region"].get(g.name)
            grupo_capa[g.index] = ORDEN_CUERPO.index(mapa.get(r, refugio)) if r else None
        W = np.zeros((len(me.vertices), ncap))
        for v in me.vertices:
            for g in v.groups:
                k = grupo_capa.get(g.group)
                if k is not None:
                    W[v.index, k] += g.weight
        sin_peso = W.sum(1) == 0
        vreg = W.argmax(1)
        vreg[sin_peso] = ORDEN_CUERPO.index(refugio)
        freg = np.zeros(len(me.polygons), np.int32)
        for p in me.polygons:
            freg[p.index] = np.bincount(vreg[list(p.vertices)], minlength=ncap).argmax()
        for k, nombre in enumerate(ORDEN_CUERPO):
            if nombre not in pedidas or not (freg == k).any():
                continue
            nuevo = obj.copy()
            nuevo.data = me.copy()
            for col in obj.users_collection:
                col.objects.link(nuevo)
            bm = bmesh.new()
            bm.from_mesh(nuevo.data)
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if freg[f.index] != k], context="FACES")
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
            bm.to_mesh(nuevo.data)
            bm.free()
            nuevo.name = "cuerpo." + nombre
            nuevo["capa_nombre"] = nombre
            nuevo["capa_orden"] = k
            nuevo["capa_principal"] = 1
            cuentas[nombre] = cuentas.get(nombre, 0) + int((freg == k).sum())
        bpy.data.objects.remove(obj)
    for m in list(bpy.data.meshes):
        if m.users == 0:
            bpy.data.meshes.remove(m)
    return cuentas


def exagerar_hueso(arm, hueso, f):
    pb = arm.pose.bones[hueso.name]
    for c in list(pb.constraints):
        if c.name == "exagerar":
            pb.constraints.remove(c)
    c = pb.constraints.new("LIMIT_SCALE")
    c.name = "exagerar"
    c.owner_space = "LOCAL"
    for ax in "xyz":
        setattr(c, "use_min_" + ax, True)
        setattr(c, "use_max_" + ax, True)
        setattr(c, "min_" + ax, f)
        setattr(c, "max_" + ax, f)
    c.use_transform_limit = False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--config", required=True, help="equipo_cfg.json (ver arriba)")
    ap.add_argument("--listar-huesos", action="store_true", help="solo imprime los huesos y la semantica y sale")
    args = C.args_tras_guiones(ap)
    cfg = json.load(open(args.config))
    bpy.ops.wm.open_mainfile(filepath=args.entrada)
    arm = armature_principal()
    if arm is None:
        raise SystemExit("equipo: el .blend no tiene armature")
    sem = S.analizar(arm)
    if args.listar_huesos:
        for b in arm.data.bones:
            print("hueso", b.name, "region", sem["region"][b.name])
        return
    ex = cfg.get("exagerar") or {}
    reporte = {"props": [], "exagerar": {}}
    tabla = json.loads(bpy.context.scene["zonas"]) if "zonas" in bpy.context.scene else []
    if cfg.get("equipo") and not tabla:
        raise SystemExit("equipo: el .blend no tiene zonas de color (simplificar.py --zonas K): el equipo las necesita")
    mat_toon = material_toon_global() if cfg.get("equipo") else None
    capas_cuerpo = list(cfg.get("capas_cuerpo") or [])
    if capas_cuerpo:
        reporte["capas_cuerpo"] = dividir_cuerpo(arm, sem, capas_cuerpo)
        print("capas de cuerpo (caras):", reporte["capas_cuerpo"])
    for n, it in enumerate(cfg.get("equipo") or []):
        h = resolver_hueso(arm, sem, str(it["hueso"]))
        _, zs = importar_prop(arm, h, it, mat_toon, tabla, float(ex.get("equipo", 1.0)), 10 + n, bool(capas_cuerpo))
        print("equipo", it["nombre"], "-> hueso", h.name, "zonas", zs, "capa", bool(it.get("capa")))
        reporte["props"].append({"nombre": it["nombre"], "hueso": h.name, "zonas": zs, "capa": bool(it.get("capa"))})
    if cfg.get("equipo"):
        bpy.context.scene["zonas"] = json.dumps(tabla)
    if ex.get("cabeza") and float(ex["cabeza"]) != 1.0:
        h = resolver_hueso(arm, sem, "cabeza")
        exagerar_hueso(arm, h, float(ex["cabeza"]))
        reporte["exagerar"]["cabeza"] = {"hueso": h.name, "factor": float(ex["cabeza"])}
    if ex.get("manos") and float(ex["manos"]) != 1.0:
        hs = [resolver_hueso(arm, sem, "mano_r"), resolver_hueso(arm, sem, "mano_l")]
        for h in hs:
            exagerar_hueso(arm, h, float(ex["manos"]))
        reporte["exagerar"]["manos"] = {"huesos": [h.name for h in hs], "factor": float(ex["manos"])}
    if ex.get("equipo"):
        reporte["exagerar"]["equipo"] = float(ex["equipo"])
    print("exagerar:", reporte["exagerar"])
    bpy.context.view_layer.update()
    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=args.salida, compress=True)
    json.dump(reporte, open(os.path.splitext(args.salida)[0] + "_equipo.json", "w"), indent=1)
    print("OK", args.salida)


main()
