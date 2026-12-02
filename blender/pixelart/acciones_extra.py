"""Acciones nuevas de un jefe bipedo/criatura, GENERICAS (sin nombres de hueso ni rutas fijas): `garra` (ataque de zarpazo) y `morir2` (muerte hacia
delante, tendido boca abajo con alas a los lados y cola recta). Se anaden como acciones del rig a un .blend ya riggeado (p. ej. el sec.blend de
secundario.py), pensadas para `render_sprites.py --frames-clave` y `render_guias.py`.

Uso (Blender 5.x):
  Blender -b -P acciones_extra.py -- --entrada sec.blend --salida sec_garra.blend [--acciones garra,morir2] [--frente -1] [--params '{"garra":{...}}']
  Acciones nuevas: cualquier nombre que venga en --params con {frames, duraciones, secuencia, poses[, recuperacion, loop, orden]} y `_rig` (cadenas de huesos a mano si analizar se equivoca) y `_forma` ({postura: {acciones, inclina, cuello}, escalas: {hueso: factor|[x,y,z]}}: exageracion de forma) (loop: true = accion en bucle; una
  pose sin `brazo_izq` solo mueve el brazo derecho; sin alas ni cola los humanoides ignoran esas claves; ver art/sprites/anima_hueca_redibujo.yaml).
  --solo-poses: no guarda el .blend, solo imprime el analisis del rig (huesos encontrados) y las alturas.

Como entiende el rig: `semantica_rig.analizar` da tronco (raiz -> columna), brazos, alas, cola, cabeza y piernas por geometria; el lado derecho del
personaje es el de `frente x arriba` (frente = -Y en un GLB de assetgen -> derecha = -X). Las poses se escriben en el marco del personaje
(adelante, derecha, arriba): `apuntar` orienta cada segmento de una cadena hacia una direccion, `girar` rota un hueso sobre un eje del personaje, y
las piernas se resuelven con IK de 2 huesos (muslo + canilla, rodilla hacia el mismo lado que en reposo) para que los pies queden PLANTADOS donde
estan en reposo aunque la cadera baje. La pose base es el frame 0 de la accion `reposo` si existe (si no, la pose de reposo del rig).

Acciones:
  garra   frames clave 0, 8, 12, 14, 24 = reposo -> preparacion (brazo derecho atras y arriba, torso girado atras, alas arriba, cabeza baja) ->
          barrido (brazo cruza adelante y abajo, torso gira adelante) -> impacto (alas abiertas, cabeza abajo) -> recuperacion. Pies plantados, raiz quieta.
  morir2  frames clave 0, 8, 16, 26, 44 = reposo -> tambaleo -> de rodillas (cadera baja, pies plantados) -> se desploma hacia delante ->
          tendido boca abajo (alas extendidas a los lados, cola recta atras, piernas atras); el ultimo se sostiene (accion sin bucle).
Las poses son diccionarios (PARAMS) que se pueden cambiar con --params (JSON; se fusiona por clave).
"""
import argparse
import copy
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C
import semantica_rig as SR

# direcciones (adelante, lateral hacia el lado de la cadena, arriba) de cada segmento; el lado izquierdo se espeja solo.
PARAMS = {
    "garra": {
        "frames": [0, 8, 12, 14, 24],
        "duraciones": [2, 3, 1, 4, 3],
        "poses": {
            "prep": {"giro": -48, "inclina": 20, "cuello": -22, "cola_yaw": -22,
                     "brazo": [[-0.3, 0.7, 0.55], [-0.6, 0.35, 0.75], [-0.6, 0.2, 0.8], [-0.35, 0.0, 0.93]],
                     "ala": [[-0.15, 0.55, 0.8], [-0.3, 0.4, 0.85], [-0.4, 0.3, 0.9]]},
            "barrido": {"giro": 32, "inclina": -24, "cuello": -30, "cola_yaw": 16,
                        "brazo": [[0.5, -0.1, -0.4], [0.8, -0.3, -0.5], [0.75, -0.55, -0.65], [0.5, -0.5, -0.85]],
                        "ala": [[-0.2, 0.75, 0.5], [-0.35, 0.7, 0.6], [-0.5, 0.6, 0.6]]},
            "impacto": {"giro": 42, "inclina": -40, "cuello": -40, "cola_yaw": 26,
                        "brazo": [[0.5, -0.2, -0.5], [0.65, -0.45, -0.7], [0.5, -0.6, -0.95], [0.3, -0.5, -1.0]],
                        "ala": [[-0.3, 0.95, 0.15], [-0.5, 0.85, 0.3], [-0.6, 0.75, 0.35]]},
        },
        "recuperacion": {"de": "impacto", "k": 0.18},
        "secuencia": ["base", "prep", "barrido", "impacto", "recuperacion"],
    },
    "morir2": {
        "frames": [0, 8, 16, 26, 44],
        "duraciones": [3, 3, 3, 4, 16],
        "secuencia": ["base", "tambaleo", "rodillas", "desplome", "tendido"],
        "poses": {
            # raiz_baja = metros que baja la cadera (pies plantados por IK); raiz_pitch = grados que cabecea la raiz hacia delante (negativo = atras);
            # raiz_roll = ladeo (+ hacia la derecha del personaje); suelo = apoya lo mas bajo del cuerpo (sin alas) en el suelo
            "tambaleo": {"raiz_baja": 0.03, "raiz_pitch": 6, "raiz_roll": 10, "inclina": 6, "giro": -10, "cuello": -14, "cola_yaw": 14,
                         "brazo": [[0.0, 0.5, -0.8], [0.1, 0.3, -0.9], [0.2, 0.2, -0.95], [0.2, 0.0, -1.0]],
                         "ala": [[-0.1, 0.7, 0.6], [-0.2, 0.7, 0.55], [-0.3, 0.6, 0.55]],
                         "ala_izq": [[-0.1, 0.8, 0.2], [-0.2, 0.9, 0.0], [-0.3, 0.9, -0.1]], "pies": "plantados"},
            "rodillas": {"raiz_baja": 0.13, "raiz_pitch": 18, "raiz_roll": 5, "inclina": 12, "giro": -8, "cuello": -22, "cola_yaw": 10,
                         "brazo": [[0.3, 0.4, -0.85], [0.4, 0.3, -0.9], [0.4, 0.2, -0.9], [0.3, 0.1, -1.0]],
                         "ala": [[-0.1, 0.85, 0.15], [-0.2, 0.9, -0.1], [-0.3, 0.9, -0.3]],
                         "cola": [[-1.0, 0.0, -0.15]] , "pies": "plantados"},
            "desplome": {"raiz_baja": 0.17, "raiz_pitch": 52, "raiz_roll": 8, "inclina": 14, "giro": 0, "cuello": -22, "cola_yaw": 8,
                         "brazo": [[0.7, 0.4, -0.5], [0.85, 0.35, -0.4], [0.9, 0.3, -0.3], [0.9, 0.2, -0.3]],
                         "ala": [[-0.1, 0.95, 0.1], [-0.2, 0.95, -0.2], [-0.3, 0.9, -0.3]],
                         "cola": [[-1.0, 0.1, -0.1]], "pies": "plantados", "suelo": True},
            "tendido": {"raiz_pitch": 88, "raiz_roll": 0, "inclina": 0, "giro": 0, "cuello": 0, "cola_yaw": 0,
                        "brazo": [[0.7, 0.75, -0.1], [0.75, 0.65, -0.1], [0.8, 0.6, -0.05], [0.9, 0.45, 0.0]],
                        "ala": [[0.0, 1.0, -0.05], [-0.1, 1.0, -0.12], [-0.2, 0.97, -0.15]],
                        "cola": [[-1.0, 0.0, 0.03]], "pierna": [[-1.0, 0.18, 0.04], [-1.0, 0.1, 0.0]],
                        "cabeza": [[0.7, 0.3, -0.5], [0.85, 0.25, -0.4]], "suelo": True},
        },
    },
}


def ud(v):
    return Vector(v).normalized()


def actualizar():
    bpy.context.view_layer.update()


class Figura:
    def __init__(self, arm, frente=-1, rig=None):
        self.arm = arm
        self.obj = next(o for o in bpy.data.objects if o.type == "MESH" and o.parent == arm) if any(
            o.type == "MESH" and o.parent == arm for o in bpy.data.objects) else next(o for o in bpy.data.objects if o.type == "MESH")
        self.A = SR.analizar(arm, frente=frente)
        self.f = Vector((0, frente, 0))
        self.u = Vector((0, 0, 1))
        self.r = self.f.cross(self.u)  # derecha del personaje (frente=-Y -> -X)
        bones = arm.data.bones
        reg = self.A["region"]
        cx = self.A["centro_x"]
        self.Mw = arm.matrix_world.to_3x3()
        self.H = {b.name: np.array(SR.cabeza_hueso(arm, b.name)) for b in bones}

        def lado(cadena):
            return float(np.dot(self.H[cadena[-1]] - np.array([cx, 0, 0]), np.array(self.r)))
        cad = self.A["cadenas"]
        self.brazos = {"der": max(cad["brazo"], key=lado), "izq": min(cad["brazo"], key=lado)}
        # un humanoide sin alas ni cola (p. ej. un esqueleto): cadenas vacias (las poses que las nombran las ignoran)
        alas = cad.get("ala") or []
        self.alas = {"der": max(alas, key=lado), "izq": min(alas, key=lado)} if alas else {"der": [], "izq": []}
        self.cola = max(cad["cola"], key=len) if cad.get("cola") else []
        ruta, x = [], bones[self.A["columna"]]
        while x is not None:
            ruta.append(x.name)
            x = x.parent
        self.tronco = list(reversed(ruta))  # raiz ... columna
        self.raiz = self.tronco[0]
        raiz_cabeza = next(b.name for b in bones[self.A["columna"]].children if reg[b.name] == "cabeza")
        cab = [b.name for b in SR.hijos_mas_largo(bones[raiz_cabeza])]
        self.cuello = cab[:2]            # primeros 2 huesos: cuello; el resto y la cabeza siguen
        self.cabeza = cab[1:]
        patas = [b for b in bones if reg[b.name] == "pierna" and (b.parent is None or reg[b.parent.name] != "pierna")]
        patas = [[x.name for x in SR.hijos_mas_largo(b)] for b in patas]
        self.piernas = {"der": max(patas, key=lado), "izq": min(patas, key=lado)}
        # rig atipico (p. ej. un esqueleto de Puppeteer cuyos brazos caen en `pierna` o la mano en `cabeza`): `_rig` del --params fija las cadenas a mano:
        # {"tronco": [raiz, columna...], "cuello": [huesos], "cabeza": [huesos], "brazos": {"der": [...], "izq": [...]}, "piernas": {"der": [...], "izq": [...]}}
        if rig:
            for k in ("brazos", "piernas", "cuello", "cabeza"):
                if k in rig:
                    setattr(self, k, rig[k])
            if "tronco" in rig:
                self.tronco = list(rig["tronco"])
                self.raiz = self.tronco[0]
        # mascara de vertices de ala (por pesos) para apoyar el cuerpo en el suelo sin contar las alas
        regs = {b.name: reg[b.name] for b in bones}
        vg = {g.index: regs.get(g.name) for g in self.obj.vertex_groups}
        n = len(self.obj.data.vertices)
        ala = np.zeros(n)
        tot = np.zeros(n)
        for v in self.obj.data.vertices:
            for g in v.groups:
                tot[v.index] += g.weight
                if vg.get(g.group) == "ala":
                    ala[v.index] += g.weight
        self.mask_ala = ala > 0.5 * np.maximum(tot, 1e-9)
        # pose base
        self.base_q, self.base_l = {}, {}
        act = bpy.data.actions.get("reposo")
        arm.animation_data_create()
        prev = arm.animation_data.action
        if act is not None:
            C_ = __import__("render_sprites")
            C_.asignar_accion(arm, act)
            bpy.context.scene.frame_set(int(round(act.frame_range[0])))
            actualizar()
        else:
            arm.animation_data.action = None
            for pb in arm.pose.bones:
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = (1, 0, 0, 0)
                pb.location = (0, 0, 0)
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
            self.base_q[pb.name] = pb.rotation_quaternion.copy()
            self.base_l[pb.name] = pb.location.copy()
        arm.animation_data.action = prev if act is None else None
        self.poner_base()
        self.suelo_z = self.min_z(sin_alas=True)
        # datos de IK de las piernas en la pose base: tobillo (cola del 2.o hueso) y plano de la rodilla
        self.ik = {}
        for lad, ch in self.piernas.items():
            pb0, pb1 = arm.pose.bones[ch[0]], arm.pose.bones[ch[1]]
            Hh, K, T = pb0.head.copy(), pb1.head.copy(), pb1.tail.copy()
            e = (T - Hh).normalized()
            polo = (K - Hh) - e * (K - Hh).dot(e)
            self.ik[lad] = {"T": T, "polo": polo.normalized(), "L1": (K - Hh).length, "L2": (T - K).length,
                            "dir_pie": [(arm.pose.bones[n_].tail - arm.pose.bones[n_].head).normalized() for n_ in ch[2:]]}

    # ---- utilidades de pose
    def poner_base(self):
        for pb in self.arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = self.base_q[pb.name]
            pb.location = self.base_l[pb.name]
            pb.scale = (1, 1, 1)
        actualizar()

    def d(self, a, b, c, lado="der"):
        """direccion (adelante, lateral, arriba) -> vector de mundo; en el lado izquierdo el lateral se espeja."""
        s = 1 if lado == "der" else -1
        return (self.f * a + self.r * (s * b) + self.u * c).normalized()

    def _aplicar(self, pb, Rm, centro):
        pb.matrix = Matrix.Translation(centro) @ Rm @ Matrix.Translation(-centro) @ pb.matrix
        actualizar()

    def girar(self, nombre, eje, grados, centro=None):
        if abs(grados) < 1e-9:
            return
        pb = self.arm.pose.bones[nombre]
        self._aplicar(pb, Matrix.Rotation(math.radians(grados), 4, Vector(eje).normalized()), pb.head.copy() if centro is None else centro)

    def apuntar(self, nombre, dire, k=1.0):
        pb = self.arm.pose.bones[nombre]
        v = (pb.tail - pb.head).normalized()
        q = v.rotation_difference(Vector(dire).normalized())
        if k != 1.0:
            q = Quaternion().slerp(q, k)
        self._aplicar(pb, q.to_matrix().to_4x4(), pb.head.copy())

    def trasladar(self, nombre, vec):
        pb = self.arm.pose.bones[nombre]
        pb.matrix = Matrix.Translation(Vector(vec)) @ pb.matrix
        actualizar()

    def min_z(self, sin_alas=True):
        dg = bpy.context.evaluated_depsgraph_get()
        ev = self.obj.evaluated_get(dg)
        me = ev.to_mesh()
        a = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", a)
        v = a.reshape(-1, 3) @ np.array(self.obj.matrix_world)[:3, :3].T + np.array(self.obj.matrix_world)[:3, 3]
        ev.to_mesh_clear()
        z = v[:, 2]
        return float(z[~self.mask_ala].min() if sin_alas else z.min())

    def ik_pierna(self, lado, k=1.0):
        """Muslo+canilla (2 primeros huesos de la pierna) hacia el tobillo de reposo; el resto del pie conserva su direccion de reposo."""
        ch = self.piernas[lado]
        d = self.ik[lado]
        pb0 = self.arm.pose.bones[ch[0]]
        Hh = pb0.head.copy()
        T = d["T"].copy()
        v = T - Hh
        L1, L2 = d["L1"], d["L2"]
        dist = min(max(v.length, abs(L1 - L2) + 1e-3), L1 + L2 - 1e-3)
        e = v.normalized()
        polo = d["polo"] - e * d["polo"].dot(e)
        polo = polo.normalized() if polo.length > 1e-6 else d["polo"]
        a = (L1 ** 2 - L2 ** 2 + dist ** 2) / (2 * dist)
        h = math.sqrt(max(L1 ** 2 - a ** 2, 0.0))
        K = Hh + e * a + polo * h
        Tc = Hh + e * dist
        self.apuntar(ch[0], K - Hh)
        self.apuntar(ch[1], Tc - self.arm.pose.bones[ch[1]].head)
        for nombre, dr in zip(ch[2:], d["dir_pie"]):
            self.apuntar(nombre, dr)

    # ---- construccion de una pose
    def pose(self, p, k=1.0, cuello_extra=0.0):
        """Aplica el diccionario p sobre la pose base. k escala angulos y fracciones de apuntado (k < 1 = a medio camino de la base)."""
        arm, f, r, u = self.arm, self.f, self.r, self.u
        self.poner_base()
        raiz = self.raiz
        # raiz: baja (pies plantados por IK), cabecea y se ladea
        if p.get("raiz_baja"):
            self.trasladar(raiz, (0, 0, -p["raiz_baja"] * k))
        if p.get("raiz_pitch"):
            self.girar(raiz, r, -p["raiz_pitch"] * k)   # + hacia delante (rotar sobre `r` en negativo inclina hacia delante)
        if p.get("raiz_roll"):
            self.girar(raiz, f, p["raiz_roll"] * k)
        # columna (sin la raiz): giro sobre el eje vertical (+ = hacia la izquierda del personaje) e inclinacion (+ = atras)
        espina = self.tronco[1:]
        for n in espina:
            self.girar(n, u, p.get("giro", 0) * k / max(1, len(espina)))
            self.girar(n, r, p.get("inclina", 0) * k / max(1, len(espina)))
        # cuello y cabeza (pitch negativo = baja la cabeza)
        for n in self.cuello:
            self.girar(n, r, p.get("cuello", 0) * k / len(self.cuello))
        if p.get("cabeza"):
            for n, dd in zip(self.cabeza[:len(p["cabeza"])], p["cabeza"]):
                self.apuntar(n, self.d(*dd), k)
        # brazos (der = el que ataca) y alas
        for lad in ("der", "izq"):
            if p.get("brazo") and (lad == "der" or p.get("brazo_izq")):
                dirs = p["brazo"] if lad == "der" else p["brazo_izq"]
                for n, dd in zip(self.brazos[lad], dirs):
                    self.apuntar(n, self.d(*dd, lado=lad), k)
            dirs = p.get("ala") if lad == "der" else p.get("ala_izq", p.get("ala"))
            if dirs:
                for n, dd in zip(self.alas[lad], dirs):
                    self.apuntar(n, self.d(*dd, lado=lad), k)
        # cola: yaw repartido, o direcciones explicitas
        if p.get("cola_yaw"):
            for n in self.cola:
                self.girar(n, u, p["cola_yaw"] * k / len(self.cola))
        if p.get("cola"):
            for n in self.cola:
                self.apuntar(n, self.d(*p["cola"][0]), k)
        # piernas
        if p.get("pies") == "plantados":
            for lad in ("der", "izq"):
                self.ik_pierna(lad)
        if p.get("pierna"):
            for lad in ("der", "izq"):
                for n, dd in zip(self.piernas[lad], list(p["pierna"]) + [p["pierna"][-1]] * 4):
                    self.apuntar(n, self.d(*dd, lado=lad), k)
        # apoyar lo mas bajo del cuerpo (sin alas) en el suelo
        if p.get("suelo"):
            dz = self.suelo_z - self.min_z(True)
            self.trasladar(raiz, (0, 0, dz))

    def clavar(self, frame):
        for pb in self.arm.pose.bones:
            pb.keyframe_insert("rotation_quaternion", frame=frame)
            pb.keyframe_insert("location", frame=frame)


def construir(fig, nombre, params):
    P = params[nombre]
    act = bpy.data.actions.new(nombre)
    act["orden"] = P.get("orden", {"garra": 5, "morir2": 6}.get(nombre, 9))
    act["loop"] = bool(P.get("loop", False))
    act.use_fake_user = True
    fig.arm.animation_data_create()
    fig.arm.animation_data.action = act
    for fr, clave in zip(P["frames"], P["secuencia"]):
        if clave == "base":
            fig.poner_base()
        elif clave == "recuperacion":
            q = P["recuperacion"]
            fig.pose(P["poses"][q["de"]], k=q["k"])
        else:
            fig.pose(P["poses"][clave])
        fig.clavar(fr)
    return act


def agachar(fig, cfg):
    """`_forma.postura`: encorva en TODOS los cuadros de las acciones dadas (reposo, caminar...) el tronco y el cuello (`inclina`/`cuello` en grados, + = atras,
    mismas convenciones que las poses). Se hornea en la accion: pasada 1 evalua y gira, pasada 2 escribe las claves (si no, las claves nuevas contaminan la evaluacion)."""
    arm = fig.arm
    rs = __import__("render_sprites")
    espina = fig.tronco[1:]
    for nom in cfg.get("acciones", []):
        act = bpy.data.actions.get(nom)
        if act is None:
            continue
        arm.animation_data_create()
        rs.asignar_accion(arm, act)
        f0, f1 = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
        huesos = list(espina) + list(fig.cuello)
        datos = {}
        for fr in range(f0, f1 + 1):
            bpy.context.scene.frame_set(fr)
            actualizar()
            for n in espina:
                fig.girar(n, fig.r, cfg.get("inclina", 0) / max(1, len(espina)))
            for n in fig.cuello:
                fig.girar(n, fig.r, cfg.get("cuello", 0) / len(fig.cuello))
            datos[fr] = {n: (arm.pose.bones[n].rotation_quaternion.copy(), arm.pose.bones[n].location.copy()) for n in huesos}
        for fr, d in datos.items():
            for n, (q, l) in d.items():
                pb = arm.pose.bones[n]
                pb.rotation_quaternion, pb.location = q, l
                pb.keyframe_insert("rotation_quaternion", frame=fr)
                pb.keyframe_insert("location", frame=fr)
        print("postura", nom, "frames", f0, f1)
    arm.animation_data.action = None


def escalar_huesos(arm, escalas):
    """`_forma.escalas`: {hueso: factor | [x, y, z]} escala en pose LOCAL igual en todos los cuadros (restriccion Limit Scale; y = largo del hueso)."""
    for nombre, f in escalas.items():
        fx, fy, fz = (f, f, f) if not isinstance(f, (list, tuple)) else f
        pb = arm.pose.bones[nombre]
        for c in list(pb.constraints):
            if c.name == "exagerar":
                pb.constraints.remove(c)
        c = pb.constraints.new("LIMIT_SCALE")
        c.name = "exagerar"
        c.owner_space = "LOCAL"
        for ax, v in zip("xyz", (fx, fy, fz)):
            setattr(c, "use_min_" + ax, True)
            setattr(c, "use_max_" + ax, True)
            setattr(c, "min_" + ax, v)
            setattr(c, "max_" + ax, v)
        c.use_transform_limit = False


def fusionar(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            fusionar(a[k], v)
        else:
            a[k] = v
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", default=None)
    ap.add_argument("--acciones", default="garra,morir2")
    ap.add_argument("--frente", type=float, default=-1)
    ap.add_argument("--params", default=None, help="JSON que se fusiona sobre PARAMS")
    ap.add_argument("--solo-poses", action="store_true")
    args = C.args_tras_guiones(ap)
    bpy.ops.wm.open_mainfile(filepath=args.entrada)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    params = copy.deepcopy(PARAMS)
    if args.params:
        fusionar(params, json.loads(args.params))
    forma = params.get("_forma") or {}
    if forma.get("postura"):       # encorvar reposo/caminar ANTES de crear la figura: asi la pose base de las acciones nuevas ya va encorvada
        agachar(Figura(arm, frente=int(args.frente), rig=params.get("_rig")), forma["postura"])
    fig = Figura(arm, frente=int(args.frente), rig=params.get("_rig"))
    print("raiz", fig.raiz, "tronco", fig.tronco, "cuello", fig.cuello, "cabeza", fig.cabeza)
    print("brazos", fig.brazos, "alas", fig.alas, "cola", fig.cola, "piernas", fig.piernas)
    print("suelo_z (base, sin alas)", round(fig.suelo_z, 4), "ejes: f", tuple(fig.f), "r", tuple(fig.r))
    if args.solo_poses:
        return
    for nombre in args.acciones.split(","):
        if bpy.data.actions.get(nombre):
            bpy.data.actions.remove(bpy.data.actions[nombre])
        construir(fig, nombre, params)
        print("accion", nombre, "frames", params[nombre]["frames"], "duraciones", params[nombre]["duraciones"])
    fig.arm.animation_data.action = None
    fig.poner_base()
    if forma.get("escalas"):
        escalar_huesos(fig.arm, forma["escalas"])
    bpy.ops.wm.save_as_mainfile(filepath=args.salida)
    print("guardado", args.salida)


if __name__ == "__main__":
    main()
