"""Planes de redibujo con Qwen-Image-Edit-2511 (`assetgen editar`) para los sprites de un personaje. Solo libreria estandar.

Cada trabajo redibuja UNA pose clave: imagenes = [concepto (identidad y estilo), guia de profundidad de la pose (pose, orientacion y camara),
ancla (el mismo personaje ya redibujado: mantiene el diseno)]. Id de trabajo = `<accion>_<dir>_<k>_qp` (k = indice del frame clave). Solo se
planean las direcciones REALES de cada accion (layout.json `direcciones`: 5 si el personaje se espeja, 8 si no).

Dos planes porque el ancla sale del propio redibujo:
  "ancla": la accion ancla (p. ej. caminar): k = 0 de cada direccion solo con [concepto, guia]; el resto de sus frames anclan al k = 0 de su direccion
           (`{"gen": id}` si ese trabajo va en el mismo plan; `{"ref": ...}` si ya existe en disco: asi se puede reanudar).
  "resto": las demas acciones, ancladas al k = 0 de la accion ancla de su direccion (`{"ref": <crudo>/<ancla>_<dir>_0_qp.png}`; debe existir
           antes de correr este plan).
Las rutas `ref` son relativas a la carpeta del layout.json (`--entrada` de `assetgen editar`).

Uso suelto: python3 plan_redibujo.py --layout salida/layout.json --concepto refs/concepto.png --descripcion "..." --ancla caminar --salida planes/
"""
import argparse
import json
import os

# frase de orientacion por direccion (se = vista tres cuartos de frente: la del concepto, sin frase)
ORIENTACION = {"s": "The character faces the viewer.", "se": "", "e": "The character faces to the right, side view.",
               "ne": "The character is seen from behind, turned to the right.", "n": "The character is seen from behind.",
               "nw": "The character is seen from behind, turned to the left.", "w": "The character faces to the left, side view.",
               "sw": "The character faces the viewer, turned to the left."}
# frase de la accion (por nombre de accion; se puede cambiar por accion en el yaml con `frase:`). La accion ancla no lleva frase.
FRASE_ACCION = {"reposo": "The character is standing idle, breathing.", "correr": "The character is running.",
                "golpe": "The character is attacking with a powerful claw swipe.", "morir": "The character is collapsing and falling dead to the ground.",
                "garra": "The character is attacking with a powerful downward claw swipe.",
                "morir2": "The character is collapsing and falling dead face down, wings spread."}
SUFIJO_ANCLA = " Keep every design detail, color and armor piece identical to image 3; only the pose changes to match image 2."


def prompt(descripcion, direccion, frase=None, con_ancla=False, orientaciones=None):
    """Prompt de un trabajo. `descripcion`: rasgos del diseno ("same armored dragon warrior design: ...")."""
    o = (orientaciones or ORIENTACION).get(direccion, "")
    p = (f"Draw the exact character from image 1 - {descripcion} - but in the exact body pose, orientation and camera angle shown by the depth map "
         f"in image 2. {o + ' ' if o else ''}The new pose must match image 2 exactly, not the pose of image 1. Pixel art style and palette of "
         f"image 1, dark outlines, full body, plain white background, no ground, no shadow.")
    if frase:
        p += " " + frase
    if con_ancla:
        p += SUFIJO_ANCLA
    return p


def _rel(*partes):
    return "/".join(p.strip("/") for p in partes if p)


def _poses(a):
    return [(d, k) for d in a["direcciones"] for k in range(int(a["frames"]))]


def generar(layout, concepto_ref, descripcion, ancla=None, frases=None, orientaciones=None, semilla=11, pasos=8, lado=1024,
            existe=lambda ref: False):
    """layout = contenido de layout.json (rutas relativas). Devuelve {"ancla": plan|None, "resto": plan|None}.
    existe(ref_relativo) -> bool: si un redibujo ya esta en disco (reanudar sin depender de {"gen"})."""
    acc = layout["acciones"]
    usuario = dict(frases or {})
    frases = dict(FRASE_ACCION, **usuario)   # la accion ancla solo lleva la frase si el usuario la da
    if ancla and ancla not in acc:
        raise ValueError(f"la accion ancla '{ancla}' no esta entre las acciones: {', '.join(acc)}")
    base = {"width": lado, "height": lado, "steps": pasos, "lora": True, "true_cfg": 1.0}

    def prof(nom, d, k):
        from_ = acc[nom]
        return {"ref": _rel(from_["guias"], f"{nom}_{d}_{k}_prof.png")}

    def crudo(nom, d, k):
        return _rel(acc[nom]["crudo"], f"{nom}_{d}_{k}_qp.png")

    def job(nom, d, k, imgs, con_ancla, frase):
        return {"id": f"{nom}_{d}_{k}_qp", "seed": semilla, "prompt": prompt(descripcion, d, frase, con_ancla, orientaciones),
                "imagenes": [{"ref": concepto_ref}, prof(nom, d, k)] + imgs}

    p_ancla = None
    if ancla:
        jobs = []
        a = acc[ancla]
        for d, k in _poses(a):
            if k == 0:
                jobs.append(job(ancla, d, k, [], False, usuario.get(ancla)))
            else:
                cero = crudo(ancla, d, 0)
                jobs.append(job(ancla, d, k, [{"ref": cero} if existe(cero) else {"gen": f"{ancla}_{d}_0_qp"}], True, usuario.get(ancla)))
        p_ancla = dict(base, jobs=jobs)
    jobs = []
    for nom, a in acc.items():
        if nom == ancla:
            continue
        for d, k in _poses(a):
            if ancla:
                if d not in acc[ancla]["direcciones"]:
                    raise ValueError(f"'{nom}' tiene la direccion '{d}' que la accion ancla '{ancla}' no redibuja (no hay ancla para ella)")
                jobs.append(job(nom, d, k, [{"ref": crudo(ancla, d, 0)}], True, frases.get(nom)))
            else:
                jobs.append(job(nom, d, k, [], False, frases.get(nom)))
    return {"ancla": p_ancla, "resto": dict(base, jobs=jobs) if jobs else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--concepto", required=True, help="ruta del concepto relativa a la carpeta del layout")
    ap.add_argument("--descripcion", required=True)
    ap.add_argument("--ancla", help="accion ancla (p. ej. caminar)")
    ap.add_argument("--semilla", type=int, default=11)
    ap.add_argument("--salida", required=True, help="carpeta: escribe plan_ancla.json y plan_resto.json")
    a = ap.parse_args()
    raiz = os.path.dirname(os.path.abspath(a.layout))
    planes = generar(json.load(open(a.layout)), a.concepto, a.descripcion, a.ancla, semilla=a.semilla,
                     existe=lambda ref: os.path.exists(os.path.join(raiz, ref)))
    os.makedirs(a.salida, exist_ok=True)
    for k, p in planes.items():
        if p:
            json.dump(p, open(os.path.join(a.salida, f"plan_{k}.json"), "w"), indent=1, ensure_ascii=False)
            print(k, len(p["jobs"]), "trabajos")


if __name__ == "__main__":
    main()
