"""Mide el DESAJUSTE EN PIXELES de las uniones al MEZCLAR capas de cuerpo de dos modelos (dos juegos de armadura con el mismo esqueleto).

Uso (python con numpy; el de Blender sirve):
  python unir_capas.py --a <hojas_A> --b <hojas_B> [--base <hojas_C>] [--acciones reposo,caminar] [--salida informe.json] [--pares cabeza:torso,torso:brazos,torso:piernas]

<hojas_X> = carpeta de hojas de un modelo con capas de cuerpo (`hojas_base/` de `assetgen sprites`, con sheets.json `capas`). Los dos modelos deben
haberse renderizado ALINEADOS (`render: {igual_que: <meta.json del otro>}`): MISMA celda, mismo pivote, mismos frames y duraciones. Se comprueba y,
si algo difiere, FALLA (Godot apila las hojas por indice de celda sin realinear; aqui se mide igual, apilando por indice, sin alinear por pivote).

--base <hojas_C>: mide los huecos con un CUERPO BASE COMPLETO debajo de la pila (la hoja principal de C, p. ej. el Caido en harapos entero): lo que la
mezcla deja transparente pero el cuerpo base cubre ya no cuenta como hueco. Es la solucion para tapar las rendijas de las uniones.

Para cada par de capas vecinas (X, Y) se mide, frame a frame (accion x direccion x frame), el caso MEZCLADO peor de los dos: X de A con Y de B y
X de B con Y de A. La union de un modelo M es su linea de contacto J_M = pixeles de X_M junto a pixeles de Y_M (o al reves).
  desplaz_medio / desplaz_p95 / desplaz_max   distancia en px (Chebyshev) de los puntos de J_A a los de J_B y viceversa (cuanto se mueve la costura)
  huecos_por_frame / huecos_max               pixeles transparentes del mezclado (con el cuerpo base debajo si hay --base), dentro de la franja de 3 px de
                                              las costuras, RODEADOS (opacos a ambos lados en x o en y a menos de 3 px) y que en el modelo original
                                              eran del personaje: rendijas visibles
  solape_por_frame                            pixeles opacos en ambas capas a la vez (X_mezcla y Y_mezcla): lo cubre el orden de pila, es informativo
Veredicto por par: `ok` (desplaz_medio <= 1 y huecos <= 1 px/frame), `justo` (<= 2 y <= 4), `mal` (el resto).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _comun as C
import compat_hojas as CH

PARES = [("cabeza", "torso"), ("torso", "brazos"), ("torso", "piernas")]


def dilatar(m, r=1):
    out = m.copy()
    for _ in range(r):
        n = out.copy()
        n[1:] |= out[:-1]
        n[:-1] |= out[1:]
        n[:, 1:] |= out[:, :-1]
        n[:, :-1] |= out[:, 1:]
        out = n
    return out


def cargar(carpeta):
    sh = json.load(open(os.path.join(carpeta, "sheets.json")))
    caps = {c["nombre"]: c["carpeta"] for c in sh.get("capas") or []}
    return sh, caps


class Modelo:
    """Hojas de un modelo. `mascara` devuelve la celda tal cual (por indice, SIN realinear por pivote: las hojas ya se comprobaron compatibles)."""

    def __init__(self, carpeta):
        self.sh, self.caps = cargar(carpeta)
        self.dir = carpeta
        self._cache = {}

    def hoja(self, capa, accion):
        k = (capa, accion)
        if k not in self._cache:
            if capa is None:        # cuerpo completo (hoja principal)
                ruta = os.path.join(self.dir, self.sh["acciones"][accion]["archivo"])
            else:
                ruta = os.path.join(self.dir, self.caps[capa], self.sh["acciones"][accion]["archivo"])
            self._cache[k] = C.leer_png(ruta)[..., 3] > 0
        return self._cache[k]

    def mascara(self, capa, accion, fila, frame):
        W, H = self.sh["celda"]
        return self.hoja(capa, accion)[fila * H:(fila + 1) * H, frame * W:(frame + 1) * W]


def union(x, y):
    """Linea de contacto: pixeles de x junto a y y de y junto a x."""
    return (dilatar(y) & x) | (dilatar(x) & y)


def dist_cheb(P, Q):
    """Distancia de Chebyshev de cada punto de P (n,2) al mas cercano de Q (m,2)."""
    d = np.abs(P[:, None, :] - Q[None, :, :]).max(2)
    return d.min(1)


def rodeado(vacio, opaco, r=3):
    """Pixeles `vacio` con opaco a ambos lados en x (a <= r px) o en y."""
    h, w = opaco.shape
    izq, der, arr, aba = (np.zeros_like(opaco) for _ in range(4))
    for k in range(1, r + 1):
        izq[:, k:] |= opaco[:, :-k]
        der[:, :-k] |= opaco[:, k:]
        arr[k:] |= opaco[:-k]
        aba[:-k] |= opaco[k:]
    return vacio & ((izq & der) | (arr & aba))


def medir_par(A, B, accion, X, Y, filas, base=None):
    nf = A.sh["acciones"][accion]["frames"]
    if nf != B.sh["acciones"][accion]["frames"]:
        raise SystemExit("la accion %s tiene %d frames en A y %d en B: renderiza B con render.igual_que" % (accion, nf, B.sh["acciones"][accion]["frames"]))
    des, huecos, solape = [], [], []
    for fila in filas:
        for f in range(nf):
            XA, YA = A.mascara(X, accion, fila, f), A.mascara(Y, accion, fila, f)
            XB, YB = B.mascara(X, accion, fila, f), B.mascara(Y, accion, fila, f)
            BS = base.mascara(None, accion, fila, f) if base is not None else None
            JA, JB = union(XA, YA), union(XB, YB)
            if not JA.any() or not JB.any():
                continue
            pa, pb = np.argwhere(JA), np.argwhere(JB)
            d_ab, d_ba = dist_cheb(pa, pb), dist_cheb(pb, pa)
            des.append((float(np.r_[d_ab, d_ba].mean()), float(np.percentile(np.r_[d_ab, d_ba], 95)), float(np.r_[d_ab, d_ba].max())))
            banda = dilatar(JA | JB, 3)
            peor_h, peor_s = 0, 0
            for (x_, y_) in ((XA, YB), (XB, YA)):                 # los dos mezclados
                mezcla = x_ | y_ if BS is None else (x_ | y_ | BS)       # con --base el cuerpo completo rellena lo que la mezcla deja vacio
                original = (XA | YA) | (XB | YB)                   # el personaje en cualquiera de los dos originales
                h = int((rodeado(~mezcla & banda, mezcla) & original).sum())
                peor_h = max(peor_h, h)
                peor_s = max(peor_s, int((x_ & y_ & banda).sum()))
            huecos.append(peor_h)
            solape.append(peor_s)
    if not des:
        return None
    d = np.array(des)
    return {"frames": len(des), "desplaz_medio": round(float(d[:, 0].mean()), 2), "desplaz_p95": round(float(np.percentile(d[:, 1], 95)), 2),
            "desplaz_max": round(float(d[:, 2].max()), 2), "huecos_por_frame": round(float(np.mean(huecos)), 2), "huecos_max": int(max(huecos)),
            "solape_por_frame": round(float(np.mean(solape)), 2)}


def veredicto(m):
    if m["desplaz_medio"] <= 1 and m["huecos_por_frame"] <= 1:
        return "ok"
    if m["desplaz_medio"] <= 2 and m["huecos_por_frame"] <= 4:
        return "justo"
    return "mal"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--base", default=None, help="hojas de un cuerpo completo que va DEBAJO de la pila (mide los huecos con el)")
    ap.add_argument("--acciones", default=None)
    ap.add_argument("--pares", default=None, help="X:Y,X:Y (defecto cabeza:torso,torso:brazos,torso:piernas)")
    ap.add_argument("--salida", default=None)
    a = C.args_tras_guiones(ap)
    A, B = Modelo(a.a), Modelo(a.b)
    base = Modelo(a.base) if a.base else None
    acciones = a.acciones.split(",") if a.acciones else [x for x in A.sh["acciones"] if x in B.sh["acciones"]]
    # celda, pivote, direcciones, frames y duraciones IGUALES (se apila por indice, sin realinear): si no, no hay medida que valga
    modelos = {"A": CH.cargar(a.a), "B": CH.cargar(a.b)}
    if base is not None:
        modelos["base"] = CH.cargar(a.base)
    CH.exigir(modelos, acciones=acciones)
    pares = [tuple(p.split(":")) for p in a.pares.split(",")] if a.pares else PARES
    filas = range(len(A.sh["direcciones"]))
    informe = {"a": a.a, "b": a.b, "base": a.base, "celda": A.sh["celda"], "pivote": A.sh["pivote"], "pares": {}}
    for X, Y in pares:
        for m in (A, B):
            if X not in m.caps or Y not in m.caps:
                raise SystemExit("el modelo %s no tiene las capas %s y %s" % (m.dir, X, Y))
        por_accion = {}
        for acc in acciones:
            r = medir_par(A, B, acc, X, Y, filas, base)
            if r:
                por_accion[acc] = r
        if not por_accion:
            continue
        tot = {k: round(float(np.average([v[k] for v in por_accion.values()], weights=[v["frames"] for v in por_accion.values()])), 2)
               for k in ("desplaz_medio", "desplaz_p95", "huecos_por_frame", "solape_por_frame")}
        tot["desplaz_max"] = max(v["desplaz_max"] for v in por_accion.values())
        tot["huecos_max"] = max(v["huecos_max"] for v in por_accion.values())
        tot["frames"] = sum(v["frames"] for v in por_accion.values())
        tot["veredicto"] = veredicto(tot)
        informe["pares"]["%s:%s" % (X, Y)] = {"total": tot, "por_accion": por_accion}
        print("%-16s desplaz medio %.2f px (p95 %.1f, max %.0f) | huecos %.2f px/frame (max %d) | solape %.1f px/frame | %d frames -> %s" % (
            "%s-%s" % (X, Y), tot["desplaz_medio"], tot["desplaz_p95"], tot["desplaz_max"], tot["huecos_por_frame"], tot["huecos_max"],
            tot["solape_por_frame"], tot["frames"], tot["veredicto"]))
    if a.salida:
        json.dump(informe, open(a.salida, "w"), indent=1)
        print("informe:", a.salida)


if __name__ == "__main__":
    main()
