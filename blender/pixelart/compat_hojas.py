"""Compatibilidad de hojas para MEZCLAR capas de cuerpo de modelos distintos (python puro, sin numpy).

Godot apila las hojas de las capas POR INDICE de celda (frame k, fila de la direccion d) sin realinear nada: dos modelos solo se pueden mezclar si
TODAS sus hojas (cuerpo y cada capa) comparten celda, pivote, direcciones, acciones, cantidad y orden de frames y duraciones (el mismo instante
del clip). `problemas()` lista lo que no cuadra; `exigir()` falla en voz alta (SystemExit) con la lista.

Un "modelo" es la carpeta de hojas de `assetgen sprites` (`<salida>/hojas_base`, con sheets.json y `capa_<region>/sheets.json`).
Si junto a las hojas esta el render comun (`<salida>/render/comun/meta.json`) tambien se compara `lista_frames` (los frames del clip elegidos).
"""
import json
import os

CLAVES_ACCION = ("frames", "ancho", "alto", "filas", "duracion")


def cargar(carpeta):
    """{'dir', 'sh' (sheets.json del cuerpo), 'capas': {nombre: sheets.json de la capa}, 'orden': {nombre: orden}, 'frames': {accion: lista_frames}|None}"""
    sh = json.load(open(os.path.join(carpeta, "sheets.json")))
    capas, orden = {}, {}
    for c in sh.get("capas") or []:
        capas[c["nombre"]] = json.load(open(os.path.join(carpeta, c["carpeta"], "sheets.json")))
        orden[c["nombre"]] = c.get("orden", 0)
    meta = os.path.join(os.path.dirname(os.path.abspath(carpeta)), "render", "comun", "meta.json")
    frames = None
    if os.path.exists(meta):
        try:
            frames = {a: v.get("lista_frames") for a, v in (json.load(open(meta)).get("acciones") or {}).items()}
        except (OSError, ValueError):
            frames = None
    return {"dir": carpeta, "sh": sh, "capas": capas, "orden": orden, "frames": frames}


def _huella(sh):
    """Lo que debe coincidir entre dos hojas (cuerpo o capa) de modelos distintos."""
    return {"celda": list(sh["celda"]), "pivote": list(sh["pivote"]), "direcciones": list(sh["direcciones"]),
            "acciones": {a: {k: v.get(k) for k in CLAVES_ACCION} for a, v in sh["acciones"].items()},
            "orden_acciones": list(sh["acciones"])}


def problemas(modelos, acciones=None, capas=None):
    """`modelos` = {nombre: cargar(...)}; compara todo contra el primero. `acciones`: solo esas; `capas`: solo esas ranuras (de cada modelo que las tenga).
    Devuelve la lista de frases de lo que no coincide (vacia = apilables por indice)."""
    nombres = list(modelos)
    if len(nombres) < 2:
        return []
    out = []
    ref_n = nombres[0]
    ref = modelos[ref_n]

    def comparar(donde_a, ha, donde_b, hb):
        for k in ("celda", "pivote", "direcciones", "orden_acciones"):
            if ha[k] != hb[k]:
                out.append(f"{k}: {donde_a} {ha[k]} != {donde_b} {hb[k]}")
        for a in ha["acciones"]:
            if acciones and a not in acciones:
                continue
            if a not in hb["acciones"]:
                out.append(f"accion '{a}': esta en {donde_a} y no en {donde_b}")
                continue
            for k in CLAVES_ACCION:
                va, vb = ha["acciones"][a][k], hb["acciones"][a][k]
                if va != vb:
                    out.append(f"accion '{a}' {k}: {donde_a} {va} != {donde_b} {vb}")

    for n in nombres:
        m = modelos[n]
        if n != ref_n:
            comparar(f"{ref_n}", _huella(ref["sh"]), f"{n}", _huella(m["sh"]))
        for cap, shc in m["capas"].items():          # cada capa debe coincidir con el cuerpo de su propio modelo (y por tanto con los demas)
            if capas and cap not in capas:
                continue
            comparar(f"{n}", _huella(m["sh"]), f"{n}/capa_{cap}", _huella(shc))
        if n != ref_n and ref["frames"] and m["frames"]:
            for a, fr in ref["frames"].items():
                if (not acciones or a in acciones) and a in m["frames"] and fr != m["frames"][a]:
                    out.append(f"accion '{a}' frames del clip: {ref_n} {fr} != {n} {m['frames'][a]}")
    return out


def exigir(modelos, **kw):
    p = problemas(modelos, **kw)
    if p:
        raise SystemExit("las hojas no se pueden apilar por indice de celda (Godot no realinea): hay que rehacerlas con `render.igual_que`:\n  - "
                         + "\n  - ".join(p[:12]) + (f"\n  ... y {len(p) - 12} mas" if len(p) > 12 else ""))


def comprobar_celda(izq, der, abajo, arriba, celda, pivote, tolerancia=0.5):
    """Celda y pivote IMPUESTOS (render.igual_que / render.celda): la silueta maxima de todas las poses (px a cada lado del pivote, margen incluido) debe
    caber. Si no cabe falla diciendo cuanto falta y la celda minima: hay que ampliarla en TODOS los modelos (la referencia manda)."""
    import math
    W, H = celda
    px, py = pivote
    necesita = {"izq": izq, "der": der, "abajo": abajo, "arriba": arriba}
    hay = {"izq": px, "der": W - px, "abajo": H - py, "arriba": py}
    falta = {k: int(math.ceil(necesita[k] - hay[k] - tolerancia)) for k in hay if necesita[k] > hay[k] + tolerancia}
    if not falta:
        return
    px_n = int(math.ceil(max(necesita["izq"], necesita["der"])))
    pa_n, pb_n = int(math.ceil(necesita["arriba"])), int(math.ceil(necesita["abajo"]))
    Wn, Hn = 2 * px_n + (2 * px_n) % 2, pa_n + pb_n + (pa_n + pb_n) % 2
    raise SystemExit("la celda fija %dx%d (pivote %d,%d) no cabe: faltan px %s. Celda minima para ESTE modelo: %dx%d con pivote [%d, %d]. Ampliala en TODOS "
                     "los modelos que se mezclan (`render: {celda: [W, H], pivote_px: [X, Y]}` en el yaml de la referencia; los demas la heredan con igual_que)."
                     % (W, H, px, py, falta, Wn, Hn, Wn // 2, pa_n + (Hn - pa_n - pb_n)))
