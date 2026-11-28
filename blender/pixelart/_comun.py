"""Utilidades compartidas por los scripts de blender/pixelart (solo numpy; bpy opcional).

No es un script ejecutable: lo importan simplificar.py, render_sprites.py y
postproceso_sprites.py (que añaden su propia carpeta a sys.path).
"""
import os
import re
import struct
import sys
import zlib

import numpy as np

DIRECCIONES = ["s", "se", "e", "ne", "n", "nw", "w", "sw"]


def args_tras_guiones(parser):
    """Parsea los argumentos que van tras `--` (Blender) o todos si se corre con python normal."""
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    return parser.parse_args(argv)


# ---------------------------------------------------------------- color
def srgb_a_lineal(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lineal_a_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def srgb_a_oklab(rgb):
    """rgb sRGB 0..1 (N,3) -> OKLab (N,3)."""
    lin = srgb_a_lineal(rgb)
    lms = np.cbrt(lin @ _M1.T)
    return lms @ _M2.T


def oklab_a_srgb(lab):
    lms = np.asarray(lab, dtype=np.float64) @ np.linalg.inv(_M2).T
    lin = (lms ** 3) @ np.linalg.inv(_M1).T
    return lineal_a_srgb(lin)


def pixeles_concepto(rutas, lado=256):
    """Pixeles de color (N,3, sRGB 0..1) de imagenes de concepto en pixel art, sin el fondo: descarta los claros y poco
    saturados (blanco y sombras grises); los oscuros (contorno) se quedan. Cada imagen se reduce a ~`lado` px por
    vecino mas cercano. Misma mascara que extraer_paleta.py."""
    pts = []
    for ruta in rutas:
        im = leer_png(ruta)[..., :3]
        paso = max(1, im.shape[0] // lado)
        rgb = im[::paso, ::paso].reshape(-1, 3).astype(np.float32) / 255.0
        mx, mn = rgb.max(1), rgb.min(1)
        sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
        pts.append(rgb[~((sat < 0.18) & (mx > 0.3))])
    return np.concatenate(pts)


def fondo_silueta(rgb, alfa=None, umbral=232, franja=1):
    """Mascara del fondo (H,W) bool de una imagen (H,W,3) uint8 SIN mirar la saturacion: si hay `alfa` con transparencia, fondo = alfa < 128;
    si no, relleno 4-conexo desde el borde de los pixeles casi blancos (min canal >= umbral), mas `franja` px de claros pegados. Los grises
    y blancos de DENTRO de la figura (armadura plateada, dientes) no se tocan porque no se conectan con el borde."""
    if alfa is not None and (alfa < 250).any():
        return alfa < 128
    h, w, _ = rgb.shape
    cand = rgb.min(2) >= umbral
    m = np.zeros((h, w), bool)
    m[0, :], m[-1, :], m[:, 0], m[:, -1] = cand[0, :], cand[-1, :], cand[:, 0], cand[:, -1]
    for _ in range(h + w):
        n = m.copy()
        n[1:] |= m[:-1]
        n[:-1] |= m[1:]
        n[:, 1:] |= m[:, :-1]
        n[:, :-1] |= m[:, 1:]
        n &= cand
        if (n == m).all():
            break
        m = n
    claro = rgb.min(2) >= 200
    for _ in range(franja):
        n = m.copy()
        n[1:] |= m[:-1]
        n[:-1] |= m[1:]
        n[:, 1:] |= m[:, :-1]
        n[:, :-1] |= m[:, 1:]
        m = m | (n & claro)
    return m


def pixeles_figura(rutas, lado=256, mascaras=None):
    """Pixeles de color (N,3, sRGB 0..1) de la FIGURA de cada imagen, quitando el fondo por silueta (no por saturacion): alfa si la imagen
    lo trae; si no, relleno desde el borde de los casi blancos; o, si `mascaras` (una ruta PNG por imagen, p. ej. <pose>_prof.png; opaco =
    figura, valor > 8 en R o en alfa) se da, esa mascara. Los grises/plateados y los oscuros interiores se quedan. Cada imagen se reduce a
    ~`lado` px por vecino mas cercano."""
    pts = []
    for i, ruta in enumerate(rutas):
        im = leer_png(ruta)
        paso = max(1, im.shape[0] // lado)
        im = im[::paso, ::paso]
        rgb = im[..., :3]
        if mascaras is not None:
            mk = leer_png(mascaras[i])[::paso, ::paso]
            if mk.shape[:2] != rgb.shape[:2]:
                raise ValueError("mascara %s no coincide con %s" % (mascaras[i], ruta))
            bg = (mk[..., 3] < 128) if mk[..., 3].min() < 250 else (mk[..., 0] <= 8)
        else:
            bg = fondo_silueta(rgb, im[..., 3])
        pts.append(rgb[~bg].astype(np.float32) / 255.0)
    return np.concatenate(pts)


def kmeans(lab, k, iteraciones=30, semilla=1, max_puntos=60000):
    """k-means++ en numpy sobre puntos (N,3). Devuelve centros (k,3)."""
    rng = np.random.default_rng(semilla)
    pts = lab
    if len(pts) > max_puntos:
        pts = pts[rng.choice(len(pts), max_puntos, replace=False)]
    k = min(k, len(np.unique(np.round(pts, 4), axis=0)))
    cen = [pts[rng.integers(len(pts))]]
    d2 = ((pts - cen[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else None
        cen.append(pts[rng.choice(len(pts), p=p)])
        d2 = np.minimum(d2, ((pts - cen[-1]) ** 2).sum(1))
    cen = np.array(cen)
    for _ in range(iteraciones):
        idx = asignar(pts, cen)
        nuevo = cen.copy()
        for j in range(k):
            m = idx == j
            if m.any():
                nuevo[j] = pts[m].mean(0)
        if np.allclose(nuevo, cen, atol=1e-5):
            cen = nuevo
            break
        cen = nuevo
    return cen


def asignar(pts, cen, bloque=200000):
    """Índice del centro más cercano para cada punto (por bloques)."""
    out = np.empty(len(pts), dtype=np.int32)
    for i in range(0, len(pts), bloque):
        p = pts[i:i + bloque]
        d = ((p[:, None, :] - cen[None, :, :]) ** 2).sum(2)
        out[i:i + bloque] = d.argmin(1)
    return out


def hex_a_rgb(h):
    h = h.strip().lstrip("#")
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def rgb_a_hex(rgb):
    v = np.clip(np.round(np.asarray(rgb) * 255), 0, 255).astype(int)
    return "#%02x%02x%02x" % tuple(v)


def cargar_paleta(spec):
    """`spec`: ruta a un PNG (colores únicos, solo opacos), ruta a .txt/.hex (un hex por linea) o
    lista 'ff0000,00ff00,...'. Devuelve array (K,3) sRGB 0..1."""
    if os.path.isfile(spec):
        if spec.lower().endswith(".png"):
            px = leer_png(spec)
            px = px[px[..., 3] > 127][:, :3] if px.shape[-1] == 4 else px.reshape(-1, 3)
            return np.unique(px, axis=0).astype(np.float64) / 255.0
        txt = open(spec).read()
    else:
        txt = spec
    cols = re.findall(r"#?([0-9a-fA-F]{6})\b", txt)
    if not cols:
        raise SystemExit("paleta no válida: %s" % spec)
    return np.array([hex_a_rgb(c) for c in cols])


# ---------------------------------------------------------------- PNG
def escribir_png(ruta, arr):
    """Escribe un array uint8 (H,W,4) o (H,W,3) como PNG (sin dependencias)."""
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, c = arr.shape
    tipo = {3: 2, 4: 6}[c]
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
    with open(ruta, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, tipo, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def leer_png(ruta):
    """Lee un PNG 8 bit a uint8 (H,W,C), fila 0 = arriba. Usa PIL si existe; si no, decodificador propio."""
    try:
        from PIL import Image
        im = Image.open(ruta)
        return np.array(im.convert("RGBA"))
    except ImportError:
        pass
    try:
        import bpy
    except ImportError:
        return _decodificar_png(ruta)
    return _leer_png_bpy(ruta)


def _leer_png_bpy(ruta):
    """Lectura exacta con bpy.data.images (PNG 8 bit): valores sRGB codificados, alfa sin premultiplicar."""
    import bpy
    im = bpy.data.images.load(ruta, check_existing=False)
    try:
        im.alpha_mode = "CHANNEL_PACKED"
        im.colorspace_settings.name = "Non-Color"
        w, h = im.size
        a = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(a)
    finally:
        bpy.data.images.remove(im)
    a = np.round(a.reshape(h, w, 4) * 255).astype(np.uint8)
    return a[::-1].copy()


def _decodificar_png(ruta):
    d = open(ruta, "rb").read()
    pos, idat, plte = 8, b"", None
    while pos < len(d):
        n, t = struct.unpack(">I4s", d[pos:pos + 8])
        cuerpo = d[pos + 8:pos + 8 + n]
        if t == b"IHDR":
            w, h, prof, tipo, _, _, ent = struct.unpack(">IIBBBBB", cuerpo)
        elif t == b"IDAT":
            idat += cuerpo
        elif t == b"PLTE":
            plte = np.frombuffer(cuerpo, np.uint8).reshape(-1, 3)
        pos += 12 + n
    if prof != 8 or ent != 0 or tipo not in (2, 6, 3):
        raise SystemExit("PNG no soportado por el decodificador propio (usa 8 bit sin entrelazado)")
    nc = {2: 3, 6: 4, 3: 1}[tipo]
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + w * nc)
    out = np.zeros((h, w * nc), np.int32)
    for y in range(h):
        f, fila = raw[y, 0], raw[y, 1:].astype(np.int32)
        prev = out[y - 1] if y else np.zeros(w * nc, np.int32)
        if f == 0:
            r = fila
        elif f == 2:
            r = (fila + prev) & 255
        elif f == 1:
            r = fila.copy()
            for i in range(nc, w * nc):
                r[i] = (r[i] + r[i - nc]) & 255
        elif f == 3:
            r = fila.copy()
            for i in range(w * nc):
                a = r[i - nc] if i >= nc else 0
                r[i] = (r[i] + ((a + prev[i]) >> 1)) & 255
        else:
            r = fila.copy()
            for i in range(w * nc):
                a = r[i - nc] if i >= nc else 0
                b = prev[i]
                c = prev[i - nc] if i >= nc else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                r[i] = (r[i] + pr) & 255
        out[y] = r
    out = out.astype(np.uint8).reshape(h, w, nc)
    if tipo == 3:
        out = plte[out[..., 0]]
        nc = 3
    if nc == 3:
        out = np.concatenate([out, np.full((h, w, 1), 255, np.uint8)], 2)
    return out
