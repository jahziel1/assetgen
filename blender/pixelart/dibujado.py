"""Composicion 2D "dibujado" de un frame a partir de los pases de datos de render_sprites.py --pases (solo numpy).

No es un script ejecutable: lo usa postproceso_sprites.py --estilo dibujado. Idea (t3ssel8r / ProPixelizer): el sprite no sale
del color renderizado sino de DATOS (zona de color, banda de luz, normal, profundidad) y se COMPONE como dibujo a mano:
  * zonas de color planas; cada zona tiene una rampa de 3 tonos de la paleta (sombra / base / luz) con cambio de matiz
    (la sombra se desplaza a frio, la luz a calido) en vez de oscurecer/aclarar el mismo matiz;
  * lineas interiores de 1 px donde cambia la zona, hay un salto de profundidad o la normal gira mas que un umbral; color = el tono
    oscuro de la zona (contorno local); el pixel marcado es el mas cercano a la camara en los saltos de profundidad;
  * contorno exterior local (version oscura de la zona vecina; el color mas oscuro de la paleta solo donde la silueta toca el
    fondo por abajo) y brillo opcional de 1 px en los bordes convexos que miran a la luz (arriba / izquierda);
  * limpieza: pixeles huerfanos, franjas de 1 px, islas minimas y "escaleras" de las lineas (pixel-perfect).
"""
from collections import deque

import numpy as np

import _comun as C

VEC4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
VEC8 = VEC4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]


# ---------------------------------------------------------------- utilidades de rejilla
def vecinos(idx, vec):
    """Pila (n,H,W) de los vecinos desplazados; fuera de la imagen = -1."""
    h, w = idx.shape
    p = np.full((h + 2, w + 2), -1, idx.dtype)
    p[1:-1, 1:-1] = idx
    return np.stack([p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy, dx in vec])


def moda(nb, mascara, minimo=1):
    """Para cada pixel de `mascara` devuelve (ys, xs, valor mas frecuente entre vecinos >=0, su conteo)."""
    ys, xs = np.nonzero(mascara)
    val = np.full(len(ys), -1, np.int32)
    cnt = np.zeros(len(ys), np.int32)
    for i, (y, x) in enumerate(zip(ys, xs)):
        v = nb[:, y, x]
        v = v[v >= 0]
        if len(v):
            u, c = np.unique(v, return_counts=True)
            k = c.argmax()
            val[i], cnt[i] = u[k], c[k]
    return ys, xs, val, cnt


def quitar_islas(idx, minimo):
    """Elimina componentes 4-conexas de pixeles opacos de menos de `minimo` px."""
    h, w = idx.shape
    op = idx >= 0
    visto = np.zeros_like(op)
    for y0, x0 in zip(*np.nonzero(op)):
        if visto[y0, x0]:
            continue
        comp, q = [], deque([(y0, x0)])
        visto[y0, x0] = True
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            for dy, dx in VEC4:
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and op[yy, xx] and not visto[yy, xx]:
                    visto[yy, xx] = True
                    q.append((yy, xx))
        if len(comp) < minimo:
            for y, x in comp:
                idx[y, x] = -1
    return idx


def fusionar_pequenos(clave, minimo):
    """Componentes 4-conexas de la misma clave con menos de `minimo` px -> clave vecina mas frecuente."""
    h, w = clave.shape
    visto = np.zeros(clave.shape, bool)
    for y0, x0 in zip(*np.nonzero(clave >= 0)):
        if visto[y0, x0]:
            continue
        k0 = clave[y0, x0]
        comp, q, vot = [], deque([(y0, x0)]), {}
        visto[y0, x0] = True
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            for dy, dx in VEC4:
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and clave[yy, xx] >= 0:
                    if clave[yy, xx] == k0:
                        if not visto[yy, xx]:
                            visto[yy, xx] = True
                            q.append((yy, xx))
                    else:
                        vot[clave[yy, xx]] = vot.get(clave[yy, xx], 0) + 1
        if len(comp) < minimo and vot:
            nuevo = max(vot, key=vot.get)
            for y, x in comp:
                clave[y, x] = nuevo
    return clave


def limpiar_clave(clave, isla=3, pasadas=2):
    """Limpia una imagen de claves (>=0 opaco, -1 transparente): islas de alfa, agujeros de 1 px, pixeles huerfanos,
    franjas de 1 px (izq y der iguales entre si; arriba y abajo iguales) y componentes minimas."""
    k = clave.copy()
    if isla > 1:
        k = quitar_islas(k, isla)
    for _ in range(pasadas):
        nb = vecinos(k, VEC4)
        hueco = (k < 0) & (nb >= 0).all(0)
        ys, xs, val, _c = moda(nb, hueco)
        k[ys, xs] = val
        nb = vecinos(k, VEC4)
        aislado = (k >= 0) & ((nb == k[None]).sum(0) == 0) & ((nb >= 0).sum(0) >= 3)
        ys, xs, val, cnt = moda(nb, aislado)
        ok = cnt >= 2
        k[ys[ok], xs[ok]] = val[ok]
        # franjas de 1 px
        nb = vecinos(k, VEC4)  # orden: arriba, abajo, izq, der
        franja_h = (k >= 0) & (nb[2] >= 0) & (nb[2] == nb[3]) & (nb[2] != k)
        franja_v = (k >= 0) & (nb[0] >= 0) & (nb[0] == nb[1]) & (nb[0] != k)
        k = np.where(franja_h, nb[2], np.where(franja_v, nb[0], k))
        k = fusionar_pequenos(k, 3)
    return k


# ---------------------------------------------------------------- rampas de paleta
def _lch(lab):
    return lab[..., 0], np.hypot(lab[..., 1], lab[..., 2]), np.arctan2(lab[..., 2], lab[..., 1])


def _desde_lch(L, c, h):
    return np.stack([L, c * np.cos(h), c * np.sin(h)], -1)


def _hacia(h, objetivo, maximo):
    """Gira el angulo h (rad) hacia `objetivo` (rad) como mucho `maximo` rad por el camino corto."""
    d = (objetivo - h + np.pi) % (2 * np.pi) - np.pi
    return h + np.clip(d, -maximo, maximo)


def rampa(base_lab, pal_lab, excluir, frio=np.radians(320), calido=np.radians(75), giro=np.radians(28), giro_max=np.radians(28)):
    """(sombra, base, luz, oscuro) como indices de paleta para un color base (OKLab). La sombra baja la luminosidad y gira el
    matiz hacia frio (morado), la luz sube y gira hacia calido (amarillo); `oscuro` es el tono mas oscuro de la zona (para lineas
    y contorno local). Siempre colores de la paleta (el mas cercano al objetivo, sin `excluir`).
    El matiz de sombra, luz y oscuro queda a menos de `giro_max` (OKLab) del matiz del color BASE elegido (si la base tiene croma
    apreciable): evita que la rampa salte a otra familia (granate -> naranja). Un candidato casi neutro (croma < 0.03) solo vale como
    sombra/oscuro. Si la paleta no tiene un tono adecuado se repite la base."""
    L, c, h = _lch(base_lab[None])
    L, c, h = float(L[0]), float(c[0]), float(h[0])
    cand = np.array([i for i in range(len(pal_lab)) if i not in excluir])
    pL = pal_lab[cand, 0]
    b = int(cand[((pal_lab[cand] - base_lab) ** 2).sum(1).argmin()])
    _, cb, hb = _lch(pal_lab[b][None])
    cb, hb = float(cb[0]), float(hb[0])
    _, cc, hc = _lch(pal_lab[cand])
    dh = np.abs((hc - hb + np.pi) % (2 * np.pi) - np.pi)
    en_familia = (dh <= giro_max) if cb > 0.03 else np.ones(len(cand), bool)

    def elegir(L2, c2, h2, ok, oscuro=False):
        obj = _desde_lch(np.array(L2), np.array(c2), np.array(h2))
        d = ((pal_lab[cand] - obj) ** 2 * np.array([0.6, 1.0, 1.0])).sum(1)
        fam = en_familia | ((cc < 0.03) & oscuro)
        d = np.where(ok & fam, d, 1e9)
        return int(cand[d.argmin()]) if (d < 1e8).any() else None

    sombra = elegir(L * 0.82 - 0.02, c, _hacia(h, frio, giro), pL < pal_lab[b, 0] - 0.02, True)
    luz = elegir(L + 0.09, c * 1.0, _hacia(h, calido, giro * 0.1), pL > pal_lab[b, 0] + 0.02)
    sombra = b if sombra is None else sombra
    luz = b if luz is None else luz
    osc = elegir(L * 0.62, c * 0.9, _hacia(h, frio, giro), pL < pal_lab[sombra, 0] - 0.005, True)
    osc = sombra if osc is None else osc
    return sombra, b, luz, osc


def rampa_forzada(base_lab, frio=np.radians(320), calido=np.radians(75), giro=np.radians(28), oscuro=0.62):
    """Colores (OKLab) de la rampa de una zona con color FIJO (`colores_zona`): (sombra, base, luz, oscuro), con las mismas reglas que
    `rampa` (sombra: L*0.82-0.02 hacia frio; luz: L+0.09; oscuro: L*`oscuro`, 0.62 por defecto) pero generando los colores en vez de buscarlos en la paleta."""
    L, c, h = _lch(np.asarray(base_lab)[None])
    L, c, h = float(L[0]), float(c[0]), float(h[0])
    def mk(L2, c2, h2):
        return _desde_lch(np.array(max(L2, 0.05)), np.array(c2), np.array(h2))
    return (mk(L * 0.82 - 0.02, c, _hacia(h, frio, giro)), np.asarray(base_lab, float), mk(min(L + 0.09, 0.97), c, _hacia(h, calido, giro * 0.1)),
            mk(L * oscuro, c * 0.9 * min(1.0, oscuro / 0.62), _hacia(h, frio, giro)))   # oscuro < 0.62: tambien baja el croma (casi negro)


def tablas_zonas(zonas_lab, pesos, pal_lab, idx_osc, conc_lab=None, desc_oscuros=0.15):
    """Para cada zona: indice base (color de paleta mas cercano al color medio de la zona) y su rampa.
    Si hay un concepto (`conc_lab`, pixeles OKLab) los colores de las zonas se escalan (L, a, b) por el factor que lleva la
    luminosidad de las zonas se iguala por histograma (ponderado por area) al del concepto y el croma medio y matiz medio se llevan
    al del concepto antes de buscar el color base (la textura del 3D es mucho mas oscura y apagada que el pixel art). Devuelve dict de arrays (Z,): sombra, base, luz, osc."""
    z = zonas_lab.copy()
    if conc_lab is not None and len(conc_lab):
        # luminosidad: igualacion de HISTOGRAMA (por area) de las zonas al concepto: la textura del 3D es mucho mas oscura y apagada
        # que el pixel art; cada zona toma la L del cuantil del concepto que le toca por su rango y su area (orden entre zonas intacto)
        Lc = np.sort(conc_lab[:, 0])
        Lc = Lc[int(len(Lc) * desc_oscuros):]
        orden = np.argsort(z[:, 0])
        acum = np.cumsum(pesos[orden]) - pesos[orden] / 2
        q = acum / pesos.sum()
        q = 0.3 + 0.7 * q  # la zona mas oscura no baja del cuantil 30 % del concepto: las sombras y lineas oscuras vienen de la rampa
        nuevaL = np.quantile(Lc, np.clip(q, 0.02, 0.98))
        # suelo: la base de una zona no baja de la 4a luminosidad mas oscura de la paleta (las 3 mas oscuras son para sombra y lineas)
        suelo = float(np.sort(pal_lab[:, 0])[min(3, len(pal_lab) - 1)])
        nuevaL = np.maximum(nuevaL, suelo)
        L_old = z[:, 0].copy()
        z[orden, 0] = nuevaL
        # croma: el promedio (por area) pasa al de los pixeles con color del concepto; el matiz de cada zona se conserva
        cc = np.hypot(conc_lab[:, 1], conc_lab[:, 2])
        m = cc > 0.05
        cz = np.hypot(z[:, 1], z[:, 2])
        fc = float(np.clip(cc[m].mean() / max((cz * pesos).sum() / pesos.sum(), 1e-6), 0.5, 4.0))
        z[:, 1:] *= fc
        # matiz: rotacion que lleva el matiz medio (circular, ponderado por croma y area) al del concepto
        def hmedio(lab, w):
            return np.arctan2((lab[:, 2] * w).sum(), (lab[:, 1] * w).sum())
        rot = hmedio(conc_lab[m], 1.0) - hmedio(z, pesos)
        rot = (rot + np.pi) % (2 * np.pi) - np.pi
        c, s_ = np.cos(rot), np.sin(rot)
        z = np.stack([z[:, 0], z[:, 1] * c - z[:, 2] * s_, z[:, 1] * s_ + z[:, 2] * c], 1)
        print("igualacion de zonas: histograma de L por area (L %.2f-%.2f -> %.2f-%.2f), croma x%.2f, rotacion de matiz %.1f grados" % (
            L_old.min(), L_old.max(), z[:, 0].min(), z[:, 0].max(), fc, np.degrees(rot)))
    out = {k: [] for k in ("sombra", "base", "luz", "osc")}
    for i in range(len(z)):
        s, b, l, d = rampa(z[i], pal_lab, {idx_osc})
        for k, v in zip(("sombra", "base", "luz", "osc"), (s, b, l, d)):
            out[k].append(v)
    # linea local legible: si el tono oscuro de la zona casi no se distingue de su base, usa el mas oscuro de la paleta
    for i in range(len(z)):
        if pal_lab[out["base"][i], 0] - pal_lab[out["osc"][i], 0] < 0.12:
            out["osc"][i] = idx_osc
    return {k: np.array(v, np.int32) for k, v in out.items()}


# ---------------------------------------------------------------- composicion de un frame
def decodificar(zn, prof, meta):
    """zn: (H,W,4) uint8 del pase zn; prof: (H,W,4) uint8 del pase prof. -> zona, banda, normal (H,W,3), profundidad (mundo), alfa."""
    alfa = zn[..., 3] >= 128
    r = zn[..., 0].astype(np.int32)
    zona, banda = r // 4, r % 4
    nx = zn[..., 1].astype(np.float64) / 255 * 2 - 1
    ny = zn[..., 2].astype(np.float64) / 255 * 2 - 1
    nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
    nrm = np.stack([nx, ny, nz], -1)
    t = prof[..., 0].astype(np.float64) + prof[..., 1].astype(np.float64) / 255
    dp = meta["zmin"] + t / 255 * meta["zr"]
    return zona, np.clip(banda, 0, 2), nrm, dp, alfa


def _par(a, b, eje):
    """Pares de pixeles vecinos: (a_p, a_q) desplazados. eje 1 = horizontal (x, x+1), 0 = vertical (y, y+1)."""
    if eje == 1:
        return a[:, :-1], a[:, 1:]
    return a[:-1, :], a[1:, :]


def _salto_prof(d, op, eje, umbral):
    """Bool (pares) donde hay discontinuidad de profundidad (descontando la pendiente de la superficie)."""
    dn = np.where(op, d, np.nan)
    if eje == 1:
        pp = np.full(dn[:, :-1].shape, np.nan)
        qq = np.full(dn[:, :-1].shape, np.nan)
        pp[:, 1:] = dn[:, :-2]                 # d(x-1)
        qq[:, :-1] = dn[:, 2:]                 # d(x+2)
        a, b = dn[:, :-1], dn[:, 1:]
    else:
        pp = np.full(dn[:-1, :].shape, np.nan)
        qq = np.full(dn[:-1, :].shape, np.nan)
        pp[1:, :] = dn[:-2, :]
        qq[:-1, :] = dn[2:, :]
        a, b = dn[:-1, :], dn[1:, :]
    salto = b - a
    sp = np.where(np.isnan(pp), 0.0, a - pp)
    sq = np.where(np.isnan(qq), 0.0, qq - b)
    extra = salto - 0.5 * (sp + sq)
    with np.errstate(invalid="ignore"):
        return (np.abs(salto) > umbral) & (np.abs(extra) > umbral), salto


def suavizar_normales(nrm, zona, dp, op, px_umbral, pasadas=2):
    """Promedia cada normal con las de los 8 vecinos de la MISMA zona y sin salto de profundidad (< 2 x px_umbral): quita el ruido
    de las normales de la malla decimada, que en superficies curvas dibuja lineas sueltas, y conserva los pliegues de verdad (que
    caen en un cambio de zona o de profundidad) porque no se mezclan con el otro lado."""
    h, w = op.shape
    n = nrm.copy()
    for _ in range(pasadas):
        acc = n.copy()
        pn = np.pad(n, ((1, 1), (1, 1), (0, 0)))
        pz = np.pad(zona, 1, constant_values=-1)
        pd = np.pad(dp, 1, constant_values=1e9)
        po = np.pad(op, 1)
        for dy, dx in VEC8:
            sl = (slice(1 + dy, 1 + dy + h), slice(1 + dx, 1 + dx + w))
            ok = op & po[sl] & (pz[sl] == zona) & (np.abs(pd[sl] - dp) < 2 * px_umbral)
            acc += np.where(ok[..., None], pn[sl], 0)
        norma = np.linalg.norm(acc, axis=-1, keepdims=True)
        n = np.where(norma > 1e-6, acc / np.maximum(norma, 1e-6), n)
    return n


def lineas_interiores(zona, banda, nrm, dp, op, base_l, px_umbral, ang_umbral):
    """Mascara (H,W) de pixeles de linea interior de 1 px (antes de adelgazar). Ver docstring del modulo.
    La normal se suaviza antes de detectar giros (suavizar_normales)."""
    h, w = op.shape
    nrm = suavizar_normales(nrm, zona, dp, op, px_umbral)
    marca = np.zeros((h, w), bool)
    cos_t = np.cos(np.radians(ang_umbral))
    # borde de la silueta (a 1 px): las normales rasantes alli no cuentan
    nb = vecinos(op.astype(np.int32), VEC4)
    cerca = op & ((nb == 0) | (nb == -1)).any(0)
    for eje in (1, 0):
        zp, zq = _par(zona, None, eje)
        opp, opq = _par(op, None, eje)
        ambos = opp & opq
        dz = ambos & (zp != zq)
        dd, salto = _salto_prof(dp, op, eje, px_umbral)
        dd &= ambos
        npq, nqq = _par(nrm, None, eje)
        dn = ambos & ((npq * nqq).sum(-1) < cos_t)
        cp, cq = _par(cerca, None, eje)
        dn &= ~(cp | cq)
        bp, bq = _par(banda, None, eje)
        # que pixel se marca: salto de profundidad -> el mas cercano (profundidad menor); zona -> el de base mas oscura;
        # normal -> el de banda mas oscura; empate -> el primero
        elige_q = np.where(dd, salto < 0,
                           np.where(dz, base_l[zq] < base_l[zp],
                                    bq < bp))
        edge = dd | dz | dn
        ys, xs = np.nonzero(edge)
        if eje == 1:
            yy, xx = ys, xs + elige_q[ys, xs].astype(int)
        else:
            yy, xx = ys + elige_q[ys, xs].astype(int), xs
        marca[yy, xx] = True
    return marca & op


def adelgazar(marca):
    """Linea de 1 px 'pixel-perfect': quita el pixel del codo de las L (dos vecinos 4-conexos perpendiculares) en orden de
    rastreo, y los pixeles sueltos. Conserva la conectividad 8."""
    m = marca.copy()
    h, w = m.shape
    for _ in range(3):
        cambio = False
        for y, x in zip(*np.nonzero(m)):
            u = y > 0 and m[y - 1, x]
            d = y < h - 1 and m[y + 1, x]
            l = x > 0 and m[y, x - 1]
            r = x < w - 1 and m[y, x + 1]
            if (u or d) and (l or r) and (u + d + l + r) == 2:
                m[y, x] = False
                cambio = True
        if not cambio:
            break
    # pixeles sueltos (ningun vecino de linea en 8)
    nb = vecinos(m.astype(np.int32), VEC8)
    m &= (nb == 1).any(0)
    # fragmentos de linea muy cortos (< 4 px conexos en 8) son ruido de normales: fuera
    visto = np.zeros_like(m)
    for y0, x0 in zip(*np.nonzero(m)):
        if visto[y0, x0]:
            continue
        comp, q = [], deque([(y0, x0)])
        visto[y0, x0] = True
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            for dy, dx in VEC8:
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and m[yy, xx] and not visto[yy, xx]:
                    visto[yy, xx] = True
                    q.append((yy, xx))
        if len(comp) < 4:
            for y, x in comp:
                m[y, x] = False
    return m


def componer(zona, banda, nrm, dp, op, tab, base_l, idx_osc, meta_prof, args):
    """Un frame -> imagen de indices de paleta (H,W), -1 transparente. `tab`: dict de tablas por zona; `base_l`: L de la base de cada zona."""
    clave = np.where(op, zona * 4 + banda, -1).astype(np.int32)
    clave = limpiar_clave(clave, args.isla)
    op2 = clave >= 0
    zona2, banda2 = np.maximum(clave, 0) // 4, np.maximum(clave, 0) % 4
    nz = len(tab["base"])
    zona2 = np.minimum(zona2, nz - 1)
    cols = np.stack([tab["sombra"], tab["base"], tab["luz"]], 1)  # (Z,3)
    idx = np.where(op2, cols[zona2, np.minimum(banda2, 2)], -1).astype(np.int32)
    # lineas interiores
    if not args.sin_lineas:
        um = args.lin_prof / meta_prof["px_por_unidad"]
        marca = lineas_interiores(zona2, banda2, nrm, dp, op2, base_l, um, args.lin_normal)
        marca = adelgazar(marca)
        idx[marca] = tab["osc"][zona2[marca]]
    # brillo de 1 px en bordes convexos que miran a la luz (arriba / izquierda), solo donde hay banda base
    if args.brillo:
        nb = vecinos(op2.astype(np.int32), VEC4)  # arriba, abajo, izq, der
        borde_luz = op2 & ((nb[0] <= 0) | (nb[2] <= 0)) & (banda2 == 1)
        if not args.sin_lineas:
            borde_luz &= ~marca
        idx[borde_luz] = tab["luz"][zona2[borde_luz]]
    # contorno exterior local
    nbz = vecinos(np.where(op2, zona2, -1).astype(np.int32), VEC4 if not args.contorno_8 else VEC8)
    borde = (~op2) & (nbz >= 0).any(0)
    ys, xs, zv, _c = moda(nbz, borde)
    out = idx.copy()
    out[ys, xs] = tab["osc"][zv]
    if args.contorno_negro_abajo:
        arriba = np.zeros_like(op2)
        arriba[1:, :] = op2[:-1, :]  # el pixel de arriba es silueta -> este es contorno por debajo
        sel = borde & arriba
        out[sel] = idx_osc
    return out, op2
