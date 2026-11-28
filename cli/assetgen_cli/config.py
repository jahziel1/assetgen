"""Lectura de assetgen.yaml."""
import os

from .yamlmini import leer
from .presets import MODELOS_3D, MODELO_3D_DEF

TIPOS = ("humanoide", "mecanico", "criatura")   # tipos con pipeline completo; otros (edificio, objeto...) solo imagen + 3D
PLANTILLAS = ("vehiculo", "catapulta", "rotor")
MODELOS_IMAGEN = ("qwen", "zimage")
POSES = ("a", "libre")
TAMANO_IMAGEN_DEF = {"qwen": 1328, "zimage": 1536}   # resolucion por defecto (lado, px) segun el modelo
# LoRAs de estilo por nombre (clave `lora` del asset o del proyecto; `lora_escala` la ajusta). Todos Apache 2.0 y no gated
# (licencia y base leidas en la API de Hugging Face, 2026-11-27). Los de Qwen estan entrenados sobre Qwen-Image-2512 y aqui
# corren sobre el Qwen-Image original: comprobar en la hoja que el estilo si se aplica.
LORAS_IMG = {
    "pixelart": {
        "qwen": dict(repo="artificialguybr/PIXELART-REDMOND-QWENIMAGE", file="[Qwen.Image]PixelArt_Redmond.safetensors", scale=1.0,
                     disparador="Pixel Art, PixArFK, "),
        "zimage": dict(repo="tarn59/pixel_art_style_lora_z_image_turbo", file="pixel_art_style_z_image_turbo.safetensors", scale=1.0,
                       disparador="Pixel art style. "),
    },
    "pixelart2": {
        "qwen": dict(repo="prithivMLmods/Qwen-Image-2512-Pixel-Art-LoRA", file="Qwen-Image-2512-Master-Pixel-Art-LoRA.safetensors", scale=1.0,
                     disparador="Pixel Art, "),
        "zimage": dict(repo="reverentelusarca/elusarca-pixel-art-style-lora-zimage-turbo", file="elusarca-pixel-art.safetensors", scale=1.0,
                       disparador="pixel art, "),
    },
}

# sufijo de estilo del proyecto (clave 'estilo') y sufijo segun tipo de asset; 'sufijo_estilo' en el yaml reemplaza al primero
ESTILO_SUFIJO = {
    "realista": ", realistic, detailed textures, single object, plain white background, game asset",
    "estilizado": ", stylized hand-painted look, single object, plain white background, game asset",
    "low-poly": ", low poly style, flat colors, single object, plain white background, game asset",
}
TIPO_SUFIJO = {
    "humanoide": ", standing in A-pose with arms slightly away from the body, empty hands, full body",
    "mecanico": ", full body, centered",
    "criatura": ", full body, centered",
}
TIPO_SUFIJO_DEF = ", full body, centered"


def cargar(ruta):
    cfg = leer(ruta) or {}
    if not isinstance(cfg, dict):
        raise SystemExit(f"{ruta}: se esperaba un mapa de claves")
    if not isinstance(cfg.get("assets") or [], list) or not all(isinstance(a, dict) for a in cfg.get("assets") or []):
        raise SystemExit(f"{ruta}: 'assets' debe ser una lista de mapas")
    cfg["assets"] = cfg.get("assets") or []
    cfg.setdefault("preset", "medio")
    if cfg["preset"] not in ("boceto", "medio", "alto", "aaa"):
        raise SystemExit(f"{ruta}: preset desconocido '{cfg['preset']}' (boceto|medio|alto|aaa)")
    cfg.setdefault("assets", [])
    base = os.path.dirname(os.path.abspath(ruta))
    cfg["_base"] = base
    vistos = set()
    if cfg.get("modelo_imagen") is not None and cfg["modelo_imagen"] not in MODELOS_IMAGEN:
        raise SystemExit(f"{ruta}: modelo_imagen desconocido '{cfg['modelo_imagen']}' ({'|'.join(MODELOS_IMAGEN)})")
    for donde in [cfg] + [a for a in cfg["assets"]]:
        if donde.get("lora") not in (None, False, "no") and donde["lora"] not in LORAS_IMG:
            raise SystemExit(f"{ruta}: {donde.get('nombre', 'proyecto')}: lora desconocido '{donde['lora']}' ({'|'.join(LORAS_IMG)})")
    if cfg.get("modelo_3d") is not None and cfg["modelo_3d"] not in MODELOS_3D:
        raise SystemExit(f"{ruta}: modelo_3d desconocido '{cfg['modelo_3d']}' ({'|'.join(MODELOS_3D)})")
    for a in cfg["assets"]:
        if not a.get("nombre"):
            raise SystemExit("assetgen.yaml: cada asset necesita 'nombre'")
        if a["nombre"] in vistos:
            raise SystemExit(f"assetgen.yaml: asset repetido '{a['nombre']}'")
        vistos.add(a["nombre"])
        if a.get("imagen") and not os.path.isabs(a["imagen"]):
            a["imagen"] = os.path.join(base, a["imagen"])
        if a.get("control"):
            if not os.path.isabs(a["control"]):
                a["control"] = os.path.join(base, a["control"])
            if not os.path.exists(a["control"]):
                raise SystemExit(f"assetgen.yaml: '{a['nombre']}': no existe la imagen guia 'control' {a['control']}")
            if (a.get("modelo_imagen") or cfg.get("modelo_imagen") or "qwen") != "zimage":
                raise SystemExit(f"assetgen.yaml: '{a['nombre']}': 'control' (imagen guia) solo existe con modelo_imagen: zimage")
        if a.get("modelo_imagen") is not None and a["modelo_imagen"] not in MODELOS_IMAGEN:
            raise SystemExit(f"assetgen.yaml: '{a['nombre']}': modelo_imagen desconocido '{a['modelo_imagen']}' ({'|'.join(MODELOS_IMAGEN)})")
        if a.get("pose") is not None and a["pose"] not in POSES:
            raise SystemExit(f"assetgen.yaml: '{a['nombre']}': pose desconocida '{a['pose']}' ({'|'.join(POSES)})")
        if a.get("tipo") == "mecanico" and a.get("plantilla") not in PLANTILLAS:
            raise SystemExit(f"assetgen.yaml: '{a['nombre']}' es mecanico y necesita 'plantilla' ({'|'.join(PLANTILLAS)})")
        if a.get("animales") and a.get("tipo") != "criatura":
            raise SystemExit(f"assetgen.yaml: '{a['nombre']}': 'animales' solo aplica a tipo criatura")
        if a.get("animales") and not a.get("fuente"):
            raise SystemExit(f"assetgen.yaml: '{a['nombre']}': 'animales' necesita 'fuente' (nombre del animal del pack, p.ej. Wolf)")
    return cfg


def modelo_imagen(cfg, asset):
    """qwen|zimage: el del asset, si no el del proyecto, si no qwen."""
    return asset.get("modelo_imagen") or cfg.get("modelo_imagen") or "qwen"


def modelo_3d(cfg, args=None):
    """trellis2|pixal3d: la bandera --modelo-3d, si no el modelo_3d global del yaml, si no trellis2."""
    m = getattr(args, "modelo_3d", None) or (cfg or {}).get("modelo_3d") or MODELO_3D_DEF
    if m not in MODELOS_3D:
        raise SystemExit(f"modelo_3d desconocido '{m}' ({'|'.join(MODELOS_3D)})")
    return m


def pose_de(asset):
    """a|libre: la del asset; por defecto los humanoides usan la pose A (solo tiene efecto con zimage, que es el que tiene ControlNet)."""
    return asset.get("pose") or ("a" if asset.get("tipo") == "humanoide" else "libre")


def lora_imagen(cfg, asset, modelo):
    """LoRA de estilo del asset (si no, el del proyecto) para ese modelo: dict(repo, file, scale) o None. `lora: no` en el asset lo quita."""
    nombre = asset.get("lora", cfg.get("lora"))
    if not nombre or nombre == "no":
        return None
    l = dict(LORAS_IMG[nombre][modelo])
    esc = asset.get("lora_escala", cfg.get("lora_escala"))
    if esc is not None:
        l["scale"] = float(esc)
    return l


def tamano_imagen(cfg, asset, modelo):
    return int(asset.get("tamano_imagen") or cfg.get("tamano_imagen") or TAMANO_IMAGEN_DEF[modelo])


def prompt_completo(cfg, asset):
    """prompt del asset + sufijo de estilo del proyecto + sufijo segun tipo. Con `literal: true` en el asset, el prompt se usa tal cual."""
    l = lora_imagen(cfg, asset, modelo_imagen(cfg, asset))
    disp = l["disparador"] if l and l["disparador"].strip(" ,.").lower() not in asset["prompt"].lower() else ""
    if asset.get("literal"):
        return disp + asset["prompt"].strip()
    estilo = cfg.get("sufijo_estilo") or ESTILO_SUFIJO.get(cfg.get("estilo", "realista"), ESTILO_SUFIJO["realista"])
    tipo = TIPO_SUFIJO.get(asset.get("tipo"), TIPO_SUFIJO_DEF)
    return disp + asset["prompt"].rstrip(" .,") + estilo + tipo
