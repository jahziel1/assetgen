"""resumen_huesos.py -- junta los `<unidad>_info.json` de retarget_ual.py en un solo JSON (huesos de mano y agarres de las unidades).

    python3 resumen_huesos.py salida.json carpeta_retarget [carpeta_retarget ...]
"""
import glob
import json
import os
import sys

CONVENCION = {
    "marco_agarre": "origen en el centro de la palma; +X a lo largo de los dedos; +Y hacia el pulgar; +Z = X x Y. Con la mano izquierda +Z sale de la "
                    "palma; con la derecha +Z queda del lado del dorso (usa `normal_palma`, que siempre sale de la palma).",
    "espacio": "`gltf` = espacio local del nodo del hueso en el GLB exportado (el que ve Godot: BoneAttachment3D / Skeleton3D.get_bone_global_rest "
               "* marco). `blender` = espacio local del hueso en Blender (hoy coincide con `gltf` numericamente). pos en metros del modelo; "
               "quat_xyzw (glTF/Godot) y quat_wxyz (Blender).",
    "lado": "r/l = derecha/izquierda ANATOMICA del personaje (mano_r es la que lleva el arma principal).",
}


def main():
    out, carpetas = sys.argv[1], sys.argv[2:]
    res = {"_convencion": CONVENCION, "unidades": {}}
    for c in carpetas:
        for f in sorted(glob.glob(os.path.join(c, "*_info.json"))):
            n = os.path.basename(f)[:-len("_info.json")]
            d = json.load(open(f))
            if "agarres" not in d:
                continue
            ag = {}
            for k, a in d["agarres"].items():
                g, b = a["local_gltf"], a["local_blender"]
                ag[k] = {"hueso": a["hueso"], "metodo": a["metodo"], "pulgar": a["pulgar"], "largo_palma": a["largo_palma"],
                         "gltf": {"pos": g["pos"], "quat_xyzw": g["quat_xyzw"], "matriz": g["matriz"], "normal_palma": g["normal_palma"]},
                         "blender": {"pos": b["pos"], "quat_wxyz": b["quat_wxyz"], "matriz": b["matriz"], "normal_palma": b["normal_palma"]}}
                if a.get("aviso"):
                    ag[k]["aviso"] = a["aviso"]
            res["unidades"][n] = {"glb": os.path.join(os.path.dirname(c.rstrip("/")), "final", n + ".glb"), "huesos": d["huesos"], "agarres": ag,
                                  "clips": sorted(d["clips"]), "clips_omitidos": d.get("clips_omitidos", {})}
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    print(len(res["unidades"]), "unidades ->", out)


if __name__ == "__main__":
    main()
