"""`assetgen editar`: corre un plan de edicion multi-imagen de Qwen-Image-Edit-2511 (scripts/gen_concepto.py) en un pod.

Uso:  assetgen editar --plan plan.json --entrada DIR --out DIR [opciones de pod]
plan.json (formato de gen_concepto.py; rutas de "ref" relativas a --entrada):
  {"width": 1024, "height": 1024, "steps": 8, "lora": true,
   "jobs": [{"id": "reposo_se_v1", "seed": 11, "prompt": "...",
             "imagenes": [{"ref": "refs/concepto.png"}, {"ref": "guias/reposo_se_color.png"}]}]}
Sirve, por ejemplo, para redibujar poses clave de un sprite: imagen 1 = concepto (identidad y estilo), imagen 2 = render de la pose.
Salida: OUT/<id>.png y OUT/stats.json. No regenera lo que ya existe (--forzar para rehacer)."""
import json
import os
import shutil
import tempfile

from .comun import _candidatas, _revisar_presupuesto
from .presets import IMG_IMAGEN
from .remaster_concepto import RAIZ_REPO, VENV, segundos_estimados
from .sesion import Sesion, log


def refs_del_plan(plan):
    return sorted({im["ref"] for j in plan["jobs"] for im in j["imagenes"] if "ref" in im})


def validar_plan(plan, entrada):
    if not isinstance(plan.get("jobs"), list) or not plan["jobs"]:
        raise SystemExit("plan: se esperaba una lista 'jobs' no vacia")
    ids = [j.get("id") for j in plan["jobs"]]
    if len(set(ids)) != len(ids) or not all(ids):
        raise SystemExit("plan: cada trabajo necesita un 'id' unico")
    for j in plan["jobs"]:
        if not j.get("prompt") or not j.get("imagenes"):
            raise SystemExit(f"plan: el trabajo '{j['id']}' necesita 'prompt' e 'imagenes'")
    faltan = [r for r in refs_del_plan(plan) if not os.path.exists(os.path.join(entrada, r))]
    if faltan:
        raise SystemExit("plan: no existen en --entrada: " + ", ".join(faltan))
    w, h = int(plan.get("width", 768)), int(plan.get("height", 1328))
    if w % 16 or h % 16:
        raise SystemExit(f"plan: width/height deben ser multiplos de 16 ({w}x{h})")
    return w, h


def cmd_editar(args):
    with open(args.plan, encoding="utf-8") as f:
        plan = json.load(f)
    entrada = os.path.abspath(args.entrada)
    out = os.path.abspath(args.out)
    w, h = validar_plan(plan, entrada)
    os.makedirs(out, exist_ok=True)
    pend = [j for j in plan["jobs"] if args.forzar or not os.path.exists(os.path.join(out, j["id"] + ".png"))]
    log(f"editar: {len(plan['jobs'])} trabajo(s), {len(pend)} por generar a {w}x{h}, {plan.get('steps', 8)} pasos")
    for j in pend[:2]:
        log(f"prompt {j['id']}: {j['prompt']}")
    if not pend:
        log("nada que generar (usa --forzar para rehacer)")
        return 0
    c = _candidatas(args, min_gb=40, solo48=True)
    seg = segundos_estimados(pend, int(plan.get("steps", 8)), float(plan.get("true_cfg", 1.0)), (w * h) / (768 * 1328))
    _revisar_presupuesto(args, c, seg)
    # El apagado de seguridad nunca debe ser menor que lo estimado (+30 % y 20 min de arranque/pesos): si lo es, el pod se apaga
    # a mitad del plan. Paso real del 2026-11-30: estimacion 133 min con --max-min 110 -> 144 imagenes perdidas.
    max_min = max(int(args.max_min), int(seg / 60.0 * 1.3) + 20)
    if max_min != int(args.max_min):
        log(f"editar: apagado de seguridad subido de {args.max_min} a {max_min} min (estimacion {seg / 60.0:.0f} min)")
    lote = max(1, int(getattr(args, "lote", 0) or 24))
    tandas = [pend[i:i + lote] for i in range(0, len(pend), lote)]
    if args.dry_run:
        log("dry-run: candidatas " + ", ".join(f"{n} ${pr:.2f}" for _, n, pr, _ in c))
        return 0
    stage = tempfile.mkdtemp(prefix="assetgen-editar-")
    bajado = tempfile.mkdtemp(prefix="assetgen-editarout-")
    try:
        refs = refs_del_plan(plan)
        for r in refs:
            dst = os.path.join(stage, r)
            os.makedirs(os.path.dirname(dst) or stage, exist_ok=True)
            shutil.copy(os.path.join(entrada, r), dst)
        # El plan va en tandas de `lote` trabajos y cada tanda se descarga al terminar: si el pod se cae o se apaga,
        # lo ya generado queda en OUT y la siguiente corrida solo hace lo que falta.
        nombres = []
        for k, t in enumerate(tandas):
            nombre = f"plan_{k:03d}.json"
            with open(os.path.join(stage, nombre), "w") as f:
                json.dump(dict(plan, jobs=t), f, indent=1, ensure_ascii=False)
            nombres.append(nombre)
        tops = sorted({r.split("/")[0] for r in refs}) + nombres
        with Sesion("editar", IMG_IMAGEN, c, max(args.disco, 100), out, max_min=max_min, presupuesto=args.presupuesto,
                    espera_ssh=args.timeout_arranque * 60, comando=f"editar n={len(pend)}") as s:
            s.subir(stage, tops, "/root/in")
            s.subir_archivo(os.path.join(RAIZ_REPO, "scripts", "gen_concepto.py"), "/root/gen_concepto.py")
            s.subir_archivo(os.path.join(RAIZ_REPO, "scripts", "prepare_weights.sh"), "/root/prepare_weights.sh")
            log("descargando pesos (prepare_weights.sh qwen_edit)")
            s.ssh("bash /root/prepare_weights.sh qwen_edit")
            hechas = 0
            for k, nombre in enumerate(nombres):
                rem = f"/root/out/editar/t{k:03d}"
                s.ssh(f"mkdir -p {rem} && cd /root && {VENV}/bin/python /root/gen_concepto.py /root/in/{nombre} "
                      f"--in /root/in --out {rem}")
                local = os.path.join(bajado, f"t{k:03d}")
                os.makedirs(local, exist_ok=True)
                s.bajar(rem, local)
                for f in os.listdir(local):
                    if f.endswith(".png"):
                        shutil.move(os.path.join(local, f), os.path.join(out, f))
                        hechas += 1
                    elif f == "stats.json":
                        shutil.move(os.path.join(local, f), os.path.join(out, f"stats_t{k:03d}.json"))
                log(f"editar: tanda {k + 1}/{len(nombres)} descargada ({hechas}/{len(pend)} imagenes en {out})")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(bajado, ignore_errors=True)
    faltan = [j["id"] for j in plan["jobs"] if not os.path.exists(os.path.join(out, j["id"] + ".png"))]
    if faltan:
        raise SystemExit(f"Faltan imagenes: {', '.join(faltan)}")
    log(f"listo: {len(plan['jobs'])} imagen(es) en {out}")
    return 0
