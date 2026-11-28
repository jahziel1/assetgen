"""Hojas de sprites (postproceso_sprites.py) -> proyecto Godot 4 de demo (SpriteFrames + escena isometrica), reproducible.

Uso (python 3 normal, sin dependencias):
  python3 godot_export.py --hojas B=<out_sheets_B> E=<out_sheets_E> --proyecto <dir_proyecto>
         [--nombre Demo] [--escala 2] [--vista 480x270] [--sin-limpiar]
  (una sola paleta: --hojas <out_sheets>, se llama `A`)

Regenera el proyecto ENTERO sin archivos a mano: antes borra lo que el script genera dentro de --proyecto (sprites*/,
personaje*.tres, main.gd/.tscn, project.godot, icon.svg; nada mas; --sin-limpiar lo evita) y escribe:
  project.godot          stretch viewport + escala entera, filtro nearest, snap 2D a pixel, renderer compat, entradas.
  sprites/<PAL>/<accion>.png   hojas de cada paleta
  personaje_<PAL>.tres   SpriteFrames por paleta: una animacion por <accion>_<dir> (AtlasTexture por frame; `duration` por frame
                         si sheets.json trae `duracion` (poses clave, render_sprites.py --poses-clave); fps y loop del
                         sheets.json: las acciones sin bucle, como `morir`, se quedan en el ultimo frame)
  main.tscn / main.gd    demo: suelo isometrico 2:1 dibujado, SOMBRA elíptica (nodo Polygon2D aparte, tamano de la huella del
                         personaje en sheets.json `sombra`), sprite animado (el pivote cae en el origen del nodo), etiqueta.

Teclas de la demo: Q/E o flechas izq/der = girar direccion; 1-9 = accion (la tecla N elige la N-esima); P = cambiar de
paleta (conserva accion, direccion y frame).
Con --demo-mover la demo es OTRA: el personaje se MUEVE por el suelo isometrico (camara que lo sigue): flechas = mover y elegir la
direccion de 8 segun el vector (animacion de la 2a accion de sheets.json = caminar; con Shift la 3a = correr; sin teclas la 1a = reposo),
Espacio = golpe (4a accion, una vez), K = morir (5a, se queda en el ultimo frame), R = revivir. Sombra elipse bajo los pies. Para
capturas sin teclado: `-- --guion="1.5:1,1,0;1.5:-1,0,1;0.9:espacio;1.2:k"` (segmentos `duracion:dx,dy,shift` o `duracion:espacio|k|r`).
Argumentos tras `--` al lanzar Godot (capturas y modo automatico):
  --demo              recorre solo las direcciones y acciones (espera a que acabe cada animacion)
  --accion=NOMBRE --dir=se --paleta=B   estado inicial fijo
Verificar:  godot --headless --path <proy> --import
Capturar:   godot --path <proy> --write-movie /ruta/f.png --fixed-fps 30 --quit-after 120 -- --accion=fuego --dir=se
"""
import argparse
import glob
import json
import math
import os
import shutil

BORRAR = ["sprites*", "personaje*.tres", "main.gd", "main.gd.uid", "main.tscn", "project.godot", "icon.svg", "icon.svg.import"]


def tres_spriteframes(sh, pal, res_dir):
    W, H = sh["celda"]
    dirs = sh["direcciones"]
    ext, subs, anims = [], [], []
    n_sub = 0
    for ai, (acc, info) in enumerate(sh["acciones"].items()):
        ext.append('[ext_resource type="Texture2D" path="%s%s" id="%d_%s"]' % (res_dir, info["archivo"], ai + 1, acc))
        for d in dirs:
            r = info["filas"][d]
            frames = []
            for i in range(info["frames"]):
                n_sub += 1
                sid = "AtlasTexture_%d" % n_sub
                subs.append('[sub_resource type="AtlasTexture" id="%s"]\natlas = ExtResource("%d_%s")\n'
                            'region = Rect2(%d, %d, %d, %d)\n' % (sid, ai + 1, acc, i * W, r * H, W, H))
                dur = (info.get("duracion") or [1.0] * info["frames"])[i]  # poses clave: duracion por frame (unidades de 1/fps)
                frames.append('{\n"duration": %s,\n"texture": SubResource("%s")\n}' % (dur, sid))
            anims.append('{\n"frames": [%s],\n"loop": %s,\n"name": &"%s_%s",\n"speed": %s\n}' % (
                ", ".join(frames), "true" if info.get("loop", True) else "false", acc, d, sh["fps"]))
    cab = '[gd_resource type="SpriteFrames" load_steps=%d format=3]\n\n' % (len(ext) + len(subs) + 1)
    return cab + "\n".join(ext) + "\n\n" + "\n".join(subs) + "\n[resource]\nanimations = [" + ", ".join(anims) + "]\n"


def evento_tecla(fisica, unicode_):
    return ('Object(InputEventKey,"resource_local_to_scene":false,"resource_name":"","device":-1,"window_id":0,'
            '"alt_pressed":false,"shift_pressed":false,"ctrl_pressed":false,"meta_pressed":false,"pressed":false,'
            '"keycode":0,"physical_keycode":%d,"key_label":0,"unicode":%d,"location":0,"echo":false,"script":null)'
            % (fisica, unicode_))


def accion_input(nombre, teclas):
    return '%s={\n"deadzone": 0.5,\n"events": [%s]\n}\n' % (nombre, "\n, ".join(evento_tecla(*t) for t in teclas))


PROJECT = """; Generado por godot_export.py
config_version=5

[application]

config/name="{nombre}"
run/main_scene="res://main.tscn"
config/features=PackedStringArray("4.7", "GL Compatibility")

[display]

window/size/viewport_width={vw}
window/size/viewport_height={vh}
window/size/window_width_override={ww}
window/size/window_height_override={wh}
window/stretch/mode="viewport"
window/stretch/scale_mode="integer"

[input]

{entradas}
[rendering]

renderer/rendering_method="gl_compatibility"
renderer/rendering_method.mobile="gl_compatibility"
textures/canvas_textures/default_texture_filter=0
2d/snap/snap_2d_transforms_to_pixel=true
2d/snap/snap_2d_vertices_to_pixel=true
environment/defaults/default_clear_color=Color(0.12, 0.13, 0.17, 1)
"""

ESCENA = """[gd_scene load_steps={n} format=3]

[ext_resource type="Script" path="res://main.gd" id="1_main"]
[ext_resource type="SpriteFrames" path="res://personaje_{p0}.tres" id="2_sf"]

[node name="Main" type="Node2D"]
script = ExtResource("1_main")

[node name="Sombra" type="Polygon2D" parent="."]
position = Vector2({px}, {py})
color = Color(0, 0, 0, 0.32)
polygon = PackedVector2Array({elipse})

[node name="Personaje" type="AnimatedSprite2D" parent="."]
position = Vector2({px}, {py})
sprite_frames = ExtResource("2_sf")
centered = false
offset = Vector2({ox}, {oy})

[node name="CanvasLayer" type="CanvasLayer" parent="."]

[node name="Etiqueta" type="Label" parent="CanvasLayer"]
offset_left = 6.0
offset_top = 4.0
offset_right = 470.0
offset_bottom = 30.0
theme_override_font_sizes/font_size = 9
text = "accion / direccion"
"""

SCRIPT = """extends Node2D
# Demo isometrica generada por godot_export.py (no editar a mano: se regenera).
# Q/E o flechas: girar. 1-9: accion. P: paleta. Args tras `--`: --demo, --accion=X, --dir=X, --paleta=X.

const DIRS := {dirs}
const PALETAS := {paletas}
const ACCIONES := {acciones}  # orden de sheets.json (teclas 1-9)
const TILE := Vector2(64, 32)  # rombo 2:1
const CENTRO := Vector2({cx}, {cy})

@onready var sprite: AnimatedSprite2D = $Personaje
@onready var etiqueta: Label = $CanvasLayer/Etiqueta

var marcos: Array = []
var acciones: Array = []
var accion_i := 0
var dir_i := 0
var pal_i := 0
var demo := false
var t := 0.0


func _ready() -> void:
	for p in PALETAS:
		marcos.append(load("res://personaje_%s.tres" % p))
	sprite.sprite_frames = marcos[0]
	acciones = ACCIONES.duplicate()
	for a in OS.get_cmdline_user_args():
		if a == "--demo":
			demo = true
		elif a.begins_with("--accion=") and acciones.has(a.substr(9)):
			accion_i = acciones.find(a.substr(9))
		elif a.begins_with("--dir=") and DIRS.has(a.substr(6)):
			dir_i = DIRS.find(a.substr(6))
		elif a.begins_with("--paleta=") and PALETAS.has(a.substr(9)):
			pal_i = PALETAS.find(a.substr(9))
	sprite.sprite_frames = marcos[pal_i]
	_aplicar()


func _aplicar() -> void:
	sprite.play("%s_%s" % [acciones[accion_i], DIRS[dir_i]])
	t = 0.0
	_etiqueta()


func _etiqueta() -> void:
	etiqueta.text = "%s | accion %d/%d: %s | dir: %s | paleta %s (P)" % [
		"DEMO" if demo else "Q/E girar, 1-9 accion", accion_i + 1, acciones.size(), acciones[accion_i], DIRS[dir_i], PALETAS[pal_i]]


func _cambiar_paleta() -> void:
	var f := sprite.frame
	var p := sprite.frame_progress
	var nombre := sprite.animation
	pal_i = (pal_i + 1) % PALETAS.size()
	sprite.sprite_frames = marcos[pal_i]
	sprite.play(nombre)
	sprite.set_frame_and_progress(f, p)
	_etiqueta()


func _unhandled_input(ev: InputEvent) -> void:
	if ev.is_action_pressed("giro_izq"):
		dir_i = (dir_i + DIRS.size() - 1) % DIRS.size()
		_aplicar()
	elif ev.is_action_pressed("giro_der"):
		dir_i = (dir_i + 1) % DIRS.size()
		_aplicar()
	elif ev.is_action_pressed("paleta"):
		_cambiar_paleta()
	elif ev is InputEventKey and ev.pressed and not ev.echo:
		var n: int = ev.keycode - KEY_1
		if n >= 0 and n < 9 and n < acciones.size():
			accion_i = n
			_aplicar()


func _process(dt: float) -> void:
	if not demo:
		return
	t += dt
	# espera a que acabe una pasada de la animacion (min. 0.6 s) y pasa a la siguiente direccion / accion
	var sf := sprite.sprite_frames
	var total := 0.0
	for i in sf.get_frame_count(sprite.animation):
		total += sf.get_frame_duration(sprite.animation, i)
	var dur := total / maxf(sf.get_animation_speed(sprite.animation), 1.0)
	if t >= maxf(0.6, dur + 0.4):
		dir_i = (dir_i + 1) % DIRS.size()
		if dir_i == 0:
			accion_i = (accion_i + 1) % acciones.size()
			if accion_i == 0:
				pal_i = (pal_i + 1) % PALETAS.size()
				sprite.sprite_frames = marcos[pal_i]
		_aplicar()


func _draw() -> void:
	# suelo isometrico: rombos 2:1 en damero alrededor del centro
	var n := 6
	for j in range(-n, n + 1):
		for i in range(-n, n + 1):
			var c := CENTRO + Vector2((i - j) * TILE.x * 0.5, (i + j) * TILE.y * 0.5)
			var pts := PackedVector2Array([c + Vector2(0, -TILE.y * 0.5), c + Vector2(TILE.x * 0.5, 0),
				c + Vector2(0, TILE.y * 0.5), c + Vector2(-TILE.x * 0.5, 0)])
			var col := Color(0.30, 0.38, 0.30) if (i + j) % 2 == 0 else Color(0.26, 0.33, 0.27)
			draw_colored_polygon(pts, col)
			draw_polyline(pts + PackedVector2Array([pts[0]]), Color(0.18, 0.24, 0.2), 1.0)
"""


ESCENA_MOVER = """[gd_scene load_steps=3 format=3]

[ext_resource type="Script" path="res://main.gd" id="1_main"]
[ext_resource type="SpriteFrames" path="res://personaje_{p0}.tres" id="2_sf"]

[node name="Main" type="Node2D"]
script = ExtResource("1_main")

[node name="Jugador" type="Node2D" parent="."]

[node name="Sombra" type="Polygon2D" parent="Jugador"]
color = Color(0, 0, 0, 0.34)
polygon = PackedVector2Array({elipse})

[node name="Personaje" type="AnimatedSprite2D" parent="Jugador"]
sprite_frames = ExtResource("2_sf")
centered = false
offset = Vector2({ox}, {oy})

[node name="Camara" type="Camera2D" parent="."]
position_smoothing_enabled = true
position_smoothing_speed = 6.0

[node name="CanvasLayer" type="CanvasLayer" parent="."]

[node name="Etiqueta" type="Label" parent="CanvasLayer"]
offset_left = 6.0
offset_top = 4.0
offset_right = {vw}.0
offset_bottom = 30.0
theme_override_font_sizes/font_size = 10
text = "estado"
"""

SCRIPT_MOVER = """extends Node2D
# Demo "mover" generada por godot_export.py --demo-mover (no editar a mano: se regenera).
# Flechas: mover (la direccion de 8 sale del vector). Shift: correr. Espacio: golpe. K: morir. R: revivir. P: cambiar de paleta (si hay varias).
# Args tras `--`: --guion="1.5:1,1,0;1.5:-1,0,1;0.9:espacio;1.2:k" (entrada simulada para capturas), --dir=se (direccion inicial).

const DIRS := {dirs}
const PALETAS := {paletas}
const ACC := {acc}  # reposo, caminar, correr, golpe, morir -> nombre de la accion en sheets.json
const NOMBRES_DIR := ["s", "se", "e", "ne", "n", "nw", "w", "sw"]  # indice = (90 - angulo en pantalla) / 45
const TILE := Vector2({tw}, {th})  # rombo 2:1
const VEL := {{"caminar": {vc}, "correr": {vr}}}  # px de pantalla por segundo en horizontal

@onready var jugador: Node2D = $Jugador
@onready var sprite: AnimatedSprite2D = $Jugador/Personaje
@onready var camara: Camera2D = $Camara
@onready var etiqueta: Label = $CanvasLayer/Etiqueta

var estado := "reposo"
var dir_i := 0
var guion: Array = []
var marcos: Array = []
var pal_i := 0
var g_i := -1
var g_t := 0.0
var g_vec := Vector2.ZERO
var g_shift := false


func _ready() -> void:
	for p in PALETAS:
		marcos.append(load("res://personaje_%s.tres" % p))
	sprite.sprite_frames = marcos[0]
	sprite.animation_finished.connect(_al_acabar)
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--guion="):
			for seg in a.substr(8).split(";"):
				var p := seg.split(":")
				guion.append([float(p[0]), p[1]])
		elif a.begins_with("--dir=") and DIRS.has(a.substr(6)):
			dir_i = DIRS.find(a.substr(6))
	camara.position = jugador.position + Vector2(0, {cam_y})
	_anim(true)


func _al_acabar() -> void:
	if estado == "golpe":
		estado = "reposo"


func _unhandled_input(ev: InputEvent) -> void:
	if ev.is_action_pressed("golpe"):
		_evento("golpe")
	elif ev.is_action_pressed("morir"):
		_evento("morir")
	elif ev.is_action_pressed("revivir"):
		_evento("revivir")
	elif ev.is_action_pressed("paleta") and marcos.size() > 1:
		var nombre := sprite.animation
		var f := sprite.frame
		var pp := sprite.frame_progress
		pal_i = (pal_i + 1) % marcos.size()
		sprite.sprite_frames = marcos[pal_i]
		sprite.play(nombre)
		sprite.set_frame_and_progress(f, pp)


func _evento(e: String) -> void:
	if e == "golpe" and estado in ["reposo", "caminar", "correr"]:
		estado = "golpe"
		_anim(true)
	elif e == "morir" and estado != "morir":
		estado = "morir"
		_anim(true)
	elif e == "revivir" and estado == "morir":
		estado = "reposo"
		_anim(true)


func _entrada() -> Array:
	# devuelve [vector, shift]: del teclado o del guion
	if guion.is_empty():
		return [Input.get_vector("izq", "der", "arriba", "abajo"), Input.is_action_pressed("correr")]
	return [g_vec, g_shift]


func _avanza_guion(dt: float) -> void:
	if guion.is_empty():
		return
	g_t -= dt
	if g_i < 0 or g_t <= 0.0:
		g_i += 1
		if g_i >= guion.size():
			g_vec = Vector2.ZERO
			g_shift = false
			g_i = guion.size() - 1
			g_t = 1e9
			return
		g_t = guion[g_i][0]
		var c: String = guion[g_i][1]
		g_vec = Vector2.ZERO
		g_shift = false
		if c == "espacio":
			_evento("golpe")
		elif c == "k":
			_evento("morir")
		elif c == "r":
			_evento("revivir")
		else:
			var q := c.split(",")
			g_vec = Vector2(float(q[0]), float(q[1])).limit_length(1.0)
			g_shift = q.size() > 2 and q[2] == "1"


func _process(dt: float) -> void:
	_avanza_guion(dt)
	var e := _entrada()
	var v: Vector2 = e[0]
	if estado in ["reposo", "caminar", "correr"]:
		if v.length() > 0.1:
			var ang := rad_to_deg(v.angle())
			var k := posmod(int(round((90.0 - ang) / 45.0)), 8)
			dir_i = DIRS.find(NOMBRES_DIR[k])
			estado = "correr" if e[1] else "caminar"
			jugador.position += Vector2(v.x, v.y * 0.5) * VEL[estado] * dt
		else:
			estado = "reposo"
	_anim(false)
	camara.position = jugador.position + Vector2(0, {cam_y})
	etiqueta.text = "Flechas mover | Shift correr | Espacio ataque | K morir | R revivir | P paleta   [%s %s] %s" % [estado, DIRS[dir_i], PALETAS[pal_i]]
	queue_redraw()


func _anim(forzar: bool) -> void:
	var nombre := "%s_%s" % [ACC[estado], DIRS[dir_i]]
	if sprite.animation == nombre and not forzar:
		return
	var mismo := sprite.animation.begins_with(ACC[estado] + "_") and not forzar
	var f := sprite.frame
	var p := sprite.frame_progress
	sprite.play(nombre)
	if mismo:
		sprite.set_frame_and_progress(f, p)


func _draw() -> void:
	# suelo isometrico infinito: rombos 2:1 en damero alrededor de la camara
	var c0 := camara.position
	var i0 := int(round((c0.y * 2.0 / TILE.y + c0.x * 2.0 / TILE.x) * 0.5))
	var j0 := int(round((c0.y * 2.0 / TILE.y - c0.x * 2.0 / TILE.x) * 0.5))
	var n := 9
	for j in range(j0 - n, j0 + n + 1):
		for i in range(i0 - n, i0 + n + 1):
			var c := Vector2((i - j) * TILE.x * 0.5, (i + j) * TILE.y * 0.5)
			var pts := PackedVector2Array([c + Vector2(0, -TILE.y * 0.5), c + Vector2(TILE.x * 0.5, 0),
				c + Vector2(0, TILE.y * 0.5), c + Vector2(-TILE.x * 0.5, 0)])
			var col := Color(0.30, 0.36, 0.30) if posmod(i + j, 2) == 0 else Color(0.25, 0.31, 0.26)
			draw_colored_polygon(pts, col)
			draw_polyline(pts + PackedVector2Array([pts[0]]), Color(0.17, 0.22, 0.19), 1.0)
"""


def limpiar_proyecto(proy):
    for patron in BORRAR:
        for r in glob.glob(os.path.join(proy, patron)):
            shutil.rmtree(r) if os.path.isdir(r) else os.remove(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hojas", nargs="+", required=True, help="PAL=dir [PAL=dir ...] (o un solo dir)")
    ap.add_argument("--proyecto", required=True)
    ap.add_argument("--nombre", default="DemoSprites")
    ap.add_argument("--escala", type=int, default=2, help="escala entera de la ventana (defecto 2)")
    ap.add_argument("--vista", default="480x270", help="viewport virtual WxH (defecto 480x270)")
    ap.add_argument("--sin-limpiar", action="store_true")
    ap.add_argument("--demo-mover", action="store_true", help="demo con movimiento por el suelo (ver docstring)")
    ap.add_argument("--tile", default="96x48", help="rombo del suelo de --demo-mover WxH (defecto 96x48)")
    args = ap.parse_args()
    paletas = []
    for h in args.hojas:
        nombre, _, ruta = h.partition("=") if "=" in h else ("A", "", h)
        paletas.append((nombre, ruta))
    if len({n for n, _ in paletas}) != len(paletas):
        raise SystemExit("nombres de paleta repetidos")
    shs = {n: json.load(open(os.path.join(r, "sheets.json"))) for n, r in paletas}
    sh0 = shs[paletas[0][0]]
    for n, s in shs.items():
        if s["celda"] != sh0["celda"] or list(s["acciones"]) != list(sh0["acciones"]):
            raise SystemExit("la paleta %s no coincide en celda/acciones con %s" % (n, paletas[0][0]))
    vw, vh = [int(x) for x in args.vista.lower().split("x")]
    proy = args.proyecto
    os.makedirs(proy, exist_ok=True)
    if not args.sin_limpiar:
        limpiar_proyecto(proy)
    for n, r in paletas:
        os.makedirs(os.path.join(proy, "sprites", n), exist_ok=True)
        for info in shs[n]["acciones"].values():
            shutil.copy(os.path.join(r, info["archivo"]), os.path.join(proy, "sprites", n, info["archivo"]))
        open(os.path.join(proy, "personaje_%s.tres" % n), "w").write(tres_spriteframes(shs[n], n, "res://sprites/%s/" % n))
    entradas = (accion_input("giro_izq", [(81, 113), (4194319, 0)]) + accion_input("giro_der", [(69, 101), (4194321, 0)])
                + accion_input("paleta", [(80, 112)]))
    if args.demo_mover:
        entradas = (accion_input("izq", [(4194319, 0)]) + accion_input("der", [(4194321, 0)]) + accion_input("arriba", [(4194320, 0)])
                    + accion_input("abajo", [(4194322, 0)]) + accion_input("correr", [(4194325, 0)]) + accion_input("golpe", [(32, 32)])
                    + accion_input("morir", [(75, 107)]) + accion_input("revivir", [(82, 114)]) + accion_input("paleta", [(80, 112)]))
    open(os.path.join(proy, "project.godot"), "w").write(PROJECT.format(
        nombre=args.nombre, vw=vw, vh=vh, ww=vw * args.escala, wh=vh * args.escala, entradas=entradas))
    px, py = vw // 2, vh // 2 + 28
    pv = sh0.get("pivote_suelo") or sh0["pivote"]  # origen del nodo y de la sombra = punto de suelo bajo los pies (pivote_suelo si el sheets.json lo trae)
    rx, ry = sh0.get("sombra") or [sh0["celda"][0] * 0.2, sh0["celda"][0] * 0.1]
    elipse = ", ".join("%.1f, %.1f" % (rx * math.cos(2 * math.pi * k / 24), ry * math.sin(2 * math.pi * k / 24)) for k in range(24))
    if args.demo_mover:
        ac = list(sh0["acciones"])
        if len(ac) < 5:
            raise SystemExit("--demo-mover necesita 5 acciones (reposo, caminar, correr, golpe, morir) en este orden")
        tw, th = [int(x) for x in args.tile.lower().split("x")]
        acc = dict(zip(["reposo", "caminar", "correr", "golpe", "morir"], ac[:5]))
        open(os.path.join(proy, "main.tscn"), "w").write(ESCENA_MOVER.format(
            p0=paletas[0][0], ox=-pv[0], oy=-pv[1], elipse=elipse, vw=vw - 12))
        open(os.path.join(proy, "main.gd"), "w").write(SCRIPT_MOVER.format(
            dirs=json.dumps(sh0["direcciones"]), paletas=json.dumps([n for n, _ in paletas]), acc=json.dumps(acc), tw=tw, th=th, vc=70.0, vr=150.0, cam_y=-int(pv[1] * 0.4)))
    else:
        open(os.path.join(proy, "main.tscn"), "w").write(ESCENA.format(
            n=3, p0=paletas[0][0], px=px, py=py, ox=-pv[0], oy=-pv[1], elipse=elipse))
        open(os.path.join(proy, "main.gd"), "w").write(SCRIPT.format(
            dirs=json.dumps(sh0["direcciones"]), acciones=json.dumps(list(sh0["acciones"])), paletas=json.dumps([n for n, _ in paletas]), cx=px, cy=py))
    open(os.path.join(proy, "icon.svg"), "w").write(
        '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32"><rect width="32" height="32" fill="#334"/></svg>')
    print("proyecto escrito en", proy, "paletas:", [n for n, _ in paletas])


if __name__ == "__main__":
    main()
