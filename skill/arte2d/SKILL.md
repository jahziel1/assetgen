---
name: arte2d
description: Genera arte 2D de juego (sprites pixel art isométricos de 8 direcciones, hojas de sprites y animaciones) a partir de un personaje 3D con rig, con el CLI `assetgen sprites` y GPUs rentadas de RunPod solo para los jefes. Úsalo cuando el usuario quiera sprites, pixel art, arte 2D de juego, isométrico, 8 direcciones, un sprite sheet, animar un personaje 2D, un jefe o boss en pixel art, o meter sprites en Godot 2D (SpriteFrames, pivote, demo).
---

# arte2d: sprites pixel art isométricos con IA y Blender

Responde siempre en el idioma del usuario. Esta skill convierte un personaje 3D riggeado (de la skill `assetgen`) en hojas de sprites pixel art de
8 direcciones y una demo en Godot. Tú orquestas, preguntas lo justo, controlas el gasto y revisas **en movimiento**.

## 1. Antes de empezar
- Requisitos: CLI `assetgen` (`command -v assetgen`; si no, `<repo>/cli/bin/assetgen`), Blender 5.x (ruta en `~/.config/assetgen/config.yaml`,
  ver `globalcfg`) y Godot 4.x. Para el concepto, el 3D y el rig usa la skill `assetgen` (el GLB riggeado es la entrada de esta).
- Comprueba `assetgen sprites --help`. La etapa local ($0) no necesita RunPod; solo el redibujo de jefes enciende un pod.
- Gasto: `assetgen gasto` (mes en curso y tope) antes de cualquier paso con GPU.

## 2. Una sola ronda de preguntas (al arrancar un proyecto)
Con la herramienta de preguntas si existe, todo junto:
1. **Vista**: isométrica 2:1 (por defecto), cenital o lateral.
2. **Resolución interna**: 640x360 con escala entera (x2 720p, x3 1080p, x6 4K); es la recomendada para llegar a 4K sin interpolar.
3. **Tamaños** (alto del sprite): jefes ~200-250 px, enemigos 64-128, jugador 64-80.
4. **Estilo y paleta**: referencia del usuario, número de colores (~32 global), LoRA de pixel art del concepto (`lora: pixelart | pixelart2`).
5. **Qué personajes son jefes y cuáles comunes** (define el nivel de cada uno).

## 3. Dos niveles (`nivel:` en el yaml del personaje)
- **`nivel: base`** (enemigos comunes, NPC): 3D → rig → clips → render de 8 direcciones con estilo dibujado (contorno, líneas, paleta
  única). **$0 de GPU**; calidad ~6.
- **`nivel: jefe`**: lo anterior más **redibujo con Qwen-Image-Edit-2511** de las poses clave con [concepto + guía de profundidad + ancla = primer
  frame del caminar de esa dirección], color fijo por zona (la rampa de color sale de la zona 3D; la IA solo aporta luz y detalle), pies anclados
  al suelo y espejo. ~$0.01 por imagen en una A6000: un jefe simétrico de 26 poses = 130 imágenes ≈ **$1.3** (sin espejo, 208 ≈ $2.1); calidad ~7.
- **Retoque opcional con el MCP de Aseprite** (servidor `aseprite`; compruébalo con `/mcp`): solo para **2-4 frames clave** de un jefe (cara,
  materiales, contorno selectivo). Cuesta 4-11 min por frame, sube la lectura (~5.5 → ~6 sobre la base) pero **no llega a 8**; nunca lo apliques
  a todos los frames (tiembla al animar). El 8+ es de un pixel artist humano retocando sobre esta base: díselo al usuario.

## 4. Flujo con `assetgen sprites`
Un yaml por personaje (ejemplo en `<repo>/cli/ejemplos/sprites_boss.yaml`; rutas relativas al propio yaml). Etapas:

```bash
assetgen sprites preparar  --config sprites.yaml   # local: simplificar -> secundario (alas/cola) -> acciones extra -> render por accion -> base dibujada
assetgen sprites guias     --config sprites.yaml   # (jefe) chequeo de espejo + guias de profundidad + planes de redibujo
assetgen sprites redibujar --config sprites.yaml --dry-run --presupuesto 3   # (jefe) estimacion; sin --dry-run enciende el pod
assetgen sprites ensamblar --config sprites.yaml   # paleta, color por zona, pies 3D, colocacion, hojas, proyecto Godot
assetgen sprites todo      --config sprites.yaml   # las cuatro en orden
```

1. Prepara el yaml con el usuario (modelo, nivel, `acciones`, `espejo`, `godot`) y deja que lo revise antes de gastar.
2. `preparar` ($0) y revisa la hoja base (~1000 px, una vez). Los enemigos `base` terminan con `ensamblar`.
3. Jefes: `guias`, luego **`redibujar --dry-run`**, dile al usuario la estimación en USD y espera su confirmación; si pasa del tope mensual, pregunta.
4. `ensamblar` y **revisa en movimiento** en Godot con la demo (`godot: {demo_mover: true}`) antes de pulir detalle o repetir imágenes.
5. Retoques de una pose: `--forzar-redibujo` repite imágenes (cuestan); `--forzar` solo lo local. No rehace lo que ya existe.

## 5. Espejo
`espejo: auto|si|no` (por defecto del yaml y por acción). Con espejo se redibujan 5 direcciones (s, se, e, ne, n) y se voltea w←e, sw←se, nw←ne.
- `auto` usa el chequeo de simetría (`chequeo_espejo.py`; solo diagnóstico: `assetgen sprites espejo`) y decide 5 u 8 direcciones.
- **Hallazgo real**: el chequeo es estricto. El boss del PoC salió "no simétrico" (cola enroscada a un lado, alas distintas) y aun así el
  usuario aceptó el espejo en garra y morir2 viéndolo en Godot.
- Regla: si `auto` dice no y el personaje **no lleva arma/escudo/emblema de un lado**, enseña al usuario real vs espejo lado a lado (demo con
  la tecla P) y que decida; `espejo: si` por acción lo fuerza. Asimétricos de verdad → 8 direcciones, o arma en una capa aparte.

## 6. Acciones
- Clips de Quaternius (CC0): humanoides con UAL1 en uso (reposo, caminar, correr, ataque, morir); UAL2 y los animales/monstruos están pendientes de conectar.
- Jefes y criaturas: los clips humanos de espada no sirven (poses torcidas). Usa acciones propias con `acciones_extra.py` (`acciones_extra: [garra, morir2]`
  y su entrada en `acciones`): **diseña con el usuario las poses clave** (preparación → impacto → recuperación) y las duraciones por frame.
- Conteo típico simétrico: reposo 4 + caminar 6 + correr 6 + ataque 5 + morir 5 = 26 poses.

## 7. Godot
Se entrega en `<salida>/hojas/` y `<salida>/godot/`: una hoja por acción, `sheets.json` (con `pivote`, `pivote_suelo` y `duracion` por frame),
SpriteFrames con la duración de cada frame y la demo. Úsalos así:
- `pivote_suelo` = origen del sprite y posición de la sombra (los pies quedan en el suelo ≤1 px entre frames).
- Los frames clave (impacto) y sus duraciones sirven para activar hitboxes.
- La cadena corre Godot por línea de comandos; el MCP `godot-ai` sirve solo para meter los sprites en escenas del juego y probarlos en el editor.

## 8. Reglas
- **Gasto**: un pod por paso, `--dry-run` antes de gastar y confirmación del usuario; procesos largos en segundo plano con una sola espera.
  Al final `assetgen estado` debe salir vacío (si no, `assetgen limpiar`). Reporta el costo real (`costos.jsonl`).
- **Licencias**: LoRAs de pixel art (Apache 2.0), Qwen-Image-Edit-2511 y su Lightning (Apache 2.0), clips de Quaternius (CC0). **Steam exige
  declarar el contenido generado con IA.** Detalle en `<repo>/LICENSES.md`.
- **Entradas**: no uses imágenes ni modelos de Meshy como referencia.
- Hojas de revisión a ~1000 px, vistas una sola vez. Máximo 2 rondas de corrección propia antes de enseñar al usuario.

## 9. Límites honestos
- Tiles, escenarios y equipo del jugador por capas **aún no están cubiertos**.
- Los brazos finos se tapan con las alas; hay que revisarlo en las poses de ataque.
- La IA ilumina distinto cada imagen: por eso el color va fijo por zona y la IA solo aporta luz y detalle.
- El espejo invierte la mano y la luz (la fuente de luz queda al otro lado en las direcciones volteadas).
- Calidad automática ~6 (base) a ~7 (jefe); para vender como "premium" las poses clave necesitan un pixel artist.
