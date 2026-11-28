"""LoRA de estilo por asset/proyecto (`lora`, `lora_escala`) en assetgen.yaml."""
import os
import tempfile
import unittest

from assetgen_cli.config import LORAS_IMG, cargar, lora_imagen, prompt_completo


def _cfg(txt):
    d = tempfile.mkdtemp()
    p = os.path.join(d, "assetgen.yaml")
    with open(p, "w") as f:
        f.write(txt)
    return cargar(p)


class TestLora(unittest.TestCase):
    def test_sin_lora(self):
        cfg = _cfg("assets:\n  - nombre: a\n    prompt: a dragon\n")
        self.assertIsNone(lora_imagen(cfg, cfg["assets"][0], "qwen"))

    def test_lora_por_asset_y_modelo(self):
        cfg = _cfg("assets:\n  - nombre: a\n    lora: pixelart\n    prompt: a dragon\n")
        a = cfg["assets"][0]
        self.assertEqual(lora_imagen(cfg, a, "qwen")["repo"], LORAS_IMG["pixelart"]["qwen"]["repo"])
        self.assertEqual(lora_imagen(cfg, a, "zimage")["repo"], LORAS_IMG["pixelart"]["zimage"]["repo"])

    def test_disparador_y_escala(self):
        cfg = _cfg("lora: pixelart\nlora_escala: 0.7\nassets:\n  - nombre: a\n    literal: true\n    prompt: a dragon\n")
        a = cfg["assets"][0]
        self.assertTrue(prompt_completo(cfg, a).startswith("Pixel Art, PixArFK, a dragon"))
        self.assertAlmostEqual(lora_imagen(cfg, a, "qwen")["scale"], 0.7)

    def test_disparador_no_se_repite(self):
        cfg = _cfg("assets:\n  - nombre: a\n    lora: pixelart2\n    literal: true\n    prompt: Pixel Art, a dragon\n")
        self.assertEqual(prompt_completo(cfg, cfg["assets"][0]), "Pixel Art, a dragon")

    def test_asset_quita_lora_del_proyecto(self):
        cfg = _cfg("lora: pixelart\nassets:\n  - nombre: a\n    lora: no\n    prompt: a dragon\n")
        self.assertIsNone(lora_imagen(cfg, cfg["assets"][0], "qwen"))

    def test_control_solo_zimage(self):
        d = tempfile.mkdtemp()
        open(os.path.join(d, "g.png"), "wb").write(b"x")
        p = os.path.join(d, "assetgen.yaml")
        open(p, "w").write("assets:\n  - nombre: a\n    control: g.png\n    prompt: a dragon\n")
        with self.assertRaises(SystemExit):
            cargar(p)
        open(p, "w").write("assets:\n  - nombre: a\n    modelo_imagen: zimage\n    control: g.png\n    prompt: a dragon\n")
        self.assertEqual(cargar(p)["assets"][0]["control"], os.path.join(d, "g.png"))

    def test_control_inexistente(self):
        with self.assertRaises(SystemExit):
            _cfg("modelo_imagen: zimage\nassets:\n  - nombre: a\n    control: no_existe.png\n    prompt: a dragon\n")

    def test_lora_desconocido(self):
        with self.assertRaises(SystemExit):
            _cfg("assets:\n  - nombre: a\n    lora: acuarela\n    prompt: a dragon\n")


if __name__ == "__main__":
    unittest.main()
