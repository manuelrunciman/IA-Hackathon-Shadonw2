import sys
import ast
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from experimento_doy import DENOM, evaluate  # noqa: E402
from ejecutar_doy_kaggle import main, official_data_dir  # noqa: E402
from preparar_doy_kaggle import ROOT, SOURCES, build  # noqa: E402


class EvaluacionTests(unittest.TestCase):
    def test_solo_horas_cada_tres_y_denominadores_overview(self):
        target = np.zeros((3, 1, 1, 4), np.float32)
        pred = target.copy()
        pred[0] = DENOM
        pred[1] = 1000  # hora 01: nunca entra a la métrica oficial
        pred[2] = DENOM
        result = evaluate(pred, target, ["2024061600", "2024061601", "2024061603"],
                          np.array([[3500.]]))
        self.assertEqual(result["oficial_3h"]["n_horas"], 2)
        self.assertAlmostEqual(result["oficial_3h"]["score_overview"], 0, places=5)
        self.assertEqual(result["por_altura_m"]["3500-4500"]["n_celdas"], 1)

    def test_preflight_fuente_oficial_y_rechazo_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                official_data_dir(root)
            folder = root / "oficial"
            folder.mkdir()
            np.savez(folder / "train.npz", X=np.zeros((1, 17, 13, 4)),
                     Y=np.zeros((1, 70, 35, 4)), times=np.array(["2024063023"]))
            np.savez(folder / "static.npz", dem=np.zeros((70, 35)))
            self.assertEqual(official_data_dir(root), folder)
            other = root / "duplicado"
            other.mkdir()
            np.savez(other / "train.npz", X=np.zeros((1, 17, 13, 4)),
                     Y=np.zeros((1, 70, 35, 4)), times=np.array(["2024063023"]))
            np.savez(other / "static.npz", dem=np.zeros((70, 35)))
            with self.assertRaises(ValueError):
                official_data_dir(root)

    def test_sin_t4_no_entrena(self):
        with patch("ejecutar_doy_kaggle.torch.cuda.is_available", return_value=False), \
             patch("ejecutar_doy_kaggle.run") as train:
            with self.assertRaises(RuntimeError):
                main()
            train.assert_not_called()

    def test_notebook_privado_autocontenido_sin_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = build(Path(tmp) / "kernel")
            metadata = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
            nb = json.loads((folder / "doy_validacion.ipynb").read_text(encoding="utf-8"))
            hashes = json.loads((folder / "source_sha256.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["competition_sources"], ["hackathon-ia-pucp-2026"])
            self.assertEqual(metadata["dataset_sources"], [])
            self.assertEqual(metadata["is_private"], "true")
            self.assertEqual(metadata["machine_shape"], "NvidiaTeslaT4")
            self.assertEqual(len(nb["cells"]), len(SOURCES) + 1)
            self.assertEqual(hashes, {source: hashlib.sha256((ROOT / source).read_bytes()).hexdigest()
                                      for source in SOURCES})
            for source, cell in zip(SOURCES, nb["cells"]):
                write = ast.parse(cell["source"]).body[-1].value
                self.assertEqual(ast.literal_eval(write.args[0]), (ROOT / source).read_bytes())
            self.assertEqual(set(p.name for p in folder.iterdir()),
                             {"doy_validacion.ipynb", "kernel-metadata.json", "source_sha256.json"})


if __name__ == "__main__":
    unittest.main()
