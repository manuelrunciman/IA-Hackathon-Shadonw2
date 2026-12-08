"""Verificaciones locales sin red ni envío al concurso."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from ejemplo_producto import priorizar_parcelas  # noqa: E402
from modelo import ModeloDownscaling  # noqa: E402
import gfs_forecast  # noqa: E402


class ProductoTests(unittest.TestCase):
    def test_api_no_puede_silenciar_puntos_faltantes(self):
        with patch.object(gfs_forecast, "_fetch_chunk", return_value=[{"hourly": {"time": []}}]):
            with self.assertRaisesRegex(ValueError, "puntos"):
                gfs_forecast.get_gfs_forecast(chunk=50)

    def test_parcelas_comparten_celda_y_se_priorizan_por_minima(self):
        st = dict(wrf_lats=np.array([-10., -9.]), wrf_lons=np.array([-78., -77.]),
                  dem=np.array([[3000., 3200.], [4000., 4200.]]))
        y = np.zeros((3, 2, 2, 4), np.float32)
        y[..., 1] = 277.15
        y[:, 0, 0, 1] = [275.15, 272.15, 274.15]
        y[:, 1, 1, 1] = [274.15, 276.15, 275.15]
        y[..., 0] = 70
        y[..., 2] = 3
        times = ["2026112622", "2026112623", "2026112700"]  # 17-19 Lima
        p = [dict(parcela=name, lat=lat, lon=lon, cultivo="papa", etapa="floración")
             for name, lat, lon in (("B", -9., -77.), ("A", -10., -78.), ("A2", -10., -78.))]
        result = priorizar_parcelas(y, times, st, p)
        self.assertEqual([r["parcela"] for r in result], ["A", "A2", "B"])
        self.assertEqual(result[0]["hora_lima"], "2026-11-26 18:00")
        self.assertEqual(result[0]["minima_c"], -1.)
        p[0]["lat"] = -100
        with self.assertRaises(ValueError):
            priorizar_parcelas(y, times, st, p)

    def test_checkpoint_original_carga_sin_activar_codigo_externo(self):
        checkpoint = ROOT / "data/kaggle_runs/gracia-original-v2/model_final.pt"
        static_path = ROOT / "data/static.npz"
        if not (checkpoint.exists() and static_path.exists()):
            self.skipTest("Datos oficiales locales no disponibles")
        with np.load(static_path, allow_pickle=False) as data:
            static = dict(data)
        predictor = ModeloDownscaling(checkpoint, static)
        self.assertEqual(len(predictor.models), 3)
        self.assertEqual(predictor.models[0].head.in_channels, 122)
        self.assertEqual(predictor.tensors["STAT"].shape[1], 6)


if __name__ == "__main__":
    unittest.main()
