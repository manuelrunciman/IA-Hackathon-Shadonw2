"""Entrada exclusiva del kernel privado: fallo inmediato sin T4 o sin competencia oficial."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from experimento_doy import run

COMPETITION = Path("/kaggle/input/hackathon-ia-pucp-2026")


def official_data_dir(root=COMPETITION):
    # No buscar en otros inputs, demo, ZIP de visor ni datos cargados manualmente.
    candidates = [p.parent for p in root.rglob("train.npz") if (p.parent / "static.npz").is_file()]
    if len(candidates) != 1:
        raise ValueError(f"Se esperaba un único par train.npz/static.npz en {root}; encontrados: {len(candidates)}")
    folder = candidates[0]
    with np.load(folder / "train.npz", allow_pickle=False) as d:
        if not {"X", "Y", "times"}.issubset(d.files):
            raise ValueError("train.npz no tiene X, Y, times oficiales")
        if d["X"].shape[1:] != (17, 13, 4) or d["Y"].shape[1:] != (70, 35, 4):
            raise ValueError("Dimensiones de train.npz inesperadas")
        times = d["times"].astype(str)
        if not len(times) or len(times) != len(d["X"]) or len(times) != len(d["Y"]) or times[-1] != "2024063023":
            raise ValueError("Serie horaria oficial inesperada")
    with np.load(folder / "static.npz", allow_pickle=False) as d:
        if "dem" not in d or d["dem"].shape != (70, 35):
            raise ValueError("DEM oficial inesperado")
    return folder


def main():
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0).upper():
        raise RuntimeError("Se requiere Kaggle GPU T4, no continuar en CPU u otra GPU")
    folder = official_data_dir()
    print("GPU:", torch.cuda.get_device_name(0), "datos:", folder, flush=True)
    run(Namespace(data_dir=folder, output=Path("/kaggle/working/doy_validacion"),
                  epochs=16, seeds=[0, 1, 2], limit=None))


if __name__ == "__main__":
    main()
