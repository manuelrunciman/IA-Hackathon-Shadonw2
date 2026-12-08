"""Recrea un CSV oficial usando los datos del concurso y un checkpoint seleccionado."""

import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from gfs_forecast import make_windows  # noqa: E402
from modelo import ModeloDownscaling  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="CSV original o results.zip para comparar")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "model_final.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "reproduced_submission.csv")
    args = parser.parse_args()

    with np.load(ROOT / "data" / "test.npz", allow_pickle=False) as data:
        x, times = data["X"], data["times"].astype(str)
    with np.load(ROOT / "data" / "static.npz", allow_pickle=False) as data:
        static = dict(data)
    windows, _ = make_windows(x, times)
    predictor = ModeloDownscaling(args.checkpoint, static)
    predictions = predictor.predecir(windows, times)

    sample_path = ROOT / "data" / "sample_submission.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path)
    else:
        with zipfile.ZipFile(ROOT / "data" / "hackathon-ia-pucp-2026.zip") as archive:
            with archive.open("sample_submission.csv") as file:
                sample = pd.read_csv(file)
    parts = sample["id"].str.split("_", expand=True)
    pos = {t: i for i, t in enumerate(times)}
    indexes = parts[0].map(pos)
    if indexes.isna().any():
        raise ValueError("La plantilla contiene horas que no están en test.npz")
    idx, row, col = indexes.to_numpy(dtype=int), parts[1].to_numpy(dtype=int), parts[2].to_numpy(dtype=int)
    output = pd.DataFrame({"id": sample["id"]})
    for channel, name in enumerate(("RH", "T", "U", "V")):
        output[name] = predictions[idx, row, col, channel].round(3)
    if len(output) != 646800 or output["id"].duplicated().any():
        raise ValueError("Plantilla incompleta o con IDs duplicados")
    if not np.isfinite(output[["RH", "T", "U", "V"]].to_numpy()).all() or not output["RH"].between(0, 100).all():
        raise ValueError("Valores no finitos o RH fuera de rango")
    if args.reference:
        if args.reference.suffix.lower() == ".zip":
            with zipfile.ZipFile(args.reference) as archive:
                with archive.open("submission.csv") as file:
                    reference = pd.read_csv(file)
        else:
            reference = pd.read_csv(args.reference)
        if not output["id"].equals(reference["id"]):
            raise ValueError("Los IDs no coinciden con el CSV original")
        differences = (output[["RH", "T", "U", "V"]] - reference[["RH", "T", "U", "V"]]).abs()
        print("Diferencia máxima por variable:", differences.max().to_dict())
        if not np.isfinite(differences.to_numpy()).all() or differences.to_numpy().max() > 0.003:
            raise ValueError("Las predicciones no reproducen el CSV original")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"CSV verificado: {args.output} ({len(output)} filas)")


if __name__ == "__main__":
    main()
