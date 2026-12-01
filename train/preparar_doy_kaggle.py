"""Construye un solo notebook autocontenido de código versionado, sin subir data local."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/kaggle_runs/doy-t4-20261127/kernel"
SOURCES = ("app/gfs_forecast.py", "app/modelo.py", "train/experimento_doy.py", "train/ejecutar_doy_kaggle.py")
KERNEL = "danielsamanamud/doy-baseline-t4-20261127"


def build(destination=DEST):
    if destination.exists():
        raise FileExistsError(f"No sobrescribir kernel preparado: {destination}")
    cells = []
    manifest = {}
    for relative in SOURCES:
        content = (ROOT / relative).read_bytes()
        manifest[relative] = hashlib.sha256(content).hexdigest()
        # Solo estas fuentes Python, jamás data local ni checkpoint.
        text = f"p = Path('/kaggle/working/doy_code/{relative}')\np.parent.mkdir(parents=True, exist_ok=True)\np.write_bytes({content!r})\n"
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text})
    prelude = "from pathlib import Path\nimport sys\nsys.path.insert(0, '/kaggle/working/doy_code/app')\nsys.path.insert(0, '/kaggle/working/doy_code/train')\n"
    cells[0]["source"] = prelude + cells[0]["source"]
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": "from ejecutar_doy_kaggle import main\nmain()\n"})
    metadata = {"id": KERNEL, "title": "DoY baseline T4 20261127", "code_file": "doy_validacion.ipynb",
                "language": "python", "kernel_type": "notebook", "is_private": "true",
                "enable_gpu": "true", "machine_shape": "NvidiaTeslaT4", "enable_internet": "false",
                "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": [],
                "kernel_sources": [], "model_sources": []}
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "nbformat": 4, "nbformat_minor": 5}
    destination.mkdir(parents=True)
    (destination / "doy_validacion.ipynb").write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf-8")
    (destination / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (destination / "source_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return destination


if __name__ == "__main__":
    print(build())
