"""Promueve únicamente el checkpoint original cuya paridad se verificó previamente."""

import hashlib
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/kaggle_runs/gracia-original-v2/model_final.pt"
TARGET = ROOT / "models/model_final.pt"
BACKUP = ROOT / "models/model_final_v2_045278.pt"
EXPECTED = "b66d7b74a34a7145356493a76ea8ed7d0362e9cc62ca7aa9729128fbd37e6204"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    if digest(SOURCE) != EXPECTED:
        raise SystemExit("Checkpoint de Gracia inesperado: promoción cancelada")
    if digest(TARGET) == EXPECTED:
        print("El checkpoint verificado ya está promovido")
        raise SystemExit(0)
    if BACKUP.exists():
        if digest(BACKUP) != digest(TARGET):
            raise SystemExit("Respaldo existente distinto del modelo actual: promoción cancelada")
    else:
        shutil.copy2(TARGET, BACKUP)
        if digest(BACKUP) != digest(TARGET):
            raise SystemExit("No se pudo verificar el respaldo")
    staged = TARGET.with_suffix(".pt.tmp")
    if staged.exists():
        raise SystemExit("Existe una promoción incompleta; revisar manualmente")
    try:
        shutil.copy2(SOURCE, staged)
        if digest(staged) != EXPECTED:
            raise SystemExit("Copia de pesos incompleta")
        os.replace(staged, TARGET)
    finally:
        staged.unlink(missing_ok=True)
    print("Promovido", digest(TARGET), "respaldo anterior", digest(BACKUP))
