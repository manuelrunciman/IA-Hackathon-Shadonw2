"""Sync new Kaggle team submissions while this VS Code terminal is open.

No auth, submit, push, notebook execution or checkpoint loading occurs here.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "kaggle_sync"
SOURCES = ROOT / "scripts" / "kaggle_sources.json"
CLI = ROOT / ".venv" / "Scripts" / "kaggle.exe"
COMPETITION = "hackathon-ia-pucp-2026"
NOTEBOOK = re.compile(r"^Notebook (.+) \| Version ([1-9]\d*)$")
WEIGHTS = r".*\.(?:pt|pth|ckpt|safetensors|onnx)$"
READ_COMMANDS = {
    ("competitions", "submissions"),
    ("competitions", "submission-download"),
    ("kernels", "pull"),
    ("kernels", "output"),
}


def cli(*args):
    if tuple(args[:2]) not in READ_COMMANDS:
        raise ValueError("Solo se permiten consultas y descargas de Kaggle")
    if not CLI.is_file():
        raise RuntimeError("Instala Kaggle CLI en .venv/ y autentícate en tu terminal")
    try:
        result = subprocess.run([str(CLI), *map(str, args)], capture_output=True,
                                text=True, encoding="utf-8", timeout=300, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Kaggle tardó demasiado en {args[0]} {args[1]}") from exc
    if result.returncode:
        # Kaggle puede incluir datos de autenticación en diagnósticos: no los mostramos.
        raise RuntimeError(f"Kaggle rechazó {args[0]} {args[1]} (código {result.returncode}); comprueba acceso")
    return result.stdout


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(state):
    DEST.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", prefix="state-",
                                     dir=DEST, delete=False) as stream:
        temp = Path(stream.name)
        json.dump(state, stream, indent=2, ensure_ascii=False)
    os.replace(temp, DEST / "state.json")


def source_of(description, sources):
    match = NOTEBOOK.fullmatch(description or "")
    if not match:
        return None
    slug = sources.get(match.group(1))
    if not isinstance(slug, str) or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", slug):
        return None
    return f"{slug}/{match.group(2)}"


def transfer(staging, destination, suffixes):
    files = [p for p in staging.rglob("*") if p.is_file() and not p.is_symlink()
             and p.suffix.lower() in suffixes]
    if not files:
        return []
    destination.mkdir(parents=True, exist_ok=True)
    recorded = []
    for src in files:
        target = destination / src.name
        sha = digest(src)
        if target.exists():
            if target.is_symlink() or digest(target) != sha:
                raise RuntimeError(f"Conflicto en {target}; no se sobrescribió")
        else:
            os.replace(src, target)
        recorded.append({"file": target.name, "sha256": sha})
    return recorded


def get_files(args, destination, suffixes):
    with tempfile.TemporaryDirectory(prefix="incoming-", dir=DEST) as temp:
        cli(*args, "-p", temp)
        return transfer(Path(temp), destination, suffixes)


def poll():
    entries = json.loads(cli("competitions", "submissions", COMPETITION,
                             "--format", "json", "--page-size", "200"))
    if not isinstance(entries, list) or len(entries) >= 200:
        raise RuntimeError("No se puede asegurar cobertura de envíos: revisa paginación")
    ids = {str(item["ref"]): item for item in entries if str(item.get("ref", "")).isdigit()}
    state_path = DEST / "state.json"
    if not state_path.exists():
        save({"baseline": sorted(ids), "jobs": {}})
        print(f"Base inicial: {len(ids)} envíos existentes; solo se descargarán los futuros")
        return
    state = json.loads(state_path.read_text(encoding="utf-8"))
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    for ref, entry in ids.items():
        if ref in state["baseline"]:
            continue
        job = state["jobs"].setdefault(ref, {"csv": [], "notebook": [], "weights": []})
        save(state)
        if "COMPLETE" not in entry.get("status", ""):
            continue
        folder = DEST / ref
        notebook = source_of(entry.get("description"), sources)
        if not job["csv"]:
            try:
                job["csv"] = get_files(("competitions", "submission-download", ref),
                                       folder / "submission", {".csv", ".zip"})
                if not job["csv"]:
                    if not notebook:
                        raise RuntimeError("Kaggle no devolvió un CSV/ZIP y no se conoce el notebook")
                    job["csv"] = get_files(("kernels", "output", notebook,
                                             "--file-pattern", r"(?:^|/)submission\.csv$"),
                                            folder / "submission", {".csv"})
                    if not job["csv"]:
                        raise RuntimeError("Ni la submission ni el notebook ofrecen un CSV")
                    print(f"{ref}: CSV recuperado de outputs del notebook (no del archivo del envío)")
                save(state)
                print(f"{ref}: CSV descargado")
            except RuntimeError as exc:
                print(f"{ref}: CSV pendiente: {exc}")
                continue
        if not notebook:
            print(f"{ref}: notebook/pesos pendientes: agrega el título y owner/slug en scripts/kaggle_sources.json")
            continue
        if not job["notebook"]:
            try:
                job["notebook"] = get_files(("kernels", "pull", notebook),
                                            folder / "notebook", {".ipynb"})
                if not job["notebook"]:
                    raise RuntimeError("No se encontró .ipynb en esta versión")
                save(state)
                print(f"{ref}: notebook {notebook} descargado")
            except RuntimeError as exc:
                print(f"{ref}: notebook pendiente: {exc}")
                continue
        if not job["weights"]:
            try:
                job["weights"] = get_files(("kernels", "output", notebook,
                                            "--file-pattern", WEIGHTS),
                                           folder / "weights", {".pt", ".pth", ".ckpt", ".safetensors", ".onnx"})
                if job["weights"]:
                    save(state)
                    print(f"{ref}: {len(job['weights'])} archivo(s) de pesos descargados")
                else:
                    print(f"{ref}: pesos aún no publicados en los outputs del notebook")
            except RuntimeError as exc:
                print(f"{ref}: pesos pendientes: {exc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="una sola consulta; no envía nada")
    args = parser.parse_args()
    try:
        while True:
            poll()
            if args.once:
                break
            time.sleep(600)
    except KeyboardInterrupt:
        print("Sincronización detenida; no se envió nada")


if __name__ == "__main__":
    main()
