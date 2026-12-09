"""Calcula el pronóstico y lo guarda para que la página solo lo lea.

  python app/actualizar_pronostico.py            # una vez
  python app/actualizar_pronostico.py --cada 3   # repite cada 3 horas (déjalo abierto en otra terminal)
  python app/actualizar_pronostico.py --demo     # la noche fría de demostración
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nucleo import pronostico  # noqa: E402


def una_vez(demo):
    t0 = time.time()
    r = pronostico.calcular(demo, lambda k, n: print(f"\r  calculando {k}/{n}", end="", flush=True))
    pronostico.guardar(demo, r)
    print(f"\nListo en {time.time() - t0:.0f} s: {pronostico.ruta(demo)}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--demo", action="store_true")
    a.add_argument("--cada", type=float, help="repetir cada N horas")
    o = a.parse_args()
    while True:
        try:
            una_vez(o.demo)
        except Exception as e:
            print("\nNo se pudo actualizar:", e)
            if not o.cada:
                sys.exit(1)
        if not o.cada:
            break
        time.sleep(o.cada * 3600)
