"""
shadonw · Configuración compartida del producto (rutas, versión de pesos, zona horaria).

Todo lo que pueda cambiar entre máquinas o versiones va aquí, no repartido en el código.
"""
from pathlib import Path

APP = Path(__file__).resolve().parent        # carpeta app/
RAIZ = APP.parent                            # raíz del repositorio
DATA = RAIZ / "data"                         # data de Kaggle (no se sube a GitHub)
MODELS = RAIZ / "models"                     # pesos finales

STATIC = DATA / "static.npz"                 # dem, wrf_lats, wrf_lons, gfs_lats, gfs_lons
PESOS = MODELS / "model_final.pt"            # lo guarda train/submission_notebook.ipynb
MODEL_VERSION = "gracia-v2-0.49423"          # cambiar junto con los pesos

EJEMPLO_JSON = APP / "ejemplo.json"          # respuesta de ejemplo para avanzar la interfaz sin modelo
GFS_CACHE = APP / "gfs_cache.npz"

ZONA_HORARIA = "America/Lima"
RESOLUCION_KM = 3
DECIMALES = 1                                # precisión con la que se muestra y se compara la temperatura
