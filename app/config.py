"""
shadonw · Configuración compartida del producto (rutas, versión de pesos, zona horaria).

Todo lo que pueda cambiar entre máquinas o versiones va aquí, no repartido en el código.
"""
import os
from pathlib import Path

APP = Path(__file__).resolve().parent        # carpeta app/
RAIZ = APP.parent                            # raíz del repositorio
DATA = RAIZ / "data"                         # data de Kaggle (no se sube a GitHub)
MODELS = RAIZ / "models"                     # pesos finales

STATIC = DATA / "static.npz"                 # dem, wrf_lats, wrf_lons, gfs_lats, gfs_lons
# lo guarda train/submission_notebook.ipynb; se puede cambiar con la variable SHADONW_PESOS
PESOS = Path(os.environ.get("SHADONW_PESOS", MODELS / "model_final.pt"))
MODEL_VERSION = os.environ.get("SHADONW_VERSION", "gracia-v2-0.49423")   # cambiar junto con los pesos

LUGARES = APP / "lugares.json"               # centros poblados (OpenStreetMap) para elegir por nombre
EJEMPLO_JSON = APP / "ejemplo.json"          # respuesta de ejemplo para avanzar la interfaz sin modelo
GFS_CACHE = APP / "gfs_cache.npz"
GFS_DEMO_CACHE = APP / "gfs_demo_cache.npz"  # caché en disco del modo demo histórico (solo producto)
DEMO_FECHA_INICIO = "2025-07-12"             # noche fría histórica jun–ago 2025 (nunca usar para entrenar)
DEMO_FECHA_FIN = "2025-07-13"

ZONA_HORARIA = "America/Lima"
RESOLUCION_KM = 3
DECIMALES = 1                                # precisión con la que se muestra y se compara la temperatura
