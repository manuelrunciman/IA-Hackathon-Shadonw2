import sys
from pathlib import Path

# los módulos de app/ se importan entre sí por nombre (como gfs_forecast)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
