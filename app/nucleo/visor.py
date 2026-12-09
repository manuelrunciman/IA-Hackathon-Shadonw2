"""Mapa interactivo que corre entero en el navegador (Leaflet): Mapa, Laboratorio y Avisar.

Python solo envía los números que ya salieron del modelo; aquí no se predice nada.
"""
import base64
import json

import numpy as np

from . import mapa

_PLANTILLA = (__import__("pathlib").Path(__file__).parent / "visor.html")


def _b64(a):
    """Decimales con una cifra como enteros de 16 bits: unas 4 veces menos datos que en texto."""
    return base64.b64encode(np.round(np.asarray(a, dtype=float) * 10).astype("<i2").tobytes()).decode()


def pagina(modo, sal, gfs, horas, idx, est, lugares, hitos, tv, inicial=0, punto=None, idx_noche=(), ab=None, puente=None, pines=None, muni=False, vista=None, capa=None):
    """modo: 'mapa' (ciudadano), 'lab' (municipio) o 'punto' (solo el mapa con un pueblo marcado)."""
    s = sal[idx]
    g = gfs[idx]
    datos = {
        "modo": modo,
        "T": _b64(s[..., 1] - 273.15), "RH": _b64(s[..., 0]), "U": _b64(s[..., 2]), "V": _b64(s[..., 3]),
        "GT": _b64(g[..., 1] - 273.15),
        "dem": np.round(est["dem"]).astype(int).ravel().tolist(),
        "lat": np.round(est["wrf_lats"], 5).tolist(), "lon": np.round(est["wrf_lons"], 5).tolist(),
        "glat": np.round(est["gfs_lats"], 5).tolist(), "glon": np.round(est["gfs_lons"], 5).tolist(),
        "horas": [f"{horas[k]:%H:%M}" for k in idx],
        "fechas": [f"{horas[k]:%d/%m}" for k in idx],
        "noche": [idx.index(k) for k in idx_noche if k in idx],
        "inicial": int(inicial), "punto": punto, "ab": ab, "puente": puente, "pines": pines, "muni": muni, "vista": vista, "capa": capa,
        "lugares": [[l["nombre"], l["lat"], l["lon"], l.get("provincia", "")] for l in lugares],
        "hitos": [[n, tipo, a, o] for n, tipo, a, o in hitos],
        "escalas": {k: [mapa.ESCALAS[v][1], mapa.ESCALAS[v][2], mapa.ESCALAS[v][3]]
                    for k, v in (("temp", "tmin"), ("hum", "hum"), ("viento", "viento"))},
        "t": tv,
    }
    # "<" escapado: ningún texto puede cerrar la etiqueta <script>
    return _PLANTILLA.read_text(encoding="utf-8").replace("__DATOS__", json.dumps(datos).replace("<", "\\u003c"))
