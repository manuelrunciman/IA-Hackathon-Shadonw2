"""Lugares con nombre. Coordenadas APROXIMADAS del centro poblado: verifícalas antes de entregar."""
import numpy as np

# nombre, provincia, lat, lon
LUGARES = [
    ("Huaraz", "Huaraz", -9.528, -77.528),
    ("Olleros", "Huaraz", -9.667, -77.466),
    ("Taricá", "Huaraz", -9.393, -77.575),
    ("Anta", "Carhuaz", -9.358, -77.599),
    ("Marcará", "Carhuaz", -9.322, -77.604),
    ("Carhuaz", "Carhuaz", -9.282, -77.646),
    ("Mancos", "Yungay", -9.190, -77.714),
    ("Yungay", "Yungay", -9.139, -77.744),
    ("Caraz", "Huaylas", -9.049, -77.810),
    ("Recuay", "Recuay", -9.722, -77.456),
    ("Ticapampa", "Recuay", -9.760, -77.443),
    ("Catac", "Recuay", -9.808, -77.431),
    ("Conococha", "Recuay", -10.125, -77.297),
    ("Chiquián", "Bolognesi", -10.151, -77.157),
    ("Chavín de Huántar", "Huari", -9.586, -77.177),
]


def celda(est, lat, lon):
    d = (est["lat"] - lat) ** 2 + ((est["lon"] - lon) * np.cos(np.radians(lat))) ** 2
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return int(i), int(j)


def celda_gfs(est, lat, lon):
    d = (est["glat"] - lat) ** 2 + (est["glon"] - lon) ** 2
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return int(i), int(j)


def ubicar(est):
    """Lugares que caen dentro de la grilla de 3 km, con su celda."""
    la, lo, m = est["lat"], est["lon"], 0.02
    out = []
    for nombre, prov, lat, lon in LUGARES:
        if la.min() - m <= lat <= la.max() + m and lo.min() - m <= lon <= lo.max() + m:
            i, j = celda(est, lat, lon)
            out.append(dict(nombre=nombre, provincia=prov, lat=lat, lon=lon, i=i, j=j,
                            altitud=int(round(est["dem"][i, j]))))
    return out
