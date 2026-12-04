"""Mapa Folium: modelo 3 km vs GFS 27 km, con la misma escala de color."""
import html

import numpy as np
import folium
from branca.colormap import LinearColormap

ESCALAS = {
    "tmin": ("Temperatura mínima (°C)", ["#3B1F6B", "#2C63B0", "#7FC4D9", "#F4EBC1", "#E58B3A", "#9E2B25"], -12, 24),
    "hum": ("Humedad máxima (%)", ["#A8642A", "#EBD9A7", "#8CC7B5", "#1F5F8B"], 0, 100),
    "viento": ("Viento máximo (km/h)", ["#F7F4EA", "#B9C99A", "#5C8C6E", "#274B5E", "#2B1B3D"], 0, 40),
}


def campo(x, idx, var):
    """x: (N, filas, cols, 4). Resume la noche por celda."""
    s = x[idx]
    if var == "tmin":
        return s[..., 1].min(axis=0) - 273.15
    if var == "hum":
        return s[..., 0].max(axis=0)
    return np.hypot(s[..., 2], s[..., 3]).max(axis=0) * 3.6


def construir(valores, lat, lon, var, limites, lugares=(), seleccion=None, etiqueta=None, hitos=()):
    """limites = [[lat_sur, lon_oeste], [lat_norte, lon_este]] de la zona del modelo."""
    nombre, colores, vmin, vmax = ESCALAS[var]
    escala = LinearColormap(colores, vmin=vmin, vmax=vmax, caption=nombre)
    (s, w), (n, e) = limites
    # Una sola imagen de 70x35 píxeles: mucho más liviana que dibujar celda por celda.
    # Cada píxel toma la celda más cercana de la grilla de origen (3 km o 27 km), sin suavizar.
    lats, lons = np.linspace(s, n, 70), np.linspace(w, e, 35)
    fila = np.abs(lat[:, 0][None] - lats[:, None]).argmin(axis=1)
    col = np.abs(lon[0, :][None] - lons[:, None]).argmin(axis=1)
    rgba = np.array([[escala.rgba_floats_tuple(float(v)) for v in f] for f in valores[np.ix_(fila, col)]])
    medio_lat, medio_lon = (n - s) / 69 / 2, (e - w) / 34 / 2

    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=9, tiles="OpenStreetMap", prefer_canvas=True)
    m.fit_bounds(limites)
    folium.raster_layers.ImageOverlay(
        rgba, bounds=[[s - medio_lat, w - medio_lon], [n + medio_lat, e + medio_lon]],
        origin="lower", opacity=0.68, mercator_project=True).add_to(m)
    m.get_root().header.add_child(folium.Element("<style>.leaflet-image-layer{image-rendering:pixelated}</style>"))
    for l in lugares:
        folium.CircleMarker([l["lat"], l["lon"]], radius=4, color="#111111", fill=True,
                            fill_color="#ffffff", fill_opacity=1, tooltip=l["nombre"]).add_to(m)
    if seleccion:
        folium.CircleMarker(
            seleccion, radius=10, color="#111111", weight=4, fill=False,
            tooltip=folium.Tooltip(html.escape(etiqueta), permanent=True, direction="top") if etiqueta else None,
        ).add_to(m)
    for nombre, tipo, la, lo in hitos:
        if limites[0][0] <= la <= limites[1][0] and limites[0][1] <= lo <= limites[1][1]:
            folium.CircleMarker((la, lo), radius=6, weight=2, color="#2B4250", fill=True, fill_opacity=1,
                                fill_color="#FFFFFF" if tipo == "nevado" else "#3FA7D6", tooltip=nombre).add_to(m)
    return m


def leyenda(var, titulo):
    """Leyenda en HTML: la de branca se corta en pantallas de celular."""
    _, colores, vmin, vmax = ESCALAS[var]
    return (f'<div style="font-size:.9rem">{titulo}<div style="height:12px;border-radius:6px;'
            f'background:linear-gradient(90deg,{",".join(colores)})"></div>'
            f'<div style="display:flex;justify-content:space-between"><span>{vmin}</span>'
            f'<span>{(vmin + vmax) // 2}</span><span>{vmax}</span></div></div>')
