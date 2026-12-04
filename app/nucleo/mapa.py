"""Mapa Folium: modelo 3 km vs GFS 27 km, con la misma escala de color."""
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


def construir(valores, lat, lon, var, limites, lugares=(), seleccion=None):
    """limites = [[lat_sur, lon_oeste], [lat_norte, lon_este]] de la zona del modelo."""
    nombre, colores, vmin, vmax = ESCALAS[var]
    escala = LinearColormap(colores, vmin=vmin, vmax=vmax, caption=nombre)
    dlat = np.abs(np.diff(lat, axis=0)).mean() / 2
    dlon = np.abs(np.diff(lon, axis=1)).mean() / 2
    (s, w), (n, e) = limites
    rasgos = []
    for i in range(lat.shape[0]):
        for j in range(lat.shape[1]):
            a, b = max(lat[i, j] - dlat, s), min(lat[i, j] + dlat, n)
            c, d = max(lon[i, j] - dlon, w), min(lon[i, j] + dlon, e)
            if a >= b or c >= d:
                continue
            rasgos.append({"type": "Feature", "properties": {"c": escala(float(valores[i, j]))},
                           "geometry": {"type": "Polygon", "coordinates": [[[c, a], [d, a], [d, b], [c, b], [c, a]]]}})
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=9, tiles="OpenStreetMap")
    m.fit_bounds(limites)
    folium.GeoJson({"type": "FeatureCollection", "features": rasgos},
                   style_function=lambda f: {"fillColor": f["properties"]["c"], "fillOpacity": 0.68,
                                             "weight": 0.2, "color": "#ffffff"}).add_to(m)
    for l in lugares:
        folium.CircleMarker([l["lat"], l["lon"]], radius=4, color="#111111", fill=True,
                            fill_color="#ffffff", fill_opacity=1, tooltip=l["nombre"]).add_to(m)
    if seleccion:
        folium.CircleMarker(seleccion, radius=10, color="#111111", weight=4, fill=False).add_to(m)
    return m


def leyenda(var, titulo):
    """Leyenda en HTML: la de branca se corta en pantallas de celular."""
    _, colores, vmin, vmax = ESCALAS[var]
    return (f'<div style="font-size:.9rem">{titulo}<div style="height:12px;border-radius:6px;'
            f'background:linear-gradient(90deg,{",".join(colores)})"></div>'
            f'<div style="display:flex;justify-content:space-between"><span>{vmin}</span>'
            f'<span>{(vmin + vmax) // 2}</span><span>{vmax}</span></div></div>')
