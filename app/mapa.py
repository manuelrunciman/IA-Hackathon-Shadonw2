"""
shadonw · Mapa interactivo (T07 / RF-03 / RF-04) con Folium.

Reglas clave (ver AGENTS.md):
- Grilla WRF 70×35: fila 0 = SUR, columna 0 = OESTE (wrf_lats creciente).
- Grilla GFS 17×13: fila 0 = NORTE, columna 0 = OESTE (gfs_lats decreciente).
- La conversión K → °C se hace una sola vez usando consulta.k_a_c.
- GFS 27 km y Nuestro modelo 3 km comparten EXACTAMENTE la misma escala de colores en °C.
"""
import html

import folium
from branca.element import MacroElement, Template
from matplotlib import colormaps
import numpy as np

from consulta import k_a_c

COLORMAP_NOMBRE = "RdYlBu_r"


def _colores_gradiente_css(pasos=9):
    """Lista de colores hex del colormap compartido para leyendas HTML."""
    cmap = colormaps[COLORMAP_NOMBRE]
    vals = np.linspace(0.0, 1.0, pasos)
    hexes = []
    for v in vals:
        r, g, b, _ = cmap(float(v))
        hexes.append(f"#{int(round(r * 255)):02x}{int(round(g * 255)):02x}{int(round(b * 255)):02x}")
    return hexes


def limites_grilla(lats, lons):
    """
    Devuelve [[lat_sur, lon_oeste], [lat_norte, lon_este]] incluyendo media celda
    alrededor de los centros para alinear exactamente cada píxel de la grilla.
    """
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    dlat = abs(float(lats[1] - lats[0])) / 2.0 if len(lats) > 1 else 0.0
    dlon = abs(float(lons[1] - lons[0])) / 2.0 if len(lons) > 1 else 0.0
    return [
        [float(lats.min()) - dlat, float(lons.min()) - dlon],
        [float(lats.max()) + dlat, float(lons.max()) + dlon],
    ]


def recortar_gfs_a_zona(t_gfs_k, gfs_lats, gfs_lons, wrf_lats, wrf_lons):
    """
    Recorta la grilla GFS (17×13, fila 0 = norte) a las celdas que cubren la zona WRF,
    para comparar GFS 27 km vs Modelo 3 km exactamente sobre la misma región.
    """
    gfs_lats = np.asarray(gfs_lats, dtype=float)
    gfs_lons = np.asarray(gfs_lons, dtype=float)
    wrf_lats = np.asarray(wrf_lats, dtype=float)
    wrf_lons = np.asarray(wrf_lons, dtype=float)

    dlat = abs(float(gfs_lats[1] - gfs_lats[0])) / 2.0 if len(gfs_lats) > 1 else 0.125
    dlon = abs(float(gfs_lons[1] - gfs_lons[0])) / 2.0 if len(gfs_lons) > 1 else 0.125

    mask_lat = (gfs_lats >= wrf_lats.min() - dlat) & (gfs_lats <= wrf_lats.max() + dlat)
    mask_lon = (gfs_lons >= wrf_lons.min() - dlon) & (gfs_lons <= wrf_lons.max() + dlon)

    idx_lat = np.where(mask_lat)[0]
    idx_lon = np.where(mask_lon)[0]
    if len(idx_lat) == 0:
        idx_lat = np.arange(len(gfs_lats))
    if len(idx_lon) == 0:
        idx_lon = np.arange(len(gfs_lons))

    sub = np.asarray(t_gfs_k)[np.ix_(idx_lat, idx_lon)]
    return sub, gfs_lats[idx_lat], gfs_lons[idx_lon]


def escala_compartida(t_wrf_k, t_gfs_k=None):
    """
    Calcula (vmin, vmax) en °C compartido entre el modelo 3 km y el GFS 27 km (RF-04).
    """
    arreglos = [k_a_c(np.asarray(t_wrf_k, dtype=float))]
    if t_gfs_k is not None:
        arreglos.append(k_a_c(np.asarray(t_gfs_k, dtype=float)))
    finitos = np.concatenate([a[np.isfinite(a)] for a in arreglos if np.isfinite(a).any()])
    if len(finitos) == 0:
        return -5.0, 20.0
    vmin = float(np.floor(finitos.min()))
    vmax = float(np.ceil(finitos.max()))
    if vmax - vmin < 2.0:
        centro = round((vmin + vmax) / 2.0, 1)
        vmin, vmax = centro - 1.0, centro + 1.0
    return vmin, vmax


def armar_capa_grilla(temp_k, lats, lons, vmin, vmax, fila0_es_sur=True, alpha=0.68):
    """
    Arma la imagen RGBA (uint8, norte arriba) y los límites [[S, O], [N, E]] para Folium.

    - Convierte kelvin → °C usando consulta.k_a_c.
    - Si `fila0_es_sur=True` (WRF), voltea verticalmente para que la fila 0 (SUR)
      quede abajo (`rgba[-1]`) y la esquina sur-oeste `(fila=0, col=0)` quede en `rgba[-1, 0]`.
    - Si `fila0_es_sur=False` (GFS), la fila 0 (NORTE) ya está arriba (`rgba[0]`).
    - Celdas sin dato (NaN) quedan transparentes (alpha = 0).
    """
    t_c = k_a_c(np.asarray(temp_k, dtype=float))
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)

    rango = max(float(vmax) - float(vmin), 1e-6)
    norm = np.clip((t_c - float(vmin)) / rango, 0.0, 1.0)
    valido = np.isfinite(t_c)
    norm = np.where(valido, norm, 0.0)

    cmap = colormaps[COLORMAP_NOMBRE]
    rgba_f = cmap(norm)
    rgba = np.rint(rgba_f * 255.0).astype(np.uint8)
    rgba[..., 3] = np.where(valido, int(round(alpha * 255)), 0).astype(np.uint8)

    # ImageOverlay (origin="upper") espera fila 0 = NORTE y col 0 = OESTE.
    if fila0_es_sur:
        rgba = rgba[::-1, :, :].copy()
    if len(lons) > 1 and lons[0] > lons[-1]:
        rgba = rgba[:, ::-1, :].copy()

    return rgba, limites_grilla(lats, lons)


def leyenda_html(vmin, vmax, titulo_capa):
    """Barra compacta de leyenda en °C (misma escala para GFS 27 km y Modelo 3 km)."""
    colores = ", ".join(_colores_gradiente_css(9))
    medio = (vmin + vmax) / 2.0
    marca_cero = ""
    if vmin < 0.0 < vmax:
        pct = (0.0 - vmin) / (vmax - vmin) * 100.0
        marca_cero = (
            f"<div style='position:relative;height:14px;margin-top:2px;'>"
            f"<span style='position:absolute;left:{pct:.1f}%;transform:translateX(-50%);"
            f"font-size:0.72rem;font-weight:800;color:#1B4D7A;white-space:nowrap;'>▲ 0 °C</span>"
            f"</div>"
        )
    return (
        "<div style='background:#FFFFFF;border:1.5px solid #D6CFC2;border-radius:12px;"
        "padding:10px 12px;margin:6px 0 8px 0;'>"
        f"<div style='font-size:0.82rem;font-weight:800;color:#1C1917;margin-bottom:5px;'>"
        f"{html.escape(titulo_capa)} · °C</div>"
        f"<div style='height:14px;border-radius:999px;border:1px solid rgba(0,0,0,.18);"
        f"background:linear-gradient(90deg,{colores});'></div>"
        f"{marca_cero}"
        "<div style='display:flex;justify-content:space-between;font-size:0.8rem;"
        "font-weight:700;color:#1C1917;margin-top:3px;'>"
        f"<span>{vmin:.0f} °C</span><span>{medio:.0f} °C</span><span>{vmax:.0f} °C</span>"
        "</div></div>"
    )


def _control_leyenda_mapa(vmin, vmax, titulo_capa):
    """Leyenda compacta dentro del mapa Folium (cabe cómodamente en 360 px)."""
    colores = ", ".join(_colores_gradiente_css(7))
    tpl = Template(
        "{% macro html(this, kwargs) %}"
        "<div style='position:fixed;bottom:10px;left:10px;z-index:9999;"
        "background:rgba(255,255,255,0.93);border:1.5px solid #8C4A2F;border-radius:10px;"
        "padding:6px 8px;width:155px;font-family:sans-serif;box-shadow:0 1px 4px rgba(0,0,0,.2);'>"
        f"<div style='font-size:11px;font-weight:800;color:#1C1917;margin-bottom:3px;'>{html.escape(titulo_capa)} (°C)</div>"
        f"<div style='height:10px;border-radius:99px;background:linear-gradient(90deg,{colores});'></div>"
        "<div style='display:flex;justify-content:space-between;font-size:11px;font-weight:700;"
        f"color:#1C1917;margin-top:2px;'><span>{vmin:.0f}°</span><span>{vmax:.0f}°</span></div>"
        "</div>"
        "{% endmacro %}"
    )
    el = MacroElement()
    el._template = tpl
    return el


def construir_mapa(
    temp_k,
    lats,
    lons,
    vmin,
    vmax,
    *,
    fila0_es_sur=True,
    titulo_capa="Nuestro modelo 3 km",
    lugares=None,
    punto_a=None,
    punto_b=None,
    mas_frio=None,
    etiqueta_mas_frio="Más frío",
    alpha=0.68,
):
    """
    Construye el folium.Map interactivo listo para streamlit-folium.

    Parámetros:
    - punto_a, punto_b: (lat, lon, nombre) opcionales
    - mas_frio: (lat, lon, temp_c, altitud_m) de servicio.punto_mas_frio
    - lugares: lista de dicts de app/lugares.json
    """
    rgba, bounds = armar_capa_grilla(
        temp_k, lats, lons, vmin, vmax, fila0_es_sur=fila0_es_sur, alpha=alpha
    )
    centro = [
        (bounds[0][0] + bounds[1][0]) / 2.0,
        (bounds[0][1] + bounds[1][1]) / 2.0,
    ]

    m = folium.Map(
        location=centro,
        zoom_start=8,
        tiles="OpenStreetMap",
        control_scale=True,
    )
    folium.TileLayer(
        tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        attr="Map data: © OpenStreetMap contributors, SRTM | Map style: © OpenTopoMap (CC-BY-SA)",
        name="Relieve (OpenTopoMap)",
        overlay=False,
        control=True,
        show=False,
    ).add_to(m)

    folium.raster_layers.ImageOverlay(
        image=rgba,
        bounds=bounds,
        origin="upper",
        pixelated=True,
        opacity=1.0,
        name=titulo_capa,
        interactive=False,
    ).add_to(m)

    # Puntos de lugares.json con su nombre y altitud
    if lugares:
        for lug in lugares:
            nom = html.escape(str(lug["nombre"]))
            alt = lug.get("altitud_m", "")
            tip = f"{nom} ({alt} m)" if alt != "" else nom
            folium.CircleMarker(
                location=[float(lug["lat"]), float(lug["lon"])],
                radius=4,
                color="#1C1917",
                weight=1.5,
                fill=True,
                fill_color="#FFFFFF",
                fill_opacity=0.92,
                tooltip=tip,
                popup=folium.Popup(
                    f"<b>{nom}</b><br>{html.escape(str(lug.get('distrito', '')))}, "
                    f"{html.escape(str(lug.get('provincia', '')))} · {alt} m",
                    max_width=180,
                ),
            ).add_to(m)

    # Marcadores de Lugar A y Lugar B
    for etiqueta, pt, bg in (("A", punto_a, "#1B4D7A"), ("B", punto_b, "#8C4A2F")):
        if pt is None:
            continue
        lat, lon, nom = pt
        et_txt = html.escape(f"{etiqueta} · {nom}")
        folium.Marker(
            location=[float(lat), float(lon)],
            tooltip=et_txt,
            icon=folium.DivIcon(
                icon_size=(140, 26),
                icon_anchor=(12, 13),
                html=(
                    f"<div style='display:inline-block;background:{bg};color:#FFFFFF;"
                    "font-family:sans-serif;font-size:11px;font-weight:800;"
                    "padding:3px 7px;border-radius:999px;border:2px solid #FFFFFF;"
                    f"box-shadow:0 2px 5px rgba(0,0,0,.35);white-space:nowrap;'>{et_txt}</div>"
                ),
            ),
        ).add_to(m)

    # Punto más frío con texto siempre visible (RF-03: se lee sin depender de los colores)
    if mas_frio is not None:
        lat_f, lon_f, tmin_c, alt_m = mas_frio
        txt_frio = html.escape(f"❄️ {etiqueta_mas_frio}: {tmin_c:.1f} °C ({alt_m:.0f} m)")
        folium.Marker(
            location=[float(lat_f), float(lon_f)],
            tooltip=txt_frio,
            icon=folium.DivIcon(
                icon_size=(185, 28),
                icon_anchor=(14, 14),
                html=(
                    "<div style='display:inline-block;background:#1C1917;color:#FFFFFF;"
                    "font-family:sans-serif;font-size:11px;font-weight:800;"
                    "padding:4px 8px;border-radius:8px;border:2px solid #93C5FD;"
                    f"box-shadow:0 2px 6px rgba(0,0,0,.45);white-space:nowrap;'>{txt_frio}</div>"
                ),
            ),
        ).add_to(m)

    m.add_child(_control_leyenda_mapa(vmin, vmax, titulo_capa))
    folium.LayerControl(collapsed=True).add_to(m)
    m.fit_bounds(bounds)
    return m
