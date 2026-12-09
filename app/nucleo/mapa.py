"""Mapa Folium: modelo 3 km vs GFS 27 km, con la misma escala de color."""
import html
import json

import numpy as np
import folium
from branca.element import MacroElement, Template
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


def serie(x, idx, var):
    """Mapas hora por hora (sin resumir) de la variable elegida."""
    s = x[idx]
    if var == "tmin":
        return s[..., 1] - 273.15
    if var == "hum":
        return s[..., 0]
    return np.hypot(s[..., 2], s[..., 3]) * 3.6


def momento(x, idx, var, i, j):
    """Posición (dentro de idx) de la hora en que ocurre el extremo en una celda."""
    v = serie(x, idx, var)[:, i, j]
    return int(v.argmin() if var == "tmin" else v.argmax())


def _imagen(valores, lat, lon, var, limites):
    colores, vmin, vmax = ESCALAS[var][1:]
    escala = LinearColormap(colores, vmin=vmin, vmax=vmax)
    (s, w), (n, e) = limites
    # Una sola imagen de 70x35 píxeles: mucho más liviana que dibujar celda por celda.
    # Cada píxel toma la celda más cercana de la grilla de origen (3 km o 27 km), sin suavizar.
    lats, lons = np.linspace(s, n, 70), np.linspace(w, e, 35)
    fila = np.abs(lat[:, 0][None] - lats[:, None]).argmin(axis=1)
    col = np.abs(lon[0, :][None] - lons[:, None]).argmin(axis=1)
    rgba = np.array([[escala.rgba_floats_tuple(float(v)) for v in f] for f in valores[np.ix_(fila, col)]])
    # En bytes (0-255): si recibe decimales, folium reescala cada canal y los colores no coinciden con la leyenda
    rgba = np.round(rgba * 255).astype(np.uint8)
    medio_lat, medio_lon = (n - s) / 69 / 2, (e - w) / 34 / 2
    return folium.raster_layers.ImageOverlay(
        rgba, bounds=[[s - medio_lat, w - medio_lon], [n + medio_lat, e + medio_lon]],
        origin="lower", opacity=0.68, mercator_project=True)


def construir(valores, lat, lon, var, limites, lugares=(), seleccion=None, etiqueta=None, hitos=()):
    """limites = [[lat_sur, lon_oeste], [lat_norte, lon_este]] de la zona del modelo."""
    (s, w), (n, e) = limites
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=9, tiles="OpenStreetMap", prefer_canvas=True)
    m.fit_bounds(limites)
    capa = _imagen(valores, lat, lon, var, limites).add_to(m)
    m.capa_modelo = capa
    m.get_root().header.add_child(folium.Element("<style>.leaflet-image-layer{image-rendering:pixelated}</style>"))
    for l in lugares:
        folium.CircleMarker([l["lat"], l["lon"]], radius=5, color="#2B4250", weight=2, fill=True,
                            fill_color="#2B4250", fill_opacity=1, tooltip=l["nombre"]).add_to(m)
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


class _Reproductor(MacroElement):
    """Botón y deslizador que cambian la imagen en el propio navegador, sin recargar la página."""
    _template = Template("""
    {% macro script(this, kwargs) %}
    (function () {
      var capa = {{ this.capa }}, cuadros = {{ this.cuadros }}, horas = {{ this.horas }}, k = 0, reloj = null;
      var caja = L.control({position: "bottomleft"});
      caja.onAdd = function () {
        var d = L.DomUtil.create("div", "reproductor");
        d.innerHTML = '<button type="button"></button><div><b aria-live="polite"></b>' +
          '<input type="range" min="0" step="1" value="0"></div>';
        L.DomEvent.disableClickPropagation(d); L.DomEvent.disableScrollPropagation(d);
        return d;
      };
      caja.addTo({{ this._parent.get_name() }});
      var d = caja.getContainer(), boton = d.querySelector("button"), texto = d.querySelector("b"),
          barra = d.querySelector("input"), rotulos = {{ this.rotulos }};
      barra.max = cuadros.length - 1; barra.setAttribute("aria-label", rotulos[2]);
      function ver(n) { k = n; capa.setUrl(cuadros[k]); barra.value = k; texto.textContent = horas[k];
                        barra.setAttribute("aria-valuetext", horas[k]); }
      function parar() { clearInterval(reloj); reloj = null; boton.textContent = "\\u25B6"; boton.setAttribute("aria-label", rotulos[0]); }
      boton.onclick = function () {
        if (reloj) { parar(); return; }
        boton.textContent = "\\u275A\\u275A"; boton.setAttribute("aria-label", rotulos[1]);
        ver((k + 1) % cuadros.length);
        reloj = setInterval(function () { ver((k + 1) % cuadros.length); }, 800);
      };
      barra.oninput = function () { parar(); ver(Number(barra.value)); };
      parar(); ver(0);
    })();
    {% endmacro %}
    """)

    def __init__(self, capa, cuadros, horas, rotulos):
        super().__init__()
        self.capa, self.cuadros = capa, json.dumps(cuadros)
        self.horas, self.rotulos = json.dumps(horas), json.dumps(rotulos)


def animado(cuadros, etiquetas, lat, lon, var, limites, lugares, rotulos, hitos=()):
    """HTML autónomo del mapa que avanza hora por hora. rotulos = [reproducir, pausar, elegir hora]."""
    m = construir(cuadros[0], lat, lon, var, limites, lugares, hitos=hitos)
    urls = [_imagen(c, lat, lon, var, limites).url for c in cuadros]
    m.options["zoomSnap"] = 0.25
    for hijo in [h for h, v in m._children.items() if type(v).__name__ == "FitBounds"]:
        del m._children[hijo]
    m.fit_bounds(limites, padding_top_left=[0, 4], padding_bottom_right=[0, 100])  # franja libre para el reproductor
    m.get_root().header.add_child(folium.Element(
        "<style>.reproductor{display:flex;gap:10px;align-items:center;background:#fff;border-radius:14px;"
        "padding:8px 12px;box-shadow:0 2px 8px #0003;font-family:sans-serif;color:#2B4250;width:min(78vw,340px)}"
        ".reproductor button{width:44px;height:44px;border-radius:50%;border:0;background:#3D7391;color:#fff;"
        "font-size:15px;cursor:pointer;flex:none}.reproductor div{flex:1}.reproductor input{width:100%}</style>"))
    m.add_child(_Reproductor(m.capa_modelo.get_name(), urls, etiquetas, rotulos))
    return m.get_root().render()
