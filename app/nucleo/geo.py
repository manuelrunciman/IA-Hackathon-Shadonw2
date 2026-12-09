"""Nombre de un punto del mapa: lista local, luego OpenStreetMap y, si no hay, solo la posición."""
from math import cos, hypot, radians

import requests

# (nombre, tipo, lat, lon). Wikipedia; Alpamayo: mountain-forecast.com
HITOS = [
    ("Nevado Huascarán", "nevado", -9.12167, -77.60417),
    ("Nevado Huandoy", "nevado", -9.02861, -77.66556),
    ("Nevado Alpamayo", "nevado", -8.88, -77.65),
    ("Lagunas de Llanganuco", "laguna", -9.06750, -77.63806),
    ("Punta Olímpica", "paso", -9.13, -77.57),
    ("Glaciar Pastoruri", "nevado", -9.92, -77.19),
]
CERCA_KM = 2.0
CLAVES_OSM = ("peak", "glacier", "water", "natural", "tourism", "historic", "isolated_dwelling",
              "hamlet", "village", "town", "city", "suburb", "locality")


def distancia_km(lat1, lon1, lat2, lon2):
    return 111.2 * hypot(lat1 - lat2, (lon1 - lon2) * cos(radians(lat1)))


def mas_cercano(lat, lon, lugares):
    """(nombre, km) del pueblo o hito local más cercano."""
    todos = [(l["nombre"], l["lat"], l["lon"]) for l in lugares] + [(n, a, o) for n, _, a, o in HITOS]
    return min(((n, distancia_km(lat, lon, a, o)) for n, a, o in todos), key=lambda x: x[1])


def nombre_osm(lat, lon):
    """Nombre según OpenStreetMap (Nominatim) o None. Una consulta por toque; quien llama debe usar caché.
    Los errores de red se propagan para que un fallo no quede guardado en la caché."""
    r = requests.get("https://nominatim.openstreetmap.org/reverse",
                     params={"lat": f"{lat:.4f}", "lon": f"{lon:.4f}", "format": "jsonv2", "zoom": 15,
                             "accept-language": "es"},
                     headers={"User-Agent": "Shadonw-hackathon-IA-PUCP/1.0"}, timeout=4)
    r.raise_for_status()
    direccion = r.json().get("address", {})
    # solo nombres de un sitio concreto: un distrito o una carretera no identifican el punto
    return next((direccion[k] for k in CLAVES_OSM
                 if direccion.get(k) and direccion[k] not in ("yes", "water")), None)
