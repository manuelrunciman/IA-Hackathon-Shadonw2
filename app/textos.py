"""
shadonw · Textos fijos e interfaz bilingüe (Castellano / Runasimi).

Todas las traducciones al Runasimi (quechua ancashino) están marcadas como
PENDIENTE DE REVISIÓN hasta que las valide un hablante nativo (tarjeta T25).
"""
from datetime import datetime
from zoneinfo import ZoneInfo

from config import DECIMALES, ZONA_HORARIA
from consulta import NIVELES, dia_dicho, hora_dicha, nivel, resumen, utc_a_lima

IDIOMAS = {
    "es": "Castellano",
    "qu": "Runasimi (Quechua)",
}

# T25: estado de revisión lingüística por idioma
ESTADO_TRADUCCION = {
    "es": "revisado",
    "qu": "PENDIENTE DE REVISIÓN",
}

# Diccionario de textos fijos de la interfaz.
# NOTA T25: Toda la sección "qu" está PENDIENTE DE REVISIÓN por un hablante nativo.
TEXTOS = {
    "es": {
        "titulo": "¿Dónde hará más frío?",
        "subtitulo": "Callejón de Huaylas y Cordillera Blanca · cuadros de 3 km",
        "aviso_revision_idioma": "",
        "tab_ganadero": "👨‍🌾 Comparar lugares",
        "tab_muni": "🏛️ Municipalidad",
        "elegir_lugares": "Elige tus dos lugares",
        "lugar_a": "Lugar A",
        "lugar_b": "Lugar B",
        "usar_coordenadas": "📍 Usar coordenadas exactas (opcional)",
        "latitud": "Latitud",
        "longitud": "Longitud",
        "punto_coords": "Punto ({lat:.3f}, {lon:.3f})",
        "pregunta_noche": "¿Dónde hará más frío esta noche y a qué hora?",
        "titulo_proximas_24h": "Mínima en las próximas 24 horas",
        "titulo_por_hora": "Ver a otra hora (hora de Lima)",
        "etiqueta_slider_hora": "Elige la hora (Lima)",
        "aviso_hora_dudosa": (
            "A las 7 de la noche el modelo es menos confiable (salto en los datos de entrenamiento). "
            "Revisa también la hora anterior y la siguiente."
        ),
        "fuera_cobertura": "Fuera de cobertura",
        "sin_dato": "Sin dato a esta hora",
        "fuera_zona_largo": "{nombre}: fuera de la zona que cubre el modelo.",
        "empate_noche": "{a} y {b} tendrán el mismo frío mínimo",
        "misma_celda_noche": "{a} y {b} están en la misma zona de 3 km",
        "mas_frio_noche": "{lugar} estará más frío",
        "diferencia_noche": "{diff:.1f} °C más frío que {otro}",
        "solo_uno_noche": "Solo hay dato dentro de la zona para {lugar}",
        "sin_cobertura_noche": "Los dos lugares están fuera de la zona del modelo.",
        "consejo_helada": "Protege cultivos y abriga al ganado esta noche.",
        "consejo_riesgo": "El suelo y el pasto pueden helar en la madrugada.",
        "consejo_sin_helada": "No se espera helada en las próximas 24 horas.",
        "mas_detalles": "Más detalles del pronóstico",
        "detalle_mas_frio_mapa": "Punto más frío de toda la zona a esa hora: **{t:.1f} °C** a {alt:.0f} m (lat {lat:.2f}, lon {lon:.2f}).",
        "detalle_semaforo": "🔴 **HELADA** (≤ 0 °C) · 🟠 **RIESGO** (0 a 3 °C, puede helar el pasto) · 🟢 **SIN HELADA** (> 3 °C).",
        "detalle_resolucion": "Temperatura del aire a 2 m en cuadros de {km} km.",
        "detalle_fuente": "GFS consultado el {fecha} (hora de Lima) · modelo `{version}`.",
        "modo_ejemplo_aviso": "Modo de ejemplo (sin pesos del modelo): {error}",
        "modo_ejemplo_nota": "Mostrando una comparación de muestra. Cuando agregues `models/model_final.pt` verás el pronóstico real de 48 horas.",
        "error_open_meteo": "No se pudo bajar el pronóstico actual: {error}",
        "reintentar": "🔄 Reintentar",
        "muni_intro": "Ranking de caseríos del más frío al menos frío en las próximas 24 horas y boletín listo para WhatsApp o radio.",
        "muni_provincia": "Provincia",
        "muni_helada": "🔴 HELADA",
        "muni_riesgo": "🟠 RIESGO",
        "muni_sin_helada": "🟢 SIN HELADA",
        "muni_col_nivel": "Semáforo",
        "muni_col_lugar": "Lugar",
        "muni_col_distrito": "Distrito",
        "muni_col_altitud": "Altitud (m)",
        "muni_col_minima": "Mínima (°C)",
        "muni_col_cuando": "Cuándo (Lima)",
        "muni_caption_img": "Boletín listo para imprimir en blanco y negro o reenviar",
        "muni_descargar": "⬇️ Descargar boletín (PNG)",
        "muni_whatsapp": "📲 Enviar por WhatsApp",
        "muni_texto_radio": "📻 Texto del boletín (radio o perifoneo)",
        "mapa_titulo": "Mapa de temperatura",
        "mapa_ayuda": "Toca el mapa para elegir A o B. Alterna con GFS 27 km para ver el detalle de 3 km.",
        "mapa_capa_modelo": "Nuestro modelo 3 km",
        "mapa_capa_gfs": "GFS 27 km",
        "mapa_tocar_a": "📍 Tocar → Lugar A",
        "mapa_tocar_b": "📍 Tocar → Lugar B",
        "mapa_mas_frio": "Más frío",
        "mapa_punto_tocado": "Mapa ({lat:.3f}, {lon:.3f})",
        "mapa_activo_aviso": "📍 {etiqueta} elegido tocando el mapa: {lat:.3f}, {lon:.3f}",
        "mapa_limpiar": "↩️ Volver a lugares de la lista",
        "aviso_boton": "📢 Generar aviso",
        "aviso_copiar_ayuda": "Toca el ícono de copiar en la esquina derecha o compártelo por WhatsApp:",
        "aviso_whatsapp": "📲 Compartir aviso por WhatsApp",
        "demo_sidebar_titulo": "Modo demostración",
        "demo_toggle": "❄️ Demo: noche fría",
        "demo_sidebar_ayuda": (
            "Carga una noche fría real del invierno pasado ({inicio} al {fin}) usando el mismo "
            "modelo de 3 km para mostrar heladas en el video. Solo para demostración."
        ),
        "demo_banner_titulo": "MODO DEMO · EJEMPLO HISTÓRICO ({inicio} al {fin})",
        "demo_banner_cuerpo": (
            "Esto es una noche fría histórica de invierno, NO es el pronóstico de hoy. "
            "Prueba lugares altos como Chavín de Huántar, Pira o la provincia de Huari."
        ),
        "demo_detalle_fuente": "GFS histórico ({inicio} al {fin}, modo demo) · modelo `{version}`.",
    },
    # PENDIENTE DE REVISIÓN (T25 · validar con hablante de quechua ancashino)
    "qu": {
        "titulo": "¿Maychawtaq aswan chiri kanqa?",                          # PENDIENTE DE REVISIÓN
        "subtitulo": "Waylas kiti, Yuraq Urqukuna · 3 km tupuy",             # PENDIENTE DE REVISIÓN
        "aviso_revision_idioma": "Runasimi: PENDIENTE DE REVISIÓN (T25 · quechua en revisión por un hablante).",
        "tab_ganadero": "👨‍🌾 Ishkay sitiuta rikay",                           # PENDIENTE DE REVISIÓN
        "tab_muni": "🏛️ Munisipyu",                                           # PENDIENTE DE REVISIÓN
        "elegir_lugares": "Ishkay sitiuta akray",                             # PENDIENTE DE REVISIÓN
        "lugar_a": "Sitiu A",                                                 # PENDIENTE DE REVISIÓN
        "lugar_b": "Sitiu B",                                                 # PENDIENTE DE REVISIÓN
        "usar_coordenadas": "📍 Coordenadawan akray (munaptiyki)",            # PENDIENTE DE REVISIÓN
        "latitud": "Latitud",                                                 # PENDIENTE DE REVISIÓN
        "longitud": "Longitud",                                               # PENDIENTE DE REVISIÓN
        "punto_coords": "Sitiu ({lat:.3f}, {lon:.3f})",                       # PENDIENTE DE REVISIÓN
        "pregunta_noche": "¿Maychawtaq kay paqas aswan chiri kanqa, ima hurataq?",  # PENDIENTE DE REVISIÓN
        "titulo_proximas_24h": "Aswan chiri 24 hurachaw",                     # PENDIENTE DE REVISIÓN
        "titulo_por_hora": "Huk hurata rikay (Lima hura)",                    # PENDIENTE DE REVISIÓN
        "etiqueta_slider_hora": "Hurata akray (Lima)",                        # PENDIENTE DE REVISIÓN
        "aviso_hora_dudosa": (                                                # PENDIENTE DE REVISIÓN
            "7 p. m. hurachaw willakuyqa mana allichu. "
            "Ñawpaq hurata, qipan huratapis rikay."
        ),
        "fuera_cobertura": "Karuchaw (mana tarinchu)",                        # PENDIENTE DE REVISIÓN
        "sin_dato": "Mana willakuy kanchu",                                   # PENDIENTE DE REVISIÓN
        "fuera_zona_largo": "{nombre}: kay markachawqa mana willakuy kanchu.",  # PENDIENTE DE REVISIÓN
        "empate_noche": "{a} wan {b} kikillan chiri kanqa",                   # PENDIENTE DE REVISIÓN
        "misma_celda_noche": "{a} wan {b} huk 3 km kitillachaw kaykan",       # PENDIENTE DE REVISIÓN
        "mas_frio_noche": "{lugar} aswan chiri kanqa",                        # PENDIENTE DE REVISIÓN
        "diferencia_noche": "{otro} nisqanmanta {diff:.1f} °C aswan chiri",    # PENDIENTE DE REVISIÓN
        "solo_uno_noche": "{lugar} nisqallapaq willakuy kan",                  # PENDIENTE DE REVISIÓN
        "sin_cobertura_noche": "Ishkaynin sitiukunaqa mana kay kitichawchu.", # PENDIENTE DE REVISIÓN
        "consejo_helada": "Chakrata, uywakunatapis allinta qatay.",           # PENDIENTE DE REVISIÓN
        "consejo_riesgo": "Paqarin qasa kanman, allpa chirimunman.",          # PENDIENTE DE REVISIÓN
        "consejo_sin_helada": "Mana qasa kanqachu kay 24 hurachaw.",          # PENDIENTE DE REVISIÓN
        "mas_detalles": "Aswan willakuykuna",                                 # PENDIENTE DE REVISIÓN
        "detalle_mas_frio_mapa": "Aswan chiri kiti kay hurachaw: **{t:.1f} °C**, {alt:.0f} m (lat {lat:.2f}, lon {lon:.2f}).",  # PENDIENTE DE REVISIÓN
        "detalle_semaforo": "🔴 **QASA** (≤ 0 °C) · 🟠 **QASA KANMAN** (0–3 °C) · 🟢 **MANA QASACHU** (> 3 °C).",  # PENDIENTE DE REVISIÓN
        "detalle_resolucion": "Wayra chiri 2 m hanaqchaw, 3 km kitikunachaw ({km} km).",  # PENDIENTE DE REVISIÓN
        "detalle_fuente": "GFS willakuy: {fecha} (Lima hura) · modelo `{version}`.",      # PENDIENTE DE REVISIÓN
        "modo_ejemplo_aviso": "Rikachiylla (mana modelo kanchu): {error}",    # PENDIENTE DE REVISIÓN
        "modo_ejemplo_nota": "Kayqa rikachiyllami. `models/model_final.pt` churaptiykiqa chiqap willakuyta rikanki.",  # PENDIENTE DE REVISIÓN
        "error_open_meteo": "Mana willakuyta urquyta atishqachu: {error}",    # PENDIENTE DE REVISIÓN
        "reintentar": "🔄 Yapay pruebay",                                      # PENDIENTE DE REVISIÓN
        "muni_intro": "Munisipyupaq: llaqtakuna aswan chirimanta qallarispa, WhatsApppaq o radiopaq willakuy.",  # PENDIENTE DE REVISIÓN
        "muni_provincia": "Pruwinsya",                                        # PENDIENTE DE REVISIÓN
        "muni_helada": "🔴 QASA",                                             # PENDIENTE DE REVISIÓN
        "muni_riesgo": "🟠 QASA KANMAN",                                      # PENDIENTE DE REVISIÓN
        "muni_sin_helada": "🟢 MANA QASACHU",                                 # PENDIENTE DE REVISIÓN
        "muni_col_nivel": "Semaforo",                                         # PENDIENTE DE REVISIÓN
        "muni_col_lugar": "Llaqta",                                           # PENDIENTE DE REVISIÓN
        "muni_col_distrito": "Distritu",                                      # PENDIENTE DE REVISIÓN
        "muni_col_altitud": "Altitud (m)",                                    # PENDIENTE DE REVISIÓN
        "muni_col_minima": "Aswan chiri (°C)",                                # PENDIENTE DE REVISIÓN
        "muni_col_cuando": "Ima hura (Lima)",                                 # PENDIENTE DE REVISIÓN
        "muni_caption_img": "Willakuy rapra (imprimipaq o WhatsApppaq)",      # PENDIENTE DE REVISIÓN
        "muni_descargar": "⬇️ Willakuyta urquy (PNG)",                         # PENDIENTE DE REVISIÓN
        "muni_whatsapp": "📲 WhatsAppman apachiy",                             # PENDIENTE DE REVISIÓN
        "muni_texto_radio": "📻 Radiopaq qillqasqa willakuy",                  # PENDIENTE DE REVISIÓN
        "mapa_titulo": "Chiri mapa",                                           # PENDIENTE DE REVISIÓN
        "mapa_ayuda": "Mapata yatay A o B akranaykipaq. 3 km wan 27 km rikay.",  # PENDIENTE DE REVISIÓN
        "mapa_capa_modelo": "Modelo 3 km",                                     # PENDIENTE DE REVISIÓN
        "mapa_capa_gfs": "GFS 27 km",                                          # PENDIENTE DE REVISIÓN
        "mapa_tocar_a": "📍 Yatay → Sitiu A",                                  # PENDIENTE DE REVISIÓN
        "mapa_tocar_b": "📍 Yatay → Sitiu B",                                  # PENDIENTE DE REVISIÓN
        "mapa_mas_frio": "Aswan chiri",                                        # PENDIENTE DE REVISIÓN
        "mapa_punto_tocado": "Mapa ({lat:.3f}, {lon:.3f})",                    # PENDIENTE DE REVISIÓN
        "mapa_activo_aviso": "📍 {etiqueta} mapachaw akrasqa: {lat:.3f}, {lon:.3f}",  # PENDIENTE DE REVISIÓN
        "mapa_limpiar": "↩️ Listamanta yapay akray",                           # PENDIENTE DE REVISIÓN
        "aviso_boton": "📢 Willakuyta ruray",                                  # PENDIENTE DE REVISIÓN
        "aviso_copiar_ayuda": "Qillqata kupyay utaq WhatsAppman apachiy:",     # PENDIENTE DE REVISIÓN
        "aviso_whatsapp": "📲 Willakuyta WhatsAppman apachiy",                 # PENDIENTE DE REVISIÓN
        "demo_sidebar_titulo": "Rikachiy modo",                                # PENDIENTE DE REVISIÓN
        "demo_toggle": "❄️ Demo: chiri paqas",                                 # PENDIENTE DE REVISIÓN
        "demo_sidebar_ayuda": (                                                # PENDIENTE DE REVISIÓN
            "Ñawpaq chiri paqasta ({inicio} – {fin}) kikin 3 km modelowan rikachin. "
            "Rikachiypaqllam."
        ),
        "demo_banner_titulo": "RIKACHIYLLA · ÑAWPAQ CHIRI PAQAS ({inicio} – {fin})",  # PENDIENTE DE REVISIÓN
        "demo_banner_cuerpo": (                                                # PENDIENTE DE REVISIÓN
            "Kayqa ñawpaq watamanta chiri paqasmi, MANAM kunan punchawpa willakuyninchu."
        ),
        "demo_detalle_fuente": "Ñawpaq GFS ({inicio} – {fin}, demo) · modelo `{version}`.",  # PENDIENTE DE REVISIÓN
    },
}

# Etiquetas del semáforo: el color NUNCA va solo (siempre lleva texto legible e imprimible).
# PENDIENTE DE REVISIÓN (T25) para las entradas "qu".
NIVELES_TEXTO = {
    "es": {
        "helada": {"texto": "Helada", "mayus": "HELADA"},
        "riesgo": {"texto": "Riesgo de helada", "mayus": "RIESGO DE HELADA"},
        "sin_helada": {"texto": "Sin helada", "mayus": "SIN HELADA"},
    },
    "qu": {
        "helada": {"texto": "Qasa", "mayus": "QASA"},                         # PENDIENTE DE REVISIÓN
        "riesgo": {"texto": "Qasa kanman", "mayus": "QASA KANMAN"},           # PENDIENTE DE REVISIÓN
        "sin_helada": {"texto": "Mana qasachu", "mayus": "MANA QASACHU"},     # PENDIENTE DE REVISIÓN
    },
}

# PENDIENTE DE REVISIÓN (T25)
_DIAS_QU = ["lunis", "martis", "mirkulis", "huwis", "wirnis", "sawadu", "dumingu"]


def texto(clave, idioma="es", **kwargs):
    """Devuelve el texto fijo en el idioma pedido (respaldo: castellano)."""
    dic = TEXTOS.get(idioma, TEXTOS["es"])
    plantilla = dic.get(clave, TEXTOS["es"][clave])
    return plantilla.format(**kwargs) if kwargs else plantilla


def etiqueta_nivel(cod_nivel, idioma="es"):
    """Devuelve color (emoji de consulta.NIVELES) + texto del semáforo para el idioma."""
    if cod_nivel not in NIVELES:
        return {"color": "⚪", "texto": texto("sin_dato", idioma), "mayus": texto("sin_dato", idioma).upper()}
    dic = NIVELES_TEXTO.get(idioma, NIVELES_TEXTO["es"])[cod_nivel]
    return {"color": NIVELES[cod_nivel]["color"], "texto": dic["texto"], "mayus": dic["mayus"]}


def texto_dia(t, hoy=None, idioma="es"):
    """Día en hora de Lima en castellano (usa consulta.dia_dicho) o Runasimi (PENDIENTE DE REVISIÓN)."""
    if idioma != "qu":
        return dia_dicho(t, hoy=hoy)
    d = utc_a_lima(t).date()
    ref = (utc_a_lima(hoy) if hoy else datetime.now(ZoneInfo(ZONA_HORARIA))).date()
    dias = (d - ref).days
    if dias == 0:
        return "kunan"            # PENDIENTE DE REVISIÓN
    if dias == 1:
        return "waray"            # PENDIENTE DE REVISIÓN
    return _DIAS_QU[d.weekday()]  # PENDIENTE DE REVISIÓN


def texto_hora(t, idioma="es"):
    """Hora de Lima hablada en castellano (usa consulta.hora_dicha) o Runasimi (PENDIENTE DE REVISIÓN)."""
    if idioma != "qu":
        return hora_dicha(t)
    h = utc_a_lima(t).hour
    if h == 0:
        return "chawpi paqas (12 a. m.)"          # PENDIENTE DE REVISIÓN
    if h == 12:
        return "chawpi punchaw (12 m.)"           # PENDIENTE DE REVISIÓN
    franja = (
        "paqarin" if h < 6                        # PENDIENTE DE REVISIÓN
        else "tutapay" if h < 12                  # PENDIENTE DE REVISIÓN
        else "chisi" if h < 19                    # PENDIENTE DE REVISIÓN
        else "paqas"                              # PENDIENTE DE REVISIÓN
    )
    h12 = h if h <= 12 else h - 12
    suf = "a. m." if h < 12 else "p. m."
    return f"{h12} {suf} ({franja})"


def resumen_noche(a_nom, a_min, b_nom, b_min, times, hoy=None, idioma="es", misma_celda=False):
    """
    Responde primero: '¿Dónde hará más frío esta noche y a qué hora?'
    Recibe las salidas de servicio.minimo_proximas para A y B: (i_hora, t_c) o None.
    """
    if a_min is None and b_min is None:
        return {
            "estado": "sin_cobertura",
            "titulo": texto("sin_cobertura_noche", idioma),
            "lugar_mas_frio": None,
            "temp_c": None,
            "nivel": None,
            "cuando": None,
            "detalle": "",
            "consejo": "",
        }

    def _cuando(i_h):
        return f"{texto_dia(times[i_h], hoy=hoy, idioma=idioma)} {texto_hora(times[i_h], idioma=idioma)}"

    def _consejo(nv):
        return texto(f"consejo_{nv}", idioma) if nv else ""

    if a_min is None or b_min is None:
        nom, m = (b_nom, b_min) if a_min is None else (a_nom, a_min)
        i_h, t_c = m
        nv = nivel(t_c)
        cuando = _cuando(i_h)
        return {
            "estado": "solo_uno",
            "titulo": texto("mas_frio_noche", idioma, lugar=nom),
            "lugar_mas_frio": nom,
            "temp_c": t_c,
            "nivel": nv,
            "cuando": cuando,
            "detalle": texto("solo_uno_noche", idioma, lugar=nom),
            "consejo": _consejo(nv),
        }

    ia, ta = a_min
    ib, tb = b_min
    if misma_celda:
        nv = nivel(ta)
        cuando = _cuando(ia)
        return {
            "estado": "misma_celda",
            "titulo": texto("misma_celda_noche", idioma, a=a_nom, b=b_nom),
            "lugar_mas_frio": f"{a_nom} / {b_nom}",
            "temp_c": ta,
            "nivel": nv,
            "cuando": cuando,
            "detalle": "",
            "consejo": _consejo(nv),
        }

    diff = round(ta - tb, DECIMALES)
    if diff == 0:
        nv = nivel(ta)
        cuando = _cuando(ia)
        return {
            "estado": "empate",
            "titulo": texto("empate_noche", idioma, a=a_nom, b=b_nom),
            "lugar_mas_frio": f"{a_nom} y {b_nom}",
            "temp_c": ta,
            "nivel": nv,
            "cuando": cuando,
            "detalle": "",
            "consejo": _consejo(nv),
        }

    if diff < 0:
        frio_nom, otro_nom, i_frio, t_frio = a_nom, b_nom, ia, ta
    else:
        frio_nom, otro_nom, i_frio, t_frio = b_nom, a_nom, ib, tb

    nv = nivel(t_frio)
    cuando = _cuando(i_frio)
    return {
        "estado": "ok",
        "titulo": texto("mas_frio_noche", idioma, lugar=frio_nom),
        "lugar_mas_frio": frio_nom,
        "temp_c": t_frio,
        "nivel": nv,
        "cuando": cuando,
        "detalle": texto("diferencia_noche", idioma, diff=abs(diff), otro=otro_nom),
        "consejo": _consejo(nv),
    }


def resumen_comparacion(resp, idioma="es"):
    """Frase corta de comparación A vs B a una hora, en castellano (consulta.resumen) o Runasimi."""
    if idioma != "qu":
        return resumen(resp)
    # PENDIENTE DE REVISIÓN (T25)
    pts = {x["label"]: x for x in resp["points"]}
    a, b = pts["A"], pts["B"]
    na = a.get("name") or a["label"]
    nb = b.get("name") or b["label"]
    for x, nom in ((a, na), (b, nb)):
        if x["status"] == "outside":
            return f"{nom}: karuchaw kaykan, mana rikayta atinchu."          # PENDIENTE DE REVISIÓN
        if x["status"] == "missing":
            return f"{nom}: kay hurachaw mana willakuy kanchu."               # PENDIENTE DE REVISIÓN
    if a["cell"] == b["cell"]:
        return f"{na} wan {nb} huk {resp['resolution_km']} km kitillachaw ({a['temperature_c']:.1f} °C)."  # PENDIENTE DE REVISIÓN
    d = round(a["temperature_c"] - b["temperature_c"], DECIMALES)
    if d == 0:
        return f"{na} wan {nb} kikillan chiri kanqa ({a['temperature_c']:.1f} °C)."  # PENDIENTE DE REVISIÓN
    frio_n, otro_n = (na, nb) if d < 0 else (nb, na)
    return f"{frio_n}qa {otro_n} nisqanmanta {abs(d):.1f} °C aswan chiri kanqa."     # PENDIENTE DE REVISIÓN


def formatear_lugar(lugar):
    """Etiqueta clara para el selector por nombre: muestra nombre, distrito, provincia y altitud."""
    return f"{lugar['nombre']} · {lugar['altitud_m']} m ({lugar['distrito']}, {lugar['provincia']})"


def completar_niveles(resp):
    """Devuelve una copia del dict del contrato asegurando `level` con consulta.nivel (útil para ejemplo.json)."""
    puntos = []
    for p in resp["points"]:
        copia = dict(p)
        if copia.get("status") == "ok" and copia.get("level") is None:
            copia["level"] = nivel(copia.get("temperature_c"))
        puntos.append(copia)
    return dict(resp, points=puntos)

