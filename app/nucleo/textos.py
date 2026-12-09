"""Textos en castellano y runasimi (quechua de Áncash).

IMPORTANTE: el quechua es un BORRADOR. Debe revisarlo una persona quechuahablante de Áncash.
"""
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]

T = {
    "es": {
        "titulo": "Shadonw", "lema": "Heladas en el Callejón de Huaylas",
        "pestanas": ["Mi lugar", "Mapa", "Comparar", "Municipio"],
        "lugar": "Tu pueblo", "noche": "Noche", "hoy": "Esta noche", "manana": "Mañana", "variable": "Qué ver",
        "escala": "Detalle", "verde": "Sin helada", "ambar": "Cuidado", "rojo": "Helada",
        "cuando": "{lugar}, lo más frío a las {h}",
        "humedad": "Humedad", "viento": "Viento", "altitud": "Altura",
        "compartir": "Compartir aviso", "usar_ia": "Redactar con IA", "generar": "Redactar de nuevo",
        "whatsapp": "Enviar por WhatsApp", "descargar": "Descargar", "toca": "Toca el mapa para ver un punto.",
        "boletin": "Boletín de heladas", "provincia": "Provincia", "todas": "Todas",
        "fuera": "Ese punto está fuera de la zona del modelo.", "nota": "Pronóstico automático, puede fallar.",
        "demo": "Ver una noche fría pasada (demo)", "demo_aviso": "DEMO: noche pasada. No es un aviso vigente.",
        "respaldo": "Open-Meteo no respondió. Se usa la última descarga, de hace {h:.0f} h.",
        "col_lugar": "Lugar", "col_hora": "Hora", "modelo": "Modelo 3 km", "gfs": "GFS 27 km",
        "tmin_var": "Temperatura mínima (°C)", "hum_var": "Humedad máxima (%)", "viento_var": "Viento máximo (km/h)",
        "ab": "Compara dos lugares o dos noches.",
        "mas_frio": "Más frío: {x} ({lugar}), por {d} °C.", "igual": "A y B tienen la misma mínima.",
        "cerca": "cerca de {lugar} ({km} km)", "ligero": "Versión ligera", "no_oficial": "Pronóstico automático de Shadonw. No es un aviso oficial; consulta a SENAMHI.", "temp_noche": "Temperatura durante la noche", "mas_fria": "La más fría", "mi_zona": "Zona cerca de {lugar}", "comparar_gfs": "Comparar con el pronóstico mundial (27 km)", "mundial": "Mundial 27 km", "mi_ubicacion": "Usar mi ubicación", "buscando": "Buscando tu ubicación…", "sin_ubicacion": "No se pudo obtener tu ubicación. Revisa el permiso del navegador; fuera de esta computadora se necesita https.", "tu_ubicacion": "Tu ubicación", "idioma": "Idioma", "seccion": "Sección", "minima": "Mínima", "altura_m": "Altura (m)", "estado_col": "Estado", "mapa_voz": "El mapa es visual. Para leer los datos pueblo por pueblo usa la sección Municipio.", "posicion": "Punto sin nombre", "pueblo": "Pueblo", "nevado": "Nevado", "laguna": "Laguna", "origen": "Redacción", "cargando": "Calculando el mapa a 3 km…",
        "f_pronostico": "Pronóstico", "f_detalle": "Detalle a 3 km: modelo de Shadonw, entrenado con simulaciones WRF de AIRE-ANDINO (PUCP)",
        "f_oficial": "Avisos oficiales: SENAMHI",
        "pie": "Hora de Perú. Helada: 0 °C o menos. Cuidado: hasta 4 °C.",
    },
    # Quechua de Áncash (Callejón de Huaylas). Fuentes de las palabras en QUECHUA.md
    "qu": {
        "titulo": "Shadonw", "lema": "Callejón de Huaylaschaw qaha",
        "pestanas": ["Markaa", "Mapa", "Iwalatsiy", "Municipio"],
        "lugar": "Markayki", "noche": "Paqas", "hoy": "Kanan paqas", "manana": "Waray paqas", "variable": "Imata rikay",
        "escala": "Mapa", "verde": "Manam qaha", "ambar": "Musyay", "rojo": "Qaha",
        "cuando": "{lugar}: {h} horachaw masta alalan",
        "humedad": "Uqu", "viento": "Wayra", "altitud": "Altura",
        "compartir": "Willakuy", "usar_ia": "IA-wan qillqay", "generar": "Yapay qillqay",
        "whatsapp": "WhatsApp-pa apatsiy", "descargar": "Apakuy", "toca": "Mapata yatay.",
        "boletin": "Qaha willakuy", "provincia": "Provincia", "todas": "Llapan",
        "fuera": "Tsayqa mapapa hawanchawmi.", "nota": "Pantanmanmi.",
        "demo": "Pasashqa alalaq paqasta rikay (demo)", "demo_aviso": "DEMO: pasashqa paqasmi. Manam kananpaqtsu.",
        "respaldo": "Open-Meteo manam rimarirqantsu. {h:.0f} hora ñawpa willakuymi.",
        "col_lugar": "Marka", "col_hora": "Hora", "modelo": "Modelo 3 km", "gfs": "GFS 27 km",
        "tmin_var": "Alalay (°C)", "hum_var": "Uqu (%)", "viento_var": "Wayra (km/h)",
        "ab": "Ishkay markata, ishkay paqasta iwalatsiy.",
        "mas_frio": "Masta alalan: {x} ({lugar}), {d} °C.", "igual": "A-wan B iwallam alalan.",
        "cerca": "{lugar} kuchunchaw ({km} km)", "ligero": "Versión ligera", "no_oficial": "Shadonw automático pronósticom. Manam oficial willakuytsu; SENAMHI willakuyninta rikay.", "temp_noche": "Paqas alalay", "mas_fria": "Masta alalan", "mi_zona": "{lugar} kuchunchaw", "comparar_gfs": "27 km pronósticowan iwalatsiy", "mundial": "27 km", "mi_ubicacion": "Maychaw kanqaata rikay", "buscando": "Ashiykan…", "sin_ubicacion": "Manam tarirqantsu. Navegadorpa permisonta rikay (https).", "tu_ubicacion": "Maychaw kanqayki", "idioma": "Rimay", "seccion": "Sección", "minima": "Alalay", "altura_m": "Altura (m)", "estado_col": "Estado", "mapa_voz": "Mapaqa rikaylapaqmi. Datokunata liyipaq Municipio nishqanman yaykuy.", "posicion": "Mana hutiyuq", "pueblo": "Marka", "nevado": "Nevado", "laguna": "Laguna", "origen": "Qillqay", "cargando": "Shuyay…",
        "f_pronostico": "Pronóstico", "f_detalle": "3 km: Shadonw modelo, AIRE-ANDINO (PUCP) WRF datokunawan",
        "f_oficial": "SENAMHI willakuynin",
        "pie": "Perú hora. Qaha: 0 °C. Musyay: 4 °C-yaq.",
    },
}

DECISION = {
    "es": {
        "rojo": "Tapa tus cultivos y guarda a los animales tiernos antes de las {h}.",
        "ambar": "Ten mantas listas y cubre lo delicado antes de las {h}.",
        "verde": "No hace falta cubrir por helada.",
    },
    "qu": {
        "rojo": "{h} hora manaraq kaptin, chakraykita, wiwaykikunatapis taapay.",
        "ambar": "{h} hora manaraq kaptin, qataykikunata kamarikuy.",
        "verde": "Manam qahapaq tsapanaykitsu.",
    },
}

PLANTILLA = {
    "es": "{icono} {estado} en {lugar}, noche del {dia} de {mes_txt}: mínima de {tmin_c} °C hacia las {hora_tmin}. {decision}",
    "qu": "{icono} {estado}: {lugar}, {dia}/{mes} paqas. Alalay: {tmin_c} °C, {hora_tmin}. {decision}",
}
ICONO = {"verde": "🟢", "ambar": "🟡", "rojo": "🔴"}


def decision(r, idioma):
    return DECISION[idioma][r["nivel"]].format(h=r["hora_inicio_riesgo"] or r["hora_tmin"])


def plantilla(r, idioma):
    return PLANTILLA[idioma].format(**r, icono=ICONO[r["nivel"]], estado=T[idioma][r["nivel"]],
                                    mes_txt=MESES[r["mes"] - 1], decision=decision(r, idioma))


def fecha_noche(d, idioma="es"):
    return f"{d.day} de {MESES[d.month - 1]}" if idioma == "es" else f"{d.day}/{d.month}"
