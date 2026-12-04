"""Textos en castellano y runasimi (quechua de Áncash).

IMPORTANTE: el quechua es un BORRADOR. Debe revisarlo una persona quechuahablante de Áncash.
"""
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]

T = {
    "es": {
        "titulo": "Qasa Alerta", "lema": "¿Heladas esta noche en el Callejón de Huaylas?",
        "pestanas": ["Mi lugar", "Mapa", "Comparar", "Municipio"],
        "lugar": "Elige tu lugar", "noche": "Noche", "variable": "Qué ver", "escala": "Resolución",
        "verde": "Sin helada", "ambar": "Cuidado", "rojo": "Helada",
        "tmin": "Mínima", "hora": "Hora más fría", "humedad": "Humedad", "viento": "Viento máx.",
        "altitud": "Altitud de la celda", "detalle": "Hora por hora", "temp": "Temperatura (°C)",
        "aviso": "Aviso para compartir", "usar_ia": "Redactar con IA", "generar": "Generar aviso",
        "whatsapp": "Enviar por WhatsApp", "descargar": "Descargar", "toca": "Toca el mapa para ver un punto.",
        "boletin": "Boletín de heladas", "provincia": "Provincia", "todas": "Todas",
        "fuera": "Ese punto está fuera de la zona del modelo.", "nota": "Es un pronóstico automático, puede fallar.",
        "demo": "Modo demo: noche fría pasada", "demo_aviso": "DEMO: noche pasada. No es un aviso vigente.",
        "respaldo": "Open-Meteo no respondió. Se usa la última descarga, de hace {h:.0f} h.",
        "col_lugar": "Lugar", "col_hora": "Hora", "modelo": "Modelo 3 km", "gfs": "GFS 27 km",
        "tmin_var": "Temperatura mínima (°C)", "hum_var": "Humedad máxima (%)", "viento_var": "Viento máximo (km/h)",
        "ab": "Consulta A frente a consulta B: dos lugares o dos noches.",
        "mas_frio": "Más frío: {x} ({lugar}), por {d} °C.", "igual": "A y B tienen la misma mínima.",
        "cerca": "cerca de", "origen": "Origen", "fuente": "Fuente",
        "pie": "Hora de Perú. Semáforo con la temperatura a 2 m: rojo hasta 0 °C, ámbar hasta 4 °C.",
    },
    "qu": {
        "titulo": "Qasa Alerta", "lema": "¿Kanan paqas qasa kanqaku?",
        "pestanas": ["Markaa", "Mapa", "Tinkuchiy", "Municipio"],
        "lugar": "Markaykita akray", "noche": "Paqas", "variable": "Imata rikay", "escala": "Mapa",
        "verde": "Mana qasa", "ambar": "Cuidakuy", "rojo": "Qasa",
        "tmin": "Alalaq", "hora": "Alalaq hora", "humedad": "Uqu kay", "viento": "Wayra",
        "altitud": "Altitud", "detalle": "Hora hora", "temp": "Alalay (°C)",
        "aviso": "Willakuy", "usar_ia": "IA-wan qillqay", "generar": "Willakuyta ruray",
        "whatsapp": "WhatsApp-pa apachiy", "descargar": "Apakuy", "toca": "Mapata yatay.",
        "boletin": "Qasa willakuy", "provincia": "Provincia", "todas": "Llapan",
        "fuera": "Tsay mapapa hawanchawmi.", "nota": "Pantanmanmi.",
        "demo": "Demo: pasashqa alalaq paqas", "demo_aviso": "DEMO: pasashqa paqasmi. Manam kanan willakuytsu.",
        "respaldo": "Open-Meteo manam rimarirqantsu. {h:.0f} hora ñawpa datom.",
        "col_lugar": "Marka", "col_hora": "Hora", "modelo": "Modelo 3 km", "gfs": "GFS 27 km",
        "tmin_var": "Alalay (°C)", "hum_var": "Uqu kay (%)", "viento_var": "Wayra (km/h)",
        "ab": "A y B: ishkay marka o ishkay paqas.",
        "mas_frio": "Masta alalaq: {x} ({lugar}), {d} °C.", "igual": "A y B iwallam.",
        "cerca": "kay marka amanu:", "origen": "Maypita", "fuente": "Maypita",
        "pie": "Perú hora. 2 m temperatura: puka 0 °C-yaq, qarwa 4 °C-yaq.",
    },
}

DECISION = {
    "es": {
        "rojo": "Protege hoy: tapa almácigos y cultivos y guarda a los animales tiernos antes de las {h}.",
        "ambar": "Prepárate: ten mantas listas y cubre los cultivos delicados antes de las {h}.",
        "verde": "No necesitas cubrir por helada esta noche.",
    },
    "qu": {
        "rojo": "{h} manaraq captin, murukunata tsapay, uywakunata wasiman qatiy.",
        "ambar": "{h} manaraq captin, qataykunata kamarikuy.",
        "verde": "Kanan paqas manam tsapanaykitsu.",
    },
}

PLANTILLA = {
    "es": "{icono} {estado} en {lugar}, noche del {dia} de {mes_txt}: mínima de {tmin_c} °C hacia las {hora_tmin}. {decision}",
    "qu": "{icono} {estado}: {lugar}, {dia}/{mes} paqas. Alalaq: {tmin_c} °C, {hora_tmin}. {decision}",
}
ICONO = {"verde": "🟢", "ambar": "🟡", "rojo": "🔴"}


def decision(r, idioma):
    return DECISION[idioma][r["nivel"]].format(h=r["hora_inicio_riesgo"] or r["hora_tmin"])


def plantilla(r, idioma):
    return PLANTILLA[idioma].format(**r, icono=ICONO[r["nivel"]], estado=T[idioma][r["nivel"]],
                                    mes_txt=MESES[r["mes"] - 1], decision=decision(r, idioma))


def fecha_noche(d, idioma="es"):
    return f"{d.day} de {MESES[d.month - 1]}" if idioma == "es" else f"{d.day}/{d.month}"
