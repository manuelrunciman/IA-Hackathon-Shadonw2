"""
shadonw · Vista municipalidad (T23): ranking de caseríos por provincia y boletín para difundir.

    filas = ranking(p, lugares, static, provincia="Huaraz")      # del más frío al menos frío
    texto = boletin_texto(filas, "Huaraz", p)                    # para WhatsApp / radio / perifoneo
    png   = boletin_imagen(filas, "Huaraz", p)                   # bytes PNG, se lee bien impreso en B/N
"""
import io
from urllib.parse import quote

from consulta import NIVELES, dia_dicho, hora_dicha, nivel, utc_a_lima
import servicio

ETIQUETA_BN = {"helada": "HELADA", "riesgo": "RIESGO", "sin_helada": "sin helada"}   # para impresión en B/N


def ranking(p, lugares, static, provincia=None, horas=24, ahora=None):
    """Lista de dicts (lugar, distrito, altitud, t_min, nivel, i_hora) ordenada del más frío al menos frío."""
    filas = []
    for x in lugares:
        if provincia and x["provincia"] != provincia:
            continue
        m = servicio.minimo_proximas(p, x["lat"], x["lon"], static, horas=horas, ahora=ahora)
        if m is None:
            continue
        i, t = m
        filas.append(dict(lugar=x["nombre"], distrito=x["distrito"], altitud_m=x["altitud_m"],
                          t_min=t, nivel=nivel(t), i_hora=i, cuando=f"{dia_dicho(p.times[i], ahora)} {hora_dicha(p.times[i])}",
                          cuando_corto=f"{dia_dicho(p.times[i], ahora)} · {utc_a_lima(p.times[i]):%H:%M}"))
    return sorted(filas, key=lambda f: f["t_min"])


def resumen_niveles(filas):
    return {k: sum(f["nivel"] == k for f in filas) for k in NIVELES}


def boletin_texto(filas, provincia, p):
    """Mensaje corto listo para reenviar."""
    n = resumen_niveles(filas)
    hoy = utc_a_lima(p.retrieved_at_utc)
    lineas = [f"❄️ *Pronóstico de frío · provincia de {provincia}*",
              f"Próximas 24 horas · emitido el {hoy:%d/%m} a las {hoy:%H:%M}", ""]
    if n["helada"] or n["riesgo"]:
        lineas.append(f"⚠️ {n['helada']} lugar(es) con helada y {n['riesgo']} con riesgo de helada.")
    else:
        lineas.append("✅ No se esperan heladas en estos lugares.")
    lineas.append("")
    for f in filas:
        lineas.append(f"{NIVELES[f['nivel']]['color']} {f['lugar']} ({f['altitud_m']} m): "
                      f"{f['t_min']:.0f} °C {f['cuando']}")
    lineas += ["", "Temperatura mínima del aire a 2 m, cuadros de 3 km. Fuente: modelo shadonw (GFS + IA)."]
    return "\n".join(lineas)


def enlace_whatsapp(texto):
    return "https://wa.me/?text=" + quote(texto)


def boletin_imagen(filas, provincia, p, max_filas=14):
    """PNG del boletín: colores para la pantalla y etiquetas en texto para imprimir en blanco y negro."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    filas = filas[:max_filas]
    alto = 2.6 + 0.48 * len(filas)
    fig = plt.figure(figsize=(7, alto), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, alto); ax.axis("off")
    colores = {"helada": "#d62728", "riesgo": "#ff7f0e", "sin_helada": "#2ca02c"}
    hoy = utc_a_lima(p.retrieved_at_utc)
    y = alto - 0.6
    ax.text(0.4, y, f"Pronóstico de frío · {provincia}", fontsize=17, weight="bold", va="center")
    y -= 0.5
    ax.text(0.4, y, f"Lo más frío en las próximas 24 horas · emitido el {hoy:%d/%m/%Y %H:%M} (hora de Lima)",
            fontsize=9, va="center", color="#444")
    y -= 0.7
    for f in filas:
        ax.plot(0.6, y, "o", ms=15, color=colores[f["nivel"]])
        ax.text(1.05, y, f"{f['lugar']}", fontsize=12, weight="bold", va="center")
        ax.text(4.1, y, f"{f['altitud_m']} m", fontsize=9, va="center", color="#555")
        ax.text(5.2, y, f"{f['t_min']:.0f} °C", fontsize=13, weight="bold", va="center")
        ax.text(6.5, y, ETIQUETA_BN[f["nivel"]], fontsize=9, weight="bold", va="center")
        ax.text(7.75, y, f["cuando_corto"], fontsize=9, va="center", color="#333")
        y -= 0.48
    for x0, k, txt in ((0.4, "helada", "HELADA ≤ 0 °C"), (2.7, "riesgo", "RIESGO 0–3 °C (puede helar el pasto)"),
                       (7.0, "sin_helada", "sin helada > 3 °C")):
        ax.plot(x0 + 0.1, 0.55, "o", ms=8, color=colores[k])
        ax.text(x0 + 0.3, 0.55, txt, fontsize=8, va="center")
    ax.text(0.4, 0.22, "Temperatura del aire a 2 m en cuadros de 3 km · modelo shadonw (GFS + IA) · Hackathon IA PUCP 2026",
            fontsize=7, va="center", color="#666")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return buf.getvalue()
