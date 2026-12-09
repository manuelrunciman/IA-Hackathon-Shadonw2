"""Boletín de la municipalidad: texto para compartir, imagen PNG, página ligera y tabla CSV."""
import csv
import io
import textwrap
from html import escape

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

from . import estilo, textos

COLOR = {"verde": "#7CB9A4", "ambar": "#EBC46A", "rojo": "#CF7187"}
ORDEN = {"rojo": 0, "ambar": 1, "verde": 2}


def ordenar(filas):
    return sorted(filas, key=lambda r: (ORDEN[r["nivel"]], r["tmin_c"]))


def texto(filas, noche, idioma, demo=False):
    """Mensaje para los ciudadanos: quiénes tienen riesgo, desde cuándo y qué hacer."""
    t = textos.T[idioma]
    lineas = [f"*{t['boletin']} · {textos.fecha_noche(noche, idioma)}*"]
    if demo:
        lineas.append("⚠️ " + t["demo_aviso"])
    con_riesgo = estilo.prioridad(filas)
    for nivel in ("rojo", "ambar"):
        grupo = [r for r in con_riesgo if r["nivel"] == nivel]
        if not grupo:
            continue
        lineas.append(f"\n{textos.ICONO[nivel]} *{t[nivel]}*")
        lineas += [f"• {r['lugar']}: {r['tmin_c']} °C, {t['desde_corto'].format(h=r['hora_inicio_riesgo'])}" for r in grupo]
        # la hora más temprana del grupo, para que nadie reciba el consejo tarde
        h = min((r["hora_inicio_riesgo"] for r in grupo), key=estilo.orden_hora)
        lineas.append("👉 " + textos.DECISION[idioma][nivel].format(h=h))
    sin = [r["lugar"] for r in ordenar(filas) if r["nivel"] == "verde"]
    if sin:
        lineas.append(f"\n{textos.ICONO['verde']} {t['verde']}: {', '.join(sin)}.")
    lineas.append("\n" + t["no_oficial"])
    lineas.append(f"{t['f_pronostico']}: Open-Meteo.com (GFS).")
    return "\n".join(lineas)


def tabla_csv(filas, noche, idioma, demo=False):
    """CSV para informes y registros. Cada fila lleva fuente y advertencia, por si se copia suelta."""
    t = textos.T[idioma]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["noche", "pueblo", "provincia", "altitud_m", "estado", "minima_c", "hora_minima",
                "inicio_riesgo", "humedad_pct", "viento_max_kmh", "datos", "fuente", "advertencia"])
    for r in ordenar(filas):
        w.writerow([noche.isoformat(), r["lugar"], r["provincia"], r["altitud_m"], t[r["nivel"]], r["tmin_c"],
                    r["hora_tmin"], r["hora_inicio_riesgo"] or "", r["humedad_pct"], r["viento_max_kmh"],
                    "demo" if demo else "pronostico", "Open-Meteo.com (GFS), modelo Shadonw", t["no_oficial"]])
    return buf.getvalue().encode("utf-8-sig")  # con BOM, para que Excel lea bien las tildes


def pagina_ligera(filas, noche, idioma, demo=False):
    """Boletín en un solo HTML de pocos KB, sin JavaScript ni descargas: abre en cualquier celular."""
    t = textos.T[idioma]
    tarjetas = "".join(
        f'<details class="{r["nivel"]}"><summary><b>{escape(r["lugar"])}</b> <span>{r["tmin_c"]} °C</span>'
        f'<small>{t[r["nivel"]]}, {r["hora_tmin"]}</small></summary><p>{escape(textos.decision(r, idioma))}</p></details>'
        for r in ordenar(filas))
    aviso_demo = f'<p><b>{t["demo_aviso"]}</b></p>' if demo else ""
    return (
        f'<!doctype html><html lang="{"es" if idioma == "es" else "qu"}"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>Shadonw</title><style>'
        "body{font-family:sans-serif;margin:0 auto;max-width:480px;padding:12px;background:#eef5f9;color:#2b4250}"
        "details{border-radius:12px;padding:10px;margin:8px 0;border-left:10px solid}"
        ".verde{background:#e2f2ec;border-color:#7cb9a4}.ambar{background:#fcefc9;border-color:#ebc46a}"
        ".rojo{background:#f6dbe2;border-color:#cf7187}summary span{float:right;font-weight:700}"
        "small{display:block}</style>"
        f'<h1>Shadonw</h1><p>{t["boletin"]}, {textos.fecha_noche(noche, idioma)}</p>{aviso_demo}{tarjetas}'
        f'<p><b>{t["no_oficial"]}</b></p><p><small>{t["f_pronostico"]}: Open-Meteo.com (GFS). {t["pie"]}</small></p></html>')


def imagen(filas, noche, idioma, demo=False):
    t, filas = textos.T[idioma], ordenar(filas)
    alto = 2.2 + 0.55 * len(filas)
    fig = Figure(figsize=(6, alto), dpi=120, facecolor="#EEF5F9")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 6)
    ax.set_ylim(alto, 0)
    ax.axis("off")
    ax.text(0.3, 0.45, f"Shadonw: {t['boletin']}", fontsize=15, weight="bold", color="#2B4250")
    ax.text(0.3, 0.85, textos.fecha_noche(noche, idioma) + (f"  ·  {t['demo_aviso']}" if demo else ""),
            fontsize=11, color="#4A5A75")
    for n, r in enumerate(filas):
        y = 1.35 + 0.55 * n
        ax.add_patch(matplotlib.patches.Rectangle((0.3, y - 0.22), 0.16, 0.42, color=COLOR[r["nivel"]]))
        ax.text(0.65, y, r["lugar"], fontsize=12, va="center")
        ax.text(3.5, y, f"{r['tmin_c']} °C", fontsize=12, va="center", ha="right", weight="bold")
        ax.text(3.8, y, t[r["nivel"]], fontsize=11, va="center")
    ax.text(0.3, alto - 0.5, textwrap.fill(t["no_oficial"], 62), fontsize=9, weight="bold", color="#2B4250", va="center")
    ax.text(0.3, alto - 0.14, f"{t['f_pronostico']}: Open-Meteo.com (GFS)", fontsize=8, color="#666666")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    return buf.getvalue()
