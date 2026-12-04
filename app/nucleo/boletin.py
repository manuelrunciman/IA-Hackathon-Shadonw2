"""Boletín de la municipalidad: texto para compartir e imagen PNG."""
import io

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

from . import textos

COLOR = {"verde": "#2E7D4F", "ambar": "#E0A100", "rojo": "#B5362B"}
ORDEN = {"rojo": 0, "ambar": 1, "verde": 2}


def ordenar(filas):
    return sorted(filas, key=lambda r: (ORDEN[r["nivel"]], r["tmin_c"]))


def texto(filas, noche, idioma, demo=False):
    t = textos.T[idioma]
    lineas = [f"*{t['boletin']} · {textos.fecha_noche(noche, idioma)}*"]
    if demo:
        lineas.append("⚠️ " + t["demo_aviso"])
    for r in ordenar(filas):
        lineas.append(f"{textos.ICONO[r['nivel']]} {r['lugar']}: {r['tmin_c']} °C ({r['hora_tmin']}) {t[r['nivel']]}")
    lineas.append(t["nota"])
    return "\n".join(lineas)


def imagen(filas, noche, idioma, demo=False):
    t, filas = textos.T[idioma], ordenar(filas)
    alto = 1.8 + 0.55 * len(filas)
    fig = Figure(figsize=(6, alto), dpi=180, facecolor="#FBF7EF")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 6)
    ax.set_ylim(alto, 0)
    ax.axis("off")
    ax.text(0.3, 0.45, t["boletin"], fontsize=17, weight="bold", color="#1E2A47")
    ax.text(0.3, 0.85, textos.fecha_noche(noche, idioma) + (f"  ·  {t['demo']}" if demo else ""),
            fontsize=11, color="#7A4B32")
    for n, r in enumerate(filas):
        y = 1.35 + 0.55 * n
        ax.add_patch(matplotlib.patches.Rectangle((0.3, y - 0.22), 0.16, 0.42, color=COLOR[r["nivel"]]))
        ax.text(0.65, y, r["lugar"], fontsize=12, va="center")
        ax.text(3.5, y, f"{r['tmin_c']} °C", fontsize=12, va="center", ha="right", weight="bold")
        ax.text(3.8, y, t[r["nivel"]], fontsize=11, va="center")
    ax.text(0.3, alto - 0.2, t["nota"], fontsize=8, color="#666666")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    return buf.getvalue()
