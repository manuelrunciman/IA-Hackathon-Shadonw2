"""Las dos grillas lado a lado (Municipio / Mallas espaciales), en SVG e imagen. Solo dibuja."""
import base64
import io

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.image import imsave

_RAMPA = LinearSegmentedColormap.from_list("frio", ["#2457D6", "#6A72A0", "#E6A24A"])


def pareja(grueso, fino, celda_g, celda_f, t):
    """grueso (17,13) con fila 0 = norte; fino (70,35) con fila 0 = sur; temperaturas en °C."""
    lo = float(min(grueso.min(), fino.min()))
    hi = float(max(grueso.max(), fino.max(), lo + 1))
    color = lambda v: _RAMPA((v - lo) / (hi - lo))
    rects = "".join(
        f'<rect x="{j * 10}" y="{i * 10}" width="9" height="9" fill="rgb({",".join(str(int(c * 255)) for c in color(grueso[i, j])[:3])})"/>'
        for i in range(17) for j in range(13))
    gi, gj = celda_g
    rects += f'<rect x="{gj * 10 - 1}" y="{gi * 10 - 1}" width="11" height="11" fill="none" stroke="#fff" stroke-width="2"/>'
    buf = io.BytesIO()
    imsave(buf, color(np.flipud(fino)), format="png")          # se voltea para dejar el norte arriba
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    i, j = celda_f
    derecha = (f'<image href="{url}" x="0" y="0" width="130" height="170" preserveAspectRatio="none" style="image-rendering:pixelated"/>'
               f'<circle cx="{(j + .5) * 130 / 35:.1f}" cy="{(69 - i + .5) * 170 / 70:.1f}" r="5" fill="none" stroke="#fff" stroke-width="2"/>')
    figura = lambda titulo, cuerpo: (f'<figure><figcaption>{titulo}</figcaption><svg viewBox="-2 -2 134 174" role="img" '
                                     f'aria-label="{titulo}">{cuerpo}</svg></figure>')
    return (f'<div class="malla">{figura(t["malla_g"], rects)}{figura(t["malla_f"], derecha)}</div>'
            f'<p class="nota-cifras">{t["malla_escala"].format(a=f"{lo:.1f}", b=f"{hi:.1f}")}</p>')


def ficha(f, t):
    """Ficha del modelo (models/ficha_modelo.json) con las 4 etapas, las cifras y lo que predice. Solo dibuja."""
    pasos = "".join(f'<li><span class="n">{k}</span><b>{a}</b><span>{b}</span></li>' for k, (a, b) in enumerate(t["mod_pasos"], 1))
    cifras = [(t["mod_c_entrada"], t["mod_v_entrada"].format(n=len(f["horas_entrada"]))), (t["mod_c_salida"], t["mod_v_salida"]),
              (t["mod_c_res"], t["mod_v_res"]), (t["mod_c_redes"], str(f["redes"])),
              (t["mod_c_param"], f'{f["parametros_por_red"] / 1e6:.2f} M'), (t["mod_c_bloques"], t["mod_v_bloques"].format(n=f["bloques"], w=f["ancho"]))]
    if f.get("metrica"):
        cifras.append((t["mod_c_metrica"], str(f["metrica"])))
    cuadros = "".join(f"<div><span>{a}</span><b>{b}</b></div>" for a, b in cifras)
    filas = "".join(f"<tr><th scope='row'>{a}</th><td class='u'>{u}</td><td>{c}</td></tr>" for a, u, c in t["mod_vars"])
    return (f'<ol class="ficha-pasos">{pasos}</ol>'
            f'<div class="titulo-noche" role="heading" aria-level="3">{t["mod_cifras_titulo"]}</div><div class="ficha-cifras">{cuadros}</div>'
            f'<div class="titulo-noche" role="heading" aria-level="3">{t["mod_vars_titulo"]}</div>'
            f'<table class="vars"><tbody>{filas}</tbody></table>'
            f'<div class="ficha-limites"><b>{t["mod_limites_titulo"]}.</b> {t["mod_limites"]}</div>')
