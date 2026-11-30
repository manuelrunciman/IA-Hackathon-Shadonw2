"""
shadonw · Redacción de avisos (T24): castellano y quechua (Runasimi) con respaldo local.

Reglas obligatorias:
1. El LLM SOLO REDACTA. Todos los números, lugares y horas salen del JSON.
2. Si no hay clave (LLM_API_KEY en .env), la API falla o tarda > 8 s, se usa plantilla fija.
3. Validación estricta: todo número en el aviso del LLM debe existir en los datos JSON;
   si aparece cualquier número inventado o alterado, se descarta y se usa la plantilla.
4. Tono respetuoso ("usted"), frases cortas, consejo práctico y prudente; sin consejos
   médicos ni promesas de exactitud.
5. Las plantillas en Runasimi (quechua ancashino) están marcadas como PENDIENTE DE REVISIÓN (T25).
"""
import json
import os
import re
import time
from pathlib import Path

import requests

from config import DECIMALES, RAIZ
from consulta import nivel
import textos

TIMEOUT_LLM_S = 8.0
GEMINI_MODEL = os.environ.get("SHADONW_GEMINI_MODEL", "gemini-2.0-flash")
CLAUDE_MODEL = os.environ.get("SHADONW_CLAUDE_MODEL", "claude-3-5-haiku-latest")

_NUM_RE = re.compile(r"(?<![0-9A-Za-z])[-−]\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?")


def _leer_env(ruta_env=None):
    """Lee pares CLAVE=VALOR de .env sin depender de paquetes externos."""
    ruta = Path(ruta_env) if ruta_env else (RAIZ / ".env")
    valores = {}
    if not ruta.exists():
        return valores
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        s = linea.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        valores[k.strip()] = v.strip().strip('"').strip("'")
    return valores


def obtener_config_llm(ruta_env=None):
    """Devuelve (api_key, proveedor) leyendo primero os.environ y luego .env."""
    env_file = _leer_env(ruta_env)
    api_key = (os.environ.get("LLM_API_KEY") or env_file.get("LLM_API_KEY") or "").strip()
    proveedor = (os.environ.get("LLM_PROVIDER") or env_file.get("LLM_PROVIDER") or "").strip().lower()
    if not proveedor and api_key:
        proveedor = "claude" if api_key.startswith("sk-ant-") else "gemini"
    return api_key, proveedor


def extraer_numeros(texto):
    """Extrae todos los números de un texto como floats normalizados."""
    out = []
    for m in _NUM_RE.findall(str(texto)):
        norm = m.replace("−", "-").replace(",", ".")
        try:
            out.append(float(norm))
        except ValueError:
            continue
    return out


def _numeros_en_estructura(obj, acc):
    """Recolecta recursivamente todos los números (numéricos o dentro de strings) de un JSON."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        acc.add(float(obj))
    elif isinstance(obj, str):
        for n in extraer_numeros(obj):
            acc.add(n)
    elif isinstance(obj, dict):
        for v in obj.values():
            _numeros_en_estructura(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numeros_en_estructura(v, acc)


def numeros_permitidos(datos_json):
    """Conjunto de números (float) autorizados a partir del JSON de entrada."""
    acc = set()
    _numeros_en_estructura(datos_json, acc)
    return acc


def validar_numeros(texto_aviso, datos_json):
    """
    Comprueba que CADA número presente en `texto_aviso` exista en `datos_json`.
    Devuelve False si el aviso está vacío o contiene algún número inventado/alterado.
    """
    if not texto_aviso or not str(texto_aviso).strip():
        return False
    permitidos = numeros_permitidos(datos_json)
    encontrados = extraer_numeros(texto_aviso)
    for num in encontrados:
        if not any(abs(num - p) < 1e-6 for p in permitidos):
            return False
    return True


def _es_ranking(resp):
    """True si `resp` corresponde a filas de boletin.ranking (lista o dict con 'filas')."""
    if isinstance(resp, list):
        return True
    return isinstance(resp, dict) and "filas" in resp and "points" not in resp


def preparar_datos(resp, usuario="ganadero", idioma="es"):
    """
    Construye el diccionario JSON limpio (hora de Lima y °C) que recibe el LLM y valida los números.
    """
    if _es_ranking(resp):
        provincia = resp.get("provincia") if isinstance(resp, dict) else None
        filas = resp["filas"] if isinstance(resp, dict) else resp
        resumen_niv = {"helada": 0, "riesgo": 0, "sin_helada": 0}
        lugares = []
        for f in filas:
            nv = f.get("nivel") or nivel(f.get("t_min"))
            if nv in resumen_niv:
                resumen_niv[nv] += 1
            lugares.append({
                "lugar": f.get("lugar"),
                "distrito": f.get("distrito"),
                "altitud_m": f.get("altitud_m"),
                "t_min_c": f.get("t_min"),
                "nivel": nv,
                "cuando": f.get("cuando"),
            })
        datos = {
            "tipo": "ranking_municipalidad",
            "usuario": usuario,
            "idioma": idioma,
            "ventana_horas": 24,
            "resumen_niveles": resumen_niv,
            "lugares": lugares[:8],
        }
        if provincia:
            datos["provincia"] = provincia
        return datos

    # Contrato JSON de consulta.comparar
    t_utc = resp.get("valid_time_utc")
    puntos = []
    for p in resp.get("points", []):
        t_c = p.get("temperature_c")
        nv = p.get("level") if p.get("level") is not None else nivel(t_c)
        puntos.append({
            "etiqueta": p.get("label"),
            "nombre": p.get("name") or p.get("label"),
            "estado": p.get("status"),
            "temperatura_c": t_c,
            "nivel": nv,
        })

    datos = {
        "tipo": "comparacion_dos_lugares",
        "usuario": usuario,
        "idioma": idioma,
        "resolucion_km": resp.get("resolution_km"),
        "dia_dicho": textos.texto_dia(t_utc, idioma=idioma) if t_utc else None,
        "hora_dicha": textos.texto_hora(t_utc, idioma=idioma) if t_utc else None,
        "puntos": puntos,
    }
    if len(puntos) >= 2 and puntos[0]["estado"] == "ok" and puntos[1]["estado"] == "ok":
        cells = [p.get("cell") for p in resp.get("points", [])[:2]]
        datos["misma_celda"] = cells[0] is not None and cells[0] == cells[1]
        datos["diferencia_c"] = round(abs(puntos[0]["temperatura_c"] - puntos[1]["temperatura_c"]), DECIMALES)
    return datos


def _consejo_prudente(cod_nivel, usuario, idioma):
    """Consejo práctico, respetuoso y prudente (sin recomendaciones médicas ni promesas de exactitud)."""
    if idioma == "qu":
        # PENDIENTE DE REVISIÓN (T25 · validar con hablante nativo)
        if usuario == "municipalidad":
            if cod_nivel == "helada":
                return "Llaqtakunaman utqaylla willaykuy, uywakunata chakrakunatapis allinta qatanankupaq."
            if cod_nivel == "riesgo":
                return "Qasa kanman; llaqtakunaman willaykuy paqarin qawaykunankupaq."
            return "Kananqa mana qasa suyanchu, ichaqa chiri qawayllata qatipay."
        if cod_nivel == "helada":
            return "Uywakunapa wawanata allinta qataykuy, chakratapis amachaykuy."
        if cod_nivel == "riesgo":
            return "Paqarin qasa kanman; pastuta, chakratapis tutapay qawaykuy."
        return "Mana qasa suyanchu, ichaqa chiri qawayllata qatipay."

    if usuario == "municipalidad":
        if cod_nivel == "helada":
            return "Se sugiere avisar con tiempo a las familias para abrigar a las crías y proteger cultivos."
        if cod_nivel == "riesgo":
            return "Se sugiere alertar a los caseríos altos para revisar el pasto y los cultivos temprano."
        return "No se esperan heladas en estos puntos; mantenga el seguimiento habitual."
    if cod_nivel == "helada":
        return "Por precaución, abrigue a las crías y proteja sus cultivos esta noche."
    if cod_nivel == "riesgo":
        return "Por precaución, revise el pasto temprano y proteja lo más sensible al frío."
    return "No se espera helada; igual revise el clima si va a zonas más altas."


def aviso_plantilla(resp, usuario="ganadero", idioma="es"):
    """
    Plantilla fija de respaldo (sin LLM) para castellano ('es') y Runasimi ('qu').
    Todos los números y lugares salen estrictamente de `resp`.
    """
    lang = "qu" if idioma == "qu" else "es"
    usr = "municipalidad" if usuario == "municipalidad" else "ganadero"
    datos = preparar_datos(resp, usuario=usr, idioma=lang)

    if datos["tipo"] == "ranking_municipalidad":
        return _plantilla_ranking(datos, usr, lang)
    return _plantilla_comparacion(datos, usr, lang)


def _plantilla_comparacion(datos, usuario, idioma):
    pts = datos["puntos"]
    hora_txt = datos.get("hora_dicha") or datos.get("hora_lima") or ""
    res_km = datos.get("resolucion_km")

    if len(pts) < 2:
        if idioma == "qu":
            return "Mana lliw willakuy kanchu ishkay sitiuta rikapaypaq."  # PENDIENTE DE REVISIÓN
        return "No hay datos completos para comparar los dos lugares."

    a, b = pts[0], pts[1]
    for p in (a, b):
        if p["estado"] == "outside":
            if idioma == "qu":
                return f"{p['nombre']}qa mana kay kitichawchu; mana rikapayta atinchu."  # PENDIENTE DE REVISIÓN
            return f"Estimado usuario: {p['nombre']} está fuera de la zona del pronóstico y no se puede comparar."
        if p["estado"] == "missing":
            if idioma == "qu":
                return f"{p['nombre']}paqqa mana willakuy kanchu kay hurachaw."  # PENDIENTE DE REVISIÓN
            return f"Estimado usuario: no hay dato disponible para {p['nombre']} a esta hora."

    ta, tb = a["temperatura_c"], b["temperatura_c"]
    frio, otro = (a, b) if ta <= tb else (b, a)
    nv_peor = frio["nivel"]
    diff = datos.get("diferencia_c", 0.0)
    et_frio = textos.etiqueta_nivel(nv_peor, idioma)
    consejo = _consejo_prudente(nv_peor, usuario, idioma)

    if idioma == "qu":
        # PENDIENTE DE REVISIÓN (T25)
        saludo = "Munisipyu willakuy:" if usuario == "municipalidad" else "Allillanchu:"
        if datos.get("misma_celda"):
            linea_comp = f"{a['nombre']} wan {b['nombre']} huk {res_km} km kitillachaw ({ta:.1f} °C)."
        elif diff == 0:
            linea_comp = f"{a['nombre']} wan {b['nombre']} kikillan chiri kanqa ({ta:.1f} °C)."
        else:
            linea_comp = (
                f"{frio['nombre']}qa ({frio['temperatura_c']:.1f} °C) "
                f"{otro['nombre']} nisqanmanta ({otro['temperatura_c']:.1f} °C) {diff:.1f} °C aswan chiri kanqa."
            )
        partes = [
            f"{saludo} {hora_txt} (Lima).",
            f"{et_frio['color']} {et_frio['mayus']}. {linea_comp}",
            consejo,
            "Kayqa qaway willakuyllami.",
        ]
        return " ".join(p.strip() for p in partes if p.strip())

    saludo = "Aviso para difusión municipal:" if usuario == "municipalidad" else "Aviso para usted:"
    if datos.get("misma_celda"):
        linea_comp = (
            f"{a['nombre']} y {b['nombre']} están en la misma zona de {res_km} km "
            f"con {ta:.1f} °C."
        )
    elif diff == 0:
        linea_comp = f"{a['nombre']} y {b['nombre']} tendrían la misma temperatura ({ta:.1f} °C)."
    else:
        linea_comp = (
            f"{frio['nombre']} ({frio['temperatura_c']:.1f} °C) estaría {diff:.1f} °C más frío "
            f"que {otro['nombre']} ({otro['temperatura_c']:.1f} °C)."
        )
    momento = f"Para {hora_txt} (hora de Lima)" if hora_txt else "En el horario elegido"
    nota = f"Es un pronóstico orientativo en cuadros de {res_km} km." if res_km else "Es un pronóstico orientativo."
    return f"{saludo} {momento}: {et_frio['color']} {et_frio['mayus']}. {linea_comp} {consejo} {nota}"


def _plantilla_ranking(datos, usuario, idioma):
    lugares = datos["lugares"]
    res_niv = datos["resumen_niveles"]
    prov = datos.get("provincia")

    if not lugares:
        if idioma == "qu":
            return "Kay pruwinsyachawqa mana willakuy kanchu."  # PENDIENTE DE REVISIÓN
        return "No hay lugares con datos disponibles para generar el aviso."

    peor = lugares[0]
    nv_peor = peor["nivel"]
    consejo = _consejo_prudente(nv_peor, usuario, idioma)
    top = lugares[:3]

    if idioma == "qu":
        # PENDIENTE DE REVISIÓN (T25)
        cab = f"Munisipyu willakuy ({prov}):" if prov else "Munisipyu willakuy:"
        resumen = f"{res_niv['helada']} qasa, {res_niv['riesgo']} qasa kanman, {res_niv['sin_helada']} mana qasachu."
        lista = "; ".join(f"{x['lugar']} ({x['t_min_c']:.1f} °C)" for x in top)
        return f"{cab} Aswan chiri 24 hurachaw: {resumen} Aswan chiri llaqtakuna: {lista}. {consejo} Kayqa qaway willakuyllami."

    cab = f"Aviso municipal para {prov} (próximas 24 horas):" if prov else "Aviso de frío (próximas 24 horas):"
    resumen = (
        f"Se estiman {res_niv['helada']} lugar(es) con helada y "
        f"{res_niv['riesgo']} con riesgo de helada."
    )
    lista = "; ".join(
        f"{x['lugar']} con {x['t_min_c']:.1f} °C ({x['cuando']})"
        for x in top
    )
    return f"{cab} {resumen} Puntos más fríos: {lista}. {consejo} Es un pronóstico orientativo."


def _armar_prompt(datos, usuario, idioma):
    idioma_txt = (
        "quechua ancashino (Runasimi) sencillo y respetuoso"
        if idioma == "qu"
        else "castellano sencillo del Perú, tratando al lector de 'usted'"
    )
    rol_txt = (
        "un boletín breve para que una municipalidad lo difunda por WhatsApp o radio"
        if usuario == "municipalidad"
        else "un aviso breve para un ganadero o agricultor en su celular"
    )
    return (
        f"Redacta {rol_txt} en {idioma_txt}.\n"
        "REGLAS ESTRICTAS:\n"
        "1. SOLO redacta a partir del JSON. NO inventes, NO cambies ni agregues ningún número, lugar ni hora.\n"
        "2. Usa frases cortas (máximo 4 líneas), tono respetuoso ('usted') y un consejo práctico y prudente "
        "(por ejemplo: abrigar a las crías, revisar el pasto temprano, proteger cultivos).\n"
        "3. NO des recomendaciones médicas ni prometas exactitud (aclara que es un pronóstico orientativo).\n"
        "4. Devuelve SOLO el texto del aviso, sin comillas ni encabezados extra.\n\n"
        f"DATOS JSON:\n{json.dumps(datos, ensure_ascii=False)}"
    )


def _llamar_gemini(prompt, api_key, timeout_s=TIMEOUT_LLM_S):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    r = requests.post(
        url,
        params={"key": api_key},
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 260},
        },
        timeout=timeout_s,
    )
    r.raise_for_status()
    data = r.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def _llamar_claude(prompt, api_key, timeout_s=TIMEOUT_LLM_S):
    url = "https://api.anthropic.com/v1/messages"
    r = requests.post(
        url,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": CLAUDE_MODEL,
            "max_tokens": 260,
            "temperature": 0.2,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=timeout_s,
    )
    r.raise_for_status()
    data = r.json()
    return data["content"][0]["text"].strip()


def aviso(
    resp,
    usuario="ganadero",
    idioma="es",
    *,
    api_key=None,
    proveedor=None,
    timeout_s=TIMEOUT_LLM_S,
    llamador=None,
    ruta_env=None,
):
    """
    Redacta un aviso breve para `usuario` ('ganadero' | 'municipalidad') en `idioma` ('es' | 'qu').

    Si hay clave LLM_API_KEY (o un `llamador` simulado en pruebas), el LLM redacta SOLO con los
    datos del JSON y se valida que cada número exista en el JSON. Si falta clave, la API falla,
    tarda más de `timeout_s` (8 s) o la validación falla, devuelve la plantilla fija de respaldo.
    """
    lang = "qu" if idioma == "qu" else "es"
    usr = "municipalidad" if usuario == "municipalidad" else "ganadero"
    datos = preparar_datos(resp, usuario=usr, idioma=lang)
    plantilla = aviso_plantilla(resp, usuario=usr, idioma=lang)

    if llamador is None:
        env_key, env_prov = obtener_config_llm(ruta_env=ruta_env)
        clave = api_key if api_key is not None else env_key
        prov = (proveedor or env_prov or "").lower()
        if not clave:
            return plantilla
    else:
        clave = api_key or "mock"
        prov = (proveedor or "gemini").lower()

    prompt = _armar_prompt(datos, usr, lang)
    t0 = time.monotonic()
    try:
        if llamador is not None:
            texto_llm = llamador(prompt, timeout_s)
        elif prov == "claude":
            texto_llm = _llamar_claude(prompt, clave, timeout_s=timeout_s)
        else:
            texto_llm = _llamar_gemini(prompt, clave, timeout_s=timeout_s)
    except Exception:
        return plantilla

    if time.monotonic() - t0 > timeout_s:
        return plantilla
    if not validar_numeros(texto_llm, datos):
        return plantilla
    return str(texto_llm).strip()
