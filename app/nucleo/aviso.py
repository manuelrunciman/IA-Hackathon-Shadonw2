"""Aviso con IA opcional. El LLM solo redacta desde el JSON; si algo no cuadra, se usa la plantilla."""
import json
import os
import re

import requests

from . import textos

MODELO_LLM = os.getenv("AVISO_MODELO", "claude-haiku-5-5")
NUM = re.compile(r"-?\d+(?:[.,]\d+)?")
UNIDADES = [(re.compile(r"(-?\d+(?:[.,]\d+)?)\s*" + u), k) for u, k in (
    (r"(?:°|º|grados)", "tmin_c"), (r"(?:%|por ciento)", "humedad_pct"),
    (r"km\s*/\s*h", "viento_max_kmh"), (r"(?:m\b(?!\s*/)|metros|msnm)", "altitud_m"))]
HORA = re.compile(r"\b\d{1,2}:\d{2}\b")
# cantidades escritas con letras esquivarían la validación numérica
PALABRAS_NUM = re.compile(r"\b(cero|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|"
                          r"veinte|treinta|medianoche|mediod[ií]a)\b", re.I)


def disponible():
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def validar(texto, r):
    """Devuelve (ok, motivo). Cada hora y número del texto debe existir en el JSON."""
    texto_n = texto.replace("−", "-")
    horas_ok = {r["hora_tmin"], r["hora_inicio_riesgo"]} - {None}
    for h in HORA.findall(texto_n):
        if h.zfill(5) not in horas_ok:
            return False, f"hora no respaldada: {h}"
    resto = HORA.sub(" ", texto_n)
    permitidos = [float(r[k]) for k in ("tmin_c", "dia", "mes", "altitud_m", "humedad_pct", "viento_max_kmh")]
    for n in NUM.findall(resto):
        if not any(abs(float(n.replace(",", ".")) - p) < 1e-9 for p in permitidos):
            return False, f"número no respaldado: {n}"
    for patron, clave in UNIDADES:
        for n in patron.findall(resto):
            if abs(float(n.replace(",", ".")) - float(r[clave])) > 1e-9:
                return False, f"cifra con unidad equivocada: {n} no es {clave}"
    for mes, nombre in enumerate(textos.MESES, 1):
        if mes != r["mes"] and re.search(rf"\b{nombre}\b", texto, re.I):
            return False, f"mes equivocado: {nombre}"
    if f"{r['tmin_c']}" not in resto.replace(",", "."):
        return False, "falta la temperatura mínima"
    if r["lugar"].lower() not in texto.lower():
        return False, "falta el lugar"
    if PALABRAS_NUM.search(texto):
        return False, "cantidad escrita con letras"
    bajo = texto.lower()
    if r["nivel"] == "rojo" and ("helada" not in bajo or re.search(r"(sin|no habrá|no hay) (riesgo|helada)", bajo)):
        return False, "contradice el semáforo rojo"
    if r["nivel"] == "verde" and re.search(r"(habrá|alerta de|riesgo alto de) helada", bajo):
        return False, "contradice el semáforo verde"
    return True, ""


def _llamar_llm(r):
    prompt = (
        "Redacta en castellano sencillo un aviso de máximo 3 frases para agricultores. "
        "Usa SOLO los datos del JSON, copiando cifras y horas tal cual (en dígitos, formato HH:MM). "
        "No calcules, no redondees, no agregues otros números. Incluye el lugar, la mínima en °C "
        "y esta acción: " + textos.decision(r, "es") + "\nJSON: " + json.dumps(r, ensure_ascii=False)
    )
    resp = requests.post(
        "https://api.anthropic.com/v1/messages", timeout=20,
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
        json={"model": MODELO_LLM, "max_tokens": 300, "messages": [{"role": "user", "content": prompt}]},
    )
    resp.raise_for_status()
    return "".join(b.get("text", "") for b in resp.json()["content"]).strip()


def redactar(r, idioma="es", usar_ia=False):
    """(texto, origen). El quechua sale siempre de plantilla: no hay forma fiable de validarlo."""
    base = textos.plantilla(r, idioma)
    if not usar_ia or idioma != "es" or not disponible():
        return base, "plantilla"
    try:
        texto = _llamar_llm(r)
    except Exception as e:
        return base, f"plantilla (la IA no respondió: {type(e).__name__})"
    ok, motivo = validar(texto, r)
    return (texto, "IA, cifras validadas") if ok else (base, f"plantilla (IA rechazada: {motivo})")
