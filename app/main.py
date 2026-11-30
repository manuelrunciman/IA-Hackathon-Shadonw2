"""
shadonw · Interfaz (Streamlit): ¿dónde hará más frío, en A o en B?

    streamlit run app/main.py

Por ahora lee app/ejemplo.json (contrato de diseno-tecnico.md) para avanzar la pantalla sin modelo.
Siguientes pasos: elegir A y B en el mapa (T07) y usar la predicción real (T05 + T06).
"""
import json

import streamlit as st

from config import EJEMPLO_JSON
from consulta import resumen, utc_a_lima

st.set_page_config(page_title="shadonw · Comparador de frío", page_icon="❄️", layout="centered")
st.title("❄️ ¿Dónde hará más frío?")
st.caption("Comparación de temperatura entre dos lugares de la Cordillera Blanca, a 3 km de resolución.")

resp = json.loads(EJEMPLO_JSON.read_text(encoding="utf-8"))
st.info("Datos de ejemplo: todavía no es una predicción real.", icon="ℹ️")

hora = utc_a_lima(resp["valid_time_utc"])
st.subheader(f"Pronóstico para el {hora:%d/%m a las %H:%M} (hora de Lima)")

cols = st.columns(2)
for col, p in zip(cols, resp["points"]):
    with col:
        if p["status"] == "ok":
            st.metric(f"Lugar {p['label']}", f"{p['temperature_c']:.1f} °C")
        else:
            st.metric(f"Lugar {p['label']}", "—")

st.markdown(f"### {resumen(resp)}")
st.caption(f"Modelo: {resp['model_version']} · resolución {resp['resolution_km']} km")
