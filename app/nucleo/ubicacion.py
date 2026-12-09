"""Botón "Usar mi ubicación": pide la posición al navegador y la devuelve a Python.

El navegador solo la entrega con permiso de la persona y en páginas seguras (https o localhost).
"""
import streamlit as st

_JS = """
export default ({ data, parentElement, setTriggerValue }) => {
  const boton = parentElement.querySelector("button"), estado = parentElement.querySelector("p");
  boton.textContent = data.etiqueta;
  boton.onclick = () => {
    if (!window.isSecureContext || !navigator.geolocation) { estado.textContent = data.sin_permiso; return; }
    estado.textContent = data.buscando;
    navigator.geolocation.getCurrentPosition(
      (p) => {
        estado.textContent = "";
        setTriggerValue("posicion", [p.coords.latitude, p.coords.longitude]);
      },
      () => { estado.textContent = data.sin_permiso; },
      { timeout: 15000, maximumAge: 60000 });
  };
};
"""

_componente = st.components.v2.component(
    "shadonw_ubicacion",
    html='<button type="button"></button><p role="status" aria-live="polite"></p>',
    css="""button {width:100%; min-height:48px; border:2px solid #3F7893; border-radius:99px; background:#fff;
           color:#2C5871; font:700 1rem Nunito,sans-serif; cursor:pointer}
           button:focus-visible {outline:3px solid #2B4250; outline-offset:2px}
           p {margin:4px 0 0; color:#7A2E45; font:.9rem Nunito,sans-serif}""",
    js=_JS,
)


def boton(t):
    """Devuelve [lat, lon] justo después de que la persona comparte su ubicación; si no, None."""
    r = _componente(key="ubicacion", on_posicion_change=lambda: None,
                    data={"etiqueta": t["mi_ubicacion"], "buscando": t["buscando"], "sin_permiso": t["sin_ubicacion"]})
    return r.posicion
