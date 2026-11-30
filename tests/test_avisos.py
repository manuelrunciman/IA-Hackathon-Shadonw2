"""Pruebas de app/avisos.py (T24): plantillas es/qu, mock del LLM, timeout y validación de números."""
from pathlib import Path
import time

import pytest

import avisos

RAIZ = Path(__file__).resolve().parent.parent

RESP_COMPARAR = {
    "valid_time_utc": "2026-12-01T10:00:00Z",  # 05:00 Lima
    "retrieved_at_utc": "2026-11-30T15:00:00Z",
    "model_version": "test-v1",
    "resolution_km": 3,
    "points": [
        {"label": "A", "name": "Huaraz", "status": "ok", "cell": [27, 18], "temperature_c": 2.0, "level": "riesgo"},
        {"label": "B", "name": "Recuay", "status": "ok", "cell": [20, 19], "temperature_c": -1.0, "level": "helada"},
    ],
}

FILAS_RANKING = [
    {"lugar": "Chavín", "distrito": "Chavín", "altitud_m": 3180, "t_min": -2.0, "nivel": "helada",
     "i_hora": 10, "cuando": "mañana a las 5 de la madrugada", "cuando_corto": "mañana · 05:00"},
    {"lugar": "Recuay", "distrito": "Recuay", "altitud_m": 3532, "t_min": 1.5, "nivel": "riesgo",
     "i_hora": 10, "cuando": "mañana a las 5 de la madrugada", "cuando_corto": "mañana · 05:00"},
    {"lugar": "Huaraz", "distrito": "Huaraz", "altitud_m": 3187, "t_min": 6.5, "nivel": "sin_helada",
     "i_hora": 11, "cuando": "mañana a las 6 de la mañana", "cuando_corto": "mañana · 06:00"},
]


@pytest.mark.parametrize("usuario", ["ganadero", "municipalidad"])
@pytest.mark.parametrize("idioma", ["es", "qu"])
def test_plantillas_comparar_y_ranking_validan_numeros(usuario, idioma):
    for entrada in (RESP_COMPARAR, FILAS_RANKING):
        txt = avisos.aviso_plantilla(entrada, usuario, idioma)
        datos = avisos.preparar_datos(entrada, usuario, idioma)
        assert len(txt) > 25
        assert avisos.validar_numeros(txt, datos), f"Plantilla con número fuera del JSON: {txt}"


def test_sin_clave_usa_plantilla_respaldo(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    env_vacio = tmp_path / ".env"
    env_vacio.write_text("LLM_API_KEY=\n", encoding="utf-8")

    esperado = avisos.aviso_plantilla(RESP_COMPARAR, "ganadero", "es")
    obtenido = avisos.aviso(RESP_COMPARAR, "ganadero", "es", ruta_env=env_vacio)
    assert obtenido == esperado
    assert "Recuay" in obtenido and "-1.0 °C" in obtenido and "usted" in obtenido.lower()


def test_llm_mock_valido_se_acepta_y_recibe_json():
    prompts = []

    def llm_ok(prompt, timeout_s):
        prompts.append((prompt, timeout_s))
        return (
            "Aviso para usted: a las 5 de la madrugada, Recuay (-1.0 °C) estaría 3.0 °C más frío "
            "que Huaraz (2.0 °C). Abrigue a las crías. Pronóstico orientativo."
        )

    out = avisos.aviso(RESP_COMPARAR, "ganadero", "es", llamador=llm_ok)
    assert out.startswith("Aviso para usted:")
    assert len(prompts) == 1
    assert "NO inventes" in prompts[0][0] and '"Recuay"' in prompts[0][0]
    assert prompts[0][1] == avisos.TIMEOUT_LLM_S


def test_llm_mock_que_inventa_numero_cae_a_plantilla():
    def llm_alucina(prompt, timeout_s):
        # Inventa -5.0 °C y 90 % que NO están en el JSON
        return "Recuay bajará a -5.0 °C con 90 % de probabilidad. Abrigue a las crías."

    esperado = avisos.aviso_plantilla(RESP_COMPARAR, "ganadero", "es")
    assert avisos.aviso(RESP_COMPARAR, "ganadero", "es", llamador=llm_alucina) == esperado


def test_llm_mock_falla_o_tarda_mas_de_limite_cae_a_plantilla():
    def llm_error(prompt, timeout_s):
        raise RuntimeError("API caída")

    def llm_lento(prompt, timeout_s):
        time.sleep(0.08)
        return "Recuay (-1.0 °C). Abrigue a las crías."

    esperado_es = avisos.aviso_plantilla(FILAS_RANKING, "municipalidad", "es")
    esperado_qu = avisos.aviso_plantilla(RESP_COMPARAR, "ganadero", "qu")

    assert avisos.aviso(FILAS_RANKING, "municipalidad", "es", llamador=llm_error) == esperado_es
    assert avisos.aviso(RESP_COMPARAR, "ganadero", "qu", llamador=llm_lento, timeout_s=0.02) == esperado_qu


def test_validar_numeros_detecta_cambios_y_signos():
    datos = avisos.preparar_datos(RESP_COMPARAR, "ganadero", "es")
    assert avisos.validar_numeros("Recuay -1.0 °C y Huaraz 2.0 °C (diferencia 3.0 °C).", datos)
    assert avisos.validar_numeros("Recuay -1 °C y Huaraz 2 °C.", datos)
    # Cambiar signo (-1.0 -> +1.0) no está permitido porque 1.0 no existe en el JSON
    assert not avisos.validar_numeros("Recuay 1.0 °C y Huaraz 2.0 °C.", datos)
    # Número inventado
    assert not avisos.validar_numeros("Recuay -1.0 °C y viento de 45 km/h.", datos)
    # Texto vacío
    assert not avisos.validar_numeros("   ", datos)


def test_detectar_proveedor_y_env_example(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    f_gem = tmp_path / ".env_g"
    f_gem.write_text("LLM_API_KEY=AIzaPrueba123\n", encoding="utf-8")
    assert avisos.obtener_config_llm(f_gem) == ("AIzaPrueba123", "gemini")

    f_cla = tmp_path / ".env_c"
    f_cla.write_text("LLM_API_KEY=sk-ant-Prueba123\n", encoding="utf-8")
    assert avisos.obtener_config_llm(f_cla) == ("sk-ant-Prueba123", "claude")

    # .env.example debe definir LLM_API_KEY sin valor secreto
    contenido_ex = (RAIZ / ".env.example").read_text(encoding="utf-8")
    assert "LLM_API_KEY=" in contenido_ex
    for linea in contenido_ex.splitlines():
        if linea.strip().startswith("LLM_API_KEY="):
            assert linea.strip() == "LLM_API_KEY="


def test_boton_generar_aviso_en_interfaz_modo_ejemplo(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import servicio

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(servicio, "cargar_modelo", lambda *a, **kw: (_ for _ in ()).throw(servicio.FaltaArchivo("sin pesos")))

    at = AppTest.from_file(str(RAIZ / "app/main.py")).run(timeout=15)
    assert not at.exception
    at.button(key="btn_aviso_ejemplo").click().run(timeout=15)
    assert not at.exception
    assert len(at.code) == 1
    assert "-1.0 °C" in at.code[0].value
