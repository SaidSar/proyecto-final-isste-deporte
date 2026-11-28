# ==============================================================================
# PLANEADOR DE SERVICIOS DEPORTIVOS ISSSTE: MACHINE LEARNING + GROQ API
# Proyecto Final ISOF CLASS - datos.gob.mx (categoria Deporte)
# Usuario objetivo: area de servicios sociales y deportivos del ISSSTE.
# ==============================================================================

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Planeador de Servicios Deportivos ISSSTE", page_icon="🏅", layout="wide")

CARPETA = Path(__file__).resolve().parent
ARCHIVO_MODELO = CARPETA / "modelo_demanda_deportiva.pkl"
ARCHIVO_HISTORICO = CARPETA / "historico_issste_limpio.csv"

ETIQUETAS = {
    "serv_culturales_derechohab_publ": "Servicios culturales (derechohabientes)",
    "serv_funerarios_derechohab_publ": "Servicios funerarios (derechohabientes)",
    "serv_sociales_pensionados_jubl": "Servicios sociales (pensionados y jubilados)",
    "fome_deportivo_pensionados_jubl": "Fomento deportivo (pensionados y jubilados)",
    "serv_culturales_pensionados_jubl": "Servicios culturales (pensionados y jubilados)",
}


@st.cache_resource
def cargar_modelo():
    return joblib.load(ARCHIVO_MODELO)


@st.cache_data
def cargar_historico():
    return pd.read_csv(ARCHIVO_HISTORICO)


paquete = cargar_modelo()
historico = cargar_historico()
modelo = paquete["modelo"]
SERVICIOS = paquete["servicios"]
OBJETIVO = paquete["objetivo"]
ANTERIOR = paquete["anterior"]


# --- Clave de Groq: st.secrets con try/except (y variable de entorno como respaldo) ---
def obtener_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY")


def construir_entrada(oficina, anio_ref, valores, dep_anterior):
    """Convierte las cifras capturadas al mismo formato con el que se entreno el modelo."""
    fila = {"oficina": oficina}
    todos = {**valores, ANTERIOR: dep_anterior}
    for col in paquete["columnas_numericas"]:
        mediana = paquete["medianas"][col][anio_ref]
        fila[col] = float(np.log1p(max(todos[col], 0) / mediana))
    fila["tiene_dep_anterior"] = int(dep_anterior > 0)
    return pd.DataFrame([fila])[paquete["columnas_x"]]


def recomendaciones_groq(api_key, datos):
    """Pide a Groq un plan con enfoque social. Prueba varios modelos de chat si alguno falla."""
    from groq import Groq

    client = Groq(api_key=api_key)
    excluir = ["whisper", "guard", "tts", "playai", "embed", "orpheus", "safeguard", "compound"]
    activos = [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in excluir)]
    if not activos:
        raise RuntimeError("No hay modelos de texto disponibles en la cuenta de Groq.")
    # primero los llama, luego gpt-oss y despues el resto
    orden = sorted(activos, key=lambda m: (0 if "llama" in m.lower() else 1 if "gpt-oss" in m.lower() else 2, m))

    sistema = (
        "Eres un asesor experto en planeación de servicios sociales, culturales y deportivos del ISSSTE "
        "(México). Escribes en español, claro y concreto, pensando en derechohabientes, pensionados y jubilados."
    )
    usuario = f"""Un modelo de Machine Learning evaluó la oficina de representación **{datos['oficina']}** del ISSSTE
con cifras de referencia del año {datos['anio']}:
- Servicios deportivos del año anterior: {datos['dep_anterior']:,.0f}
- Servicios culturales (derechohabientes): {datos['cult']:,.0f}
- Fomento deportivo (pensionados y jubilados): {datos['fome']:,.0f}
- Mediana nacional de servicios deportivos ese año: {datos['mediana']:,.0f}
- Diagnóstico del modelo: demanda de servicios deportivos {datos['nivel']} (probabilidad {datos['prob']:.0f} %)

Redacta en Markdown, en máximo 280 palabras:
1. **Diagnóstico:** qué significa este resultado para la oficina.
2. **Plan de acción (3 acciones):** concretas y aplicables por el área de servicios deportivos.
3. **Impacto social esperado:** a quiénes beneficia (derechohabientes, pensionados y jubilados) y cómo.
4. **Indicador de seguimiento:** una métrica para medir si el plan funciona."""

    ultimo_error = None
    for nombre in orden[:4]:
        try:
            r = client.chat.completions.create(
                model=nombre,
                messages=[{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
                temperature=0.5,
                max_tokens=1200,
            )
            texto = (r.choices[0].message.content or "").strip()
            if texto:
                return nombre, texto
        except Exception as e:  # se prueba con el siguiente modelo
            ultimo_error = e
    raise RuntimeError(f"Ningún modelo de Groq respondió. Último error: {type(ultimo_error).__name__}")


# ------------------------------- Interfaz --------------------------------------
st.title("🏅 Planeador de Servicios Deportivos del ISSSTE")
st.write(
    "Herramienta para el **área de servicios sociales y deportivos del ISSSTE**: estima si una oficina de "
    "representación tendrá una demanda de servicios deportivos **alta o baja** frente a la mediana nacional, "
    "para priorizar instalaciones, actividades y recursos. Combina **Machine Learning (scikit-learn)** con "
    "**Groq API** para generar recomendaciones con enfoque social."
)

with st.expander("ℹ️ Cómo funciona y qué tan confiable es"):
    m = paquete["metricas"]
    st.markdown(
        f"- Datos oficiales: *Servicios culturales, sociales, deportivos y recreativos* del ISSSTE "
        f"(datos.gob.mx, categoría Deporte), **{m['filas']} registros** de 2013 a 2025.\n"
        f"- El modelo (regresión logística) acierta **{m['precision_fuera_de_muestra'] * 100:.1f} %** con validación "
        f"cruzada; con una sola división 80/20 obtuvo **{m['precision_split'] * 100:.1f} %** "
        f"({m['filas_prueba']} filas de prueba).\n"
        "- Las cifras se comparan contra la mediana nacional del año de referencia, porque los volúmenes "
        "bajaron mucho a partir de 2020.\n"
        "- Es una herramienta de **apoyo a la decisión**, no sustituye el criterio del área."
    )

st.sidebar.header("Datos de la oficina")
oficina = st.sidebar.selectbox("Oficina de representación", paquete["oficinas"])
anios = paquete["anios_ref"]
anio_ref = st.sidebar.selectbox("Año de referencia", anios, index=len(anios) - 1)

# cifras de partida tomadas del histórico oficial (se pueden modificar)
hist_of = historico[historico["oficina"] == oficina].set_index("anio")


def valor_hist(anio, col):
    try:
        v = hist_of.loc[anio, col]
        return float(v) if pd.notna(v) else 0.0
    except KeyError:
        return 0.0


st.sidebar.subheader("Servicios del año de referencia")
valores = {}
for col in SERVICIOS:
    valores[col] = st.sidebar.number_input(
        ETIQUETAS[col], min_value=0.0, value=valor_hist(anio_ref, col), step=10.0, key=f"{col}_{oficina}_{anio_ref}"
    )
st.sidebar.subheader("Servicios deportivos del año anterior")
dep_anterior = st.sidebar.number_input(
    "Servicios deportivos (derechohabientes), año previo",
    min_value=0.0,
    value=valor_hist(anio_ref - 1, OBJETIVO),
    step=10.0,
    key=f"dep_ant_{oficina}_{anio_ref}",
)

mediana_ref = paquete["mediana_objetivo"].get(int(anio_ref), float("nan"))
st.subheader(f"📟 Resumen de {oficina} ({anio_ref})")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Deportivos año anterior", f"{dep_anterior:,.0f}")
c2.metric("Culturales (derechohab.)", f"{valores['serv_culturales_derechohab_publ']:,.0f}")
c3.metric("Fomento deportivo pensionados", f"{valores['fome_deportivo_pensionados_jubl']:,.0f}")
c4.metric("Mediana nacional deportivos", f"{mediana_ref:,.0f}")

if st.button("🔍 Evaluar demanda y generar recomendaciones", type="primary"):
    entrada = construir_entrada(oficina, int(anio_ref), valores, dep_anterior)
    prediccion = int(modelo.predict(entrada)[0])
    p_alta = float(modelo.predict_proba(entrada)[0][list(modelo.classes_).index(1)]) * 100
    nivel = "ALTA" if prediccion == 1 else "BAJA"

    st.subheader("📊 Diagnóstico del modelo predictivo")
    if prediccion == 1:
        st.warning(f"⚠️ **Demanda ALTA** de servicios deportivos — probabilidad: {p_alta:.1f} %")
        st.caption("La oficina probablemente estará por encima de la mediana nacional: conviene reforzar recursos.")
    else:
        st.success(f"✅ **Demanda BAJA** de servicios deportivos — probabilidad: {100 - p_alta:.1f} %")
        st.caption("La oficina probablemente estará por debajo de la mediana nacional: conviene impulsar la participación.")
    cp1, cp2 = st.columns(2)
    cp1.metric("Probabilidad de demanda ALTA", f"{p_alta:.1f} %")
    cp2.metric("Probabilidad de demanda BAJA", f"{100 - p_alta:.1f} %")
    st.progress(min(max(p_alta / 100, 0.0), 1.0))

    st.subheader("🤖 Recomendaciones estratégicas (Groq API)")
    api_key = obtener_api_key()
    if not api_key:
        st.info("ℹ️ No hay clave de Groq configurada: se muestra solo el diagnóstico de Machine Learning.")
    else:
        datos = {
            "oficina": oficina,
            "anio": int(anio_ref),
            "dep_anterior": dep_anterior,
            "cult": valores["serv_culturales_derechohab_publ"],
            "fome": valores["fome_deportivo_pensionados_jubl"],
            "mediana": mediana_ref,
            "nivel": nivel,
            "prob": p_alta if prediccion == 1 else 100 - p_alta,
        }
        try:
            with st.spinner("Generando recomendaciones con Groq..."):
                modelo_groq, texto = recomendaciones_groq(api_key, datos)
            st.caption(f"⚡ Generado con el modelo: `{modelo_groq}`")
            st.markdown(texto)
        except Exception as e:
            st.warning(
                "⚠️ No se pudieron generar las recomendaciones con Groq (clave inválida, límite de peticiones "
                "o falla de red). El diagnóstico de Machine Learning sigue siendo válido."
            )
            st.caption(f"Detalle técnico: {type(e).__name__}")

# ------------------------------- Gráficas --------------------------------------
st.subheader("📈 Contexto histórico")
tab1, tab2 = st.tabs([f"Evolución de {oficina}", f"Comparativo nacional {anio_ref}"])
with tab1:
    serie = hist_of[[OBJETIVO]].rename(columns={OBJETIVO: "Esta oficina"})
    serie["Mediana nacional"] = [paquete["mediana_objetivo"].get(int(a)) for a in serie.index]
    serie.index = serie.index.astype(str)  # evita que los años se muestren como "2,013"
    st.line_chart(serie)
    st.caption("Servicios deportivos a derechohabientes por año. Las cifras bajan desde 2020.")
with tab2:
    comp = historico[historico["anio"] == int(anio_ref)].set_index("oficina")[OBJETIVO].sort_values(ascending=False)
    st.bar_chart(comp)
    st.caption(f"Servicios deportivos por oficina en {anio_ref} (datos oficiales del ISSSTE).")
