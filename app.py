# ==============================================================================
# COORDINACIÓN DEL DEPORTE EN EL ISSSTE: MACHINE LEARNING + GROQ API
# Proyecto Final ISOF CLASS - datos.gob.mx (categoria Deporte)
# Usuario: la persona encargada de administrar y coordinar lo deportivo en el ISSSTE.
#   Pestanas: resumen nacional, revisar una oficina, que ha funcionado (historico),
#   real vs. simulado (con simulador de escenarios), clima de la semana (Open-Meteo)
#   e instalaciones deportivas (DENUE de INEGI; aparece cuando existe el archivo).
# Solo se usan variables deportivas (servicios deportivos y fomento deportivo).
# ==============================================================================

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Coordinación del Deporte ISSSTE", page_icon="🏅", layout="wide")

CARPETA = Path(__file__).resolve().parent
ARCHIVO_MODELO = CARPETA / "modelo_demanda_deportiva.pkl"
ARCHIVO_HISTORICO = CARPETA / "historico_issste_limpio.csv"


@st.cache_resource
def cargar_modelo(version):
    # "version" (fecha del archivo) hace que el cache se renueve cuando se actualiza el modelo
    return joblib.load(ARCHIVO_MODELO)


@st.cache_data
def cargar_historico(version):
    return pd.read_csv(ARCHIVO_HISTORICO)


paquete = cargar_modelo(ARCHIVO_MODELO.stat().st_mtime_ns)
# Issstehuixtla es un centro recreativo con un dato aislado (no una oficina de representacion): se omite de las vistas
NO_OFICINAS = ["Issstehuixtla"]
H = cargar_historico(ARCHIVO_HISTORICO.stat().st_mtime_ns)
H = H[~H["oficina"].isin(NO_OFICINAS)].copy()
OFICINAS = [o for o in paquete["oficinas"] if o not in NO_OFICINAS]
modelo = paquete["modelo"]
regresor = paquete["regresor"]
OBJETIVO = paquete["objetivo"]  # servicios deportivos a derechohabientes
ANTERIOR = paquete["anterior"]  # servicios deportivos del anio previo
FOMENTO = paquete["servicios"][0]  # fomento deportivo para pensionados y jubilados
MET = paquete["metricas"]

ET_FOMENTO = "Actividades de fomento deportivo para pensionados y jubilados"
ET_ANTERIOR = "Servicios deportivos a derechohabientes el año anterior"
ET_OBJETIVO = "Servicios deportivos a derechohabientes"

# Lo genera actualizar_instalaciones.py (necesita un token gratuito de INEGI); si no existe, esa pestaña no aparece
ARCHIVO_INSTALACIONES = CARPETA / "instalaciones_deportivas.csv"

# Ciudad principal de cada oficina (para consultar el clima): (ciudad, latitud, longitud)
_CDMX = ("Ciudad de México", 19.4326, -99.1332)
CIUDADES = {
    "Aguascalientes": ("Aguascalientes", 21.8853, -102.2916),
    "Baja California": ("Mexicali", 32.6245, -115.4523),
    "Baja California Sur": ("La Paz", 24.1426, -110.3128),
    "CDMX Norte": _CDMX,
    "CDMX Oriente": _CDMX,
    "CDMX Poniente": _CDMX,
    "CDMX Sur": _CDMX,
    "Oficinas Centrales": _CDMX,
    "Campeche": ("Campeche", 19.8301, -90.5349),
    "Chiapas": ("Tuxtla Gutiérrez", 16.7531, -93.1161),
    "Chihuahua": ("Chihuahua", 28.6353, -106.0889),
    "Coahuila": ("Saltillo", 25.4232, -101.0053),
    "Colima": ("Colima", 19.2433, -103.7250),
    "Durango": ("Durango", 24.0277, -104.6532),
    "Guanajuato": ("Guanajuato", 21.0190, -101.2574),
    "Guerrero": ("Chilpancingo", 17.5506, -99.5058),
    "Hidalgo": ("Pachuca", 20.1011, -98.7591),
    "Jalisco": ("Guadalajara", 20.6597, -103.3496),
    "Mexico": ("Toluca", 19.2826, -99.6557),
    "Michoacan": ("Morelia", 19.7060, -101.1950),
    "Morelos": ("Cuernavaca", 18.9242, -99.2216),
    "Nayarit": ("Tepic", 21.5042, -104.8946),
    "Nuevo Leon": ("Monterrey", 25.6866, -100.3161),
    "Oaxaca": ("Oaxaca de Juárez", 17.0732, -96.7266),
    "Puebla": ("Puebla", 19.0414, -98.2063),
    "Queretaro": ("Querétaro", 20.5888, -100.3899),
    "Quintana Roo": ("Chetumal", 18.5001, -88.2961),
    "San Luis Potosi": ("San Luis Potosí", 22.1565, -100.9855),
    "Sinaloa": ("Culiacán", 24.8091, -107.3940),
    "Sonora": ("Hermosillo", 29.0729, -110.9559),
    "Tabasco": ("Villahermosa", 17.9892, -92.9475),
    "Tamaulipas": ("Ciudad Victoria", 23.7369, -99.1411),
    "Tlaxcala": ("Tlaxcala", 19.3182, -98.2375),
    "Veracruz": ("Xalapa", 19.5438, -96.9102),
    "Yucatan": ("Mérida", 20.9674, -89.5926),
    "Zacatecas": ("Zacatecas", 22.7709, -102.5832),
}

# Clave de entidad de INEGI de cada oficina (las 4 zonas de la CDMX y Oficinas Centrales son la entidad 09)
CLAVE_ENTIDAD = {
    "Aguascalientes": "01", "Baja California": "02", "Baja California Sur": "03", "Campeche": "04", "Coahuila": "05",
    "Colima": "06", "Chiapas": "07", "Chihuahua": "08", "CDMX Norte": "09", "CDMX Sur": "09", "CDMX Oriente": "09",
    "CDMX Poniente": "09", "Oficinas Centrales": "09", "Durango": "10", "Guanajuato": "11", "Guerrero": "12",
    "Hidalgo": "13", "Jalisco": "14", "Mexico": "15", "Michoacan": "16", "Morelos": "17", "Nayarit": "18",
    "Nuevo Leon": "19", "Oaxaca": "20", "Puebla": "21", "Queretaro": "22", "Quintana Roo": "23",
    "San Luis Potosi": "24", "Sinaloa": "25", "Sonora": "26", "Tabasco": "27", "Tamaulipas": "28", "Tlaxcala": "29",
    "Veracruz": "30", "Yucatan": "31", "Zacatecas": "32",
}


# ------------------------------- Utilidades ------------------------------------
def obtener_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY")


def construir_entrada(oficina, anio_ref, fomento, dep_anterior):
    """Convierte las cifras capturadas al mismo formato con el que se entrenaron los modelos."""
    fila = {"oficina": oficina}
    todos = {FOMENTO: fomento, ANTERIOR: dep_anterior}
    for col in paquete["columnas_numericas"]:
        mediana = paquete["medianas"][col][anio_ref]
        fila[col] = float(np.log1p(max(todos[col], 0) / mediana))
    fila["tiene_dep_anterior"] = int(dep_anterior > 0)
    return pd.DataFrame([fila])[paquete["columnas_x"]]


def estimar(oficina, anio_ref, fomento, dep_anterior):
    """Devuelve (probabilidad de demanda ALTA en %, servicios deportivos estimados)."""
    entrada = construir_entrada(oficina, anio_ref, fomento, dep_anterior)
    p_alta = float(modelo.predict_proba(entrada)[0][list(modelo.classes_).index(1)]) * 100
    razon = float(np.expm1(regresor.predict(entrada)[0]))
    return p_alta, max(razon, 0.0) * paquete["mediana_objetivo"][anio_ref]


def consulta_groq(api_key, sistema, usuario, max_tokens=1200):
    """Consulta a Groq probando hasta 4 modelos de chat (excluye voz y seguridad)."""
    from groq import Groq

    client = Groq(api_key=api_key)
    excluir = ["whisper", "guard", "tts", "playai", "embed", "orpheus", "safeguard", "compound"]
    activos = [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in excluir)]
    if not activos:
        raise RuntimeError("No hay modelos de texto disponibles en la cuenta de Groq.")
    orden = sorted(activos, key=lambda m: (0 if "llama" in m.lower() else 1 if "gpt-oss" in m.lower() else 2, m))
    ultimo_error = None
    for nombre in orden[:4]:
        try:
            r = client.chat.completions.create(
                model=nombre,
                messages=[{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
                temperature=0.5,
                max_tokens=max_tokens,
            )
            texto = (r.choices[0].message.content or "").strip()
            if texto:
                return nombre, texto
        except Exception as e:  # se prueba con el siguiente modelo
            ultimo_error = e
    raise RuntimeError(f"Ningún modelo de Groq respondió. Último error: {type(ultimo_error).__name__}")


SISTEMA_GROQ = (
    "Eres un asesor experto en planeación y coordinación de servicios deportivos e instalaciones deportivas del ISSSTE "
    "(México). Escribes en español, claro y concreto, para la persona encargada de coordinar el deporte, pensando en "
    "derechohabientes, pensionados y jubilados."
)


def mostrar_groq(generar):
    """Ejecuta una consulta a Groq mostrando el resultado o un aviso si falla (la app sigue funcionando)."""
    api_key = obtener_api_key()
    if not api_key:
        st.info("ℹ️ No hay clave de Groq configurada: se muestra solo el análisis de Machine Learning.")
        return
    try:
        with st.spinner("Preparando recomendaciones con inteligencia artificial..."):
            modelo_groq, texto = generar(api_key)
        st.caption(f"⚡ Generado con el modelo: `{modelo_groq}`")
        st.markdown(texto)
    except Exception as e:
        st.warning(
            "⚠️ No se pudieron generar las recomendaciones con la IA (clave inválida, límite de peticiones o falla "
            "de red). El análisis de arriba sigue siendo válido."
        )
        st.caption(f"Detalle técnico: {type(e).__name__}")


def semaforo(p_alta):
    """(emoji, titulo corto, que hacer) segun la probabilidad de demanda alta."""
    if p_alta >= 65:
        return "🔴", "Reforzar", "Es probable que la demanda sea alta: conviene reforzar horarios, instalaciones y personal."
    if p_alta <= 35:
        return "🟢", "Impulsar participación", "Es probable que la demanda sea baja: conviene promover actividades y revisar por qué participan menos."
    return "🟡", "Monitorear", "El caso no es claro: conviene dar seguimiento antes de mover recursos."


def confianza(p_alta):
    seguridad = max(p_alta, 100 - p_alta)
    if seguridad >= 75:
        return "alta"
    if seguridad >= 60:
        return "media"
    return "baja (caso dudoso)"


def de_cada_10(p):
    if p >= 95:
        return "casi 10 de cada 10"
    return f"{round(p / 10)} de cada 10"


def aviso_datos_incompletos(anio):
    # solo el ultimo anio: ahi la caida si apunta a datos incompletos (la de 2020 fue la pandemia)
    med = paquete["mediana_objetivo"].get(int(anio))
    previa = paquete["mediana_objetivo"].get(int(anio) - 1)
    if int(anio) == max(paquete["mediana_objetivo"]) and med and previa and med < 0.5 * previa:
        st.warning(
            f"⚠️ Los datos oficiales de {anio} parecen **incompletos** (la oficina típica pasa de {previa:,.0f} a {med:,.0f} "
            "servicios deportivos). Interpreten los resultados con cuidado."
        )


# ------------------------------- Clima (Open-Meteo) e instalaciones (DENUE) ----
@st.cache_data(ttl=3600, show_spinner=False)
def _descargar_clima():
    """Pronostico de 7 dias para todas las oficinas en UNA sola llamada a Open-Meteo (API gratuita, sin clave)."""
    import requests

    nombres = list(CIUDADES)
    params = {
        "latitude": ",".join(str(CIUDADES[n][1]) for n in nombres),
        "longitude": ",".join(str(CIUDADES[n][2]) for n in nombres),
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum",
        "timezone": "America/Mexico_City",
        "forecast_days": 7,
    }
    r = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=20)
    r.raise_for_status()
    datos = r.json()
    if isinstance(datos, dict):
        datos = [datos]
    filas = []
    for nombre, d in zip(nombres, datos):
        dia = d["daily"]
        for i, fecha in enumerate(dia["time"]):
            filas.append(
                {
                    "oficina": nombre,
                    "ciudad": CIUDADES[nombre][0],
                    "fecha": pd.to_datetime(fecha),
                    "tmax": dia["temperature_2m_max"][i],
                    "tmin": dia["temperature_2m_min"][i],
                    "p_lluvia": dia["precipitation_probability_max"][i] or 0,
                    "lluvia_mm": dia["precipitation_sum"][i] or 0,
                }
            )
    return pd.DataFrame(filas)


def obtener_clima():
    """Devuelve el pronostico o None si la API no responde (la app sigue funcionando)."""
    try:
        return _descargar_clima()
    except Exception:
        return None


BUEN_DIA = "✅ Bueno para el aire libre"


def estado_dia(f):
    if f["tmax"] >= 35:
        return "🌡️ Calor extremo"
    if f["p_lluvia"] >= 60 or f["lluvia_mm"] >= 5:
        return "🌧️ Lluvia probable"
    if f["tmin"] <= 3:
        return "🥶 Frío intenso"
    return BUEN_DIA


def resumen_clima(clima):
    c = clima.copy()
    c["estado"] = c.apply(estado_dia, axis=1)
    r = (
        c.groupby(["oficina", "ciudad"])
        .agg(
            buenos=("estado", lambda s: int((s == BUEN_DIA).sum())),
            calor=("estado", lambda s: int((s == "🌡️ Calor extremo").sum())),
            lluvia=("estado", lambda s: int((s == "🌧️ Lluvia probable").sum())),
            tmax=("tmax", "max"),
            tmin=("tmin", "min"),
            p_lluvia=("p_lluvia", "max"),
        )
        .reset_index()
    )
    r["Recomendación"] = np.where(
        r["buenos"] >= 5,
        "✅ Semana buena para actividades al aire libre",
        np.where(r["buenos"] >= 3, "🟡 Planear con cuidado: algunos días con mal clima", "🔴 Mejor en espacios techados"),
    )
    return r.rename(
        columns={
            "oficina": "Oficina", "ciudad": "Ciudad", "buenos": "Días buenos (de 7)", "tmax": "Máx. (°C)",
            "tmin": "Mín. (°C)", "p_lluvia": "Prob. lluvia máx. (%)",
        }
    )


@st.cache_data
def cargar_instalaciones(version):
    d = pd.read_csv(ARCHIVO_INSTALACIONES, dtype={"clave": str})
    d["clave"] = d["clave"].str.zfill(2)
    return d


INST = cargar_instalaciones(ARCHIVO_INSTALACIONES.stat().st_mtime_ns) if ARCHIVO_INSTALACIONES.exists() else None


def tabla_instalaciones(inst):
    """Una fila por entidad: instalaciones por tipo, total y por cada 100 mil habitantes."""
    base = inst.groupby(["clave", "entidad"]).agg(total=("total", "sum"), poblacion=("poblacion", "first")).reset_index()
    clubes = inst[inst["clase"].astype(str).isin(["713941", "713942"])].groupby("clave")["total"].sum()
    gimnasios = inst[inst["clase"].astype(str).isin(["713943", "713944"])].groupby("clave")["total"].sum()
    publicas = inst[inst["clase"].astype(str).isin(["713942", "713944"])].groupby("clave")["total"].sum()
    base["clubes"] = base["clave"].map(clubes).fillna(0)
    base["gimnasios"] = base["clave"].map(gimnasios).fillna(0)
    base["publicas"] = base["clave"].map(publicas).fillna(0)
    base["por_100mil"] = np.where(base["poblacion"] > 0, base["total"] / base["poblacion"] * 100000, np.nan)
    return base


# ------------------------------- Encabezado ------------------------------------
st.title("🏅 Coordinación del Deporte en el ISSSTE")
st.write(
    "Una herramienta para **la persona encargada de administrar y coordinar el deporte**: muestra cómo está cada oficina, "
    "avisa **dónde conviene reforzar o impulsar la participación** y sugiere qué hacer."
)

with st.expander("📖 ¿Cómo usar esta herramienta? (30 segundos)"):
    st.markdown(
        "1. **A la izquierda** elige la **oficina** y el **año** que quieres revisar.\n"
        "2. **Arriba** están las pestañas:\n"
        "   - 🗺️ **Resumen nacional:** todas las oficinas con un semáforo de prioridad.\n"
        "   - 🔍 **Revisar una oficina:** el diagnóstico de una oficina y recomendaciones de la IA.\n"
        "   - 📈 **Qué ha funcionado:** el historial; qué oficinas lo han hecho mejor.\n"
        "   - 🧪 **Real vs. simulado:** compara los datos reales con los que estima el modelo y prueba escenarios.\n"
        "   - 🌦️ **Clima de la semana:** el pronóstico de 7 días para programar actividades al aire libre.\n"
        + ("   - 🏟️ **Instalaciones:** cuántos gimnasios y clubes deportivos hay en cada estado.\n" if INST is not None else "")
        + "3. **Semáforo:** 🔴 reforzar · 🟡 monitorear · 🟢 impulsar la participación."
    )
    st.markdown(
        "**Palabras que se usan:** *demanda alta* = la oficina tiene más servicios deportivos que la oficina típica del país "
        "(la que queda a la mitad al ordenarlas); *simulado* = lo que el modelo estima para un dato sin haberlo visto."
    )

st.sidebar.header("1️⃣ Elige la oficina")
oficina = st.sidebar.selectbox("Oficina de representación", OFICINAS, help="Oficina del ISSSTE que quieres revisar.")
st.sidebar.header("2️⃣ Elige el año")
anios = paquete["anios_ref"]
anio_ref = int(
    st.sidebar.selectbox("Año de los datos", anios, index=len(anios) - 1, help="Año de los datos oficiales que se usarán.")
)
st.sidebar.info("Ahora usa las pestañas de la derecha 👉")

hist_of = H[H["oficina"] == oficina].set_index("anio")
mediana_ref = paquete["mediana_objetivo"].get(anio_ref, float("nan"))


def valor_hist(anio, col):
    try:
        v = hist_of.loc[anio, col]
        return int(round(float(v))) if pd.notna(v) else 0
    except KeyError:
        return 0


_nombres_tabs = [
    "🗺️ Resumen nacional", "🔍 Revisar una oficina", "📈 Qué ha funcionado", "🧪 Real vs. simulado", "🌦️ Clima de la semana",
]
if INST is not None:
    _nombres_tabs.append("🏟️ Instalaciones")
_tabs = st.tabs(_nombres_tabs)
tab_panel, tab_eval, tab_hist, tab_sim, tab_clima = _tabs[:5]
tab_inst = _tabs[5] if INST is not None else None
prioridades = None  # se llena en el resumen nacional y se reutiliza en clima e instalaciones

# =============================== RESUMEN NACIONAL ==============================
with tab_panel:
    st.subheader(f"Cómo está el país en {anio_ref}")
    aviso_datos_incompletos(anio_ref)
    d = H[H["anio"] == anio_ref].copy()
    if d.empty:
        st.info("No hay datos para el año seleccionado.")
    else:
        d["p_alta"] = d["prob_alta_oof"] * 100
        d["Prioridad"] = d["p_alta"].map(lambda p: f"{semaforo(p)[0]} {semaforo(p)[1]}")
        d["Este año"] = np.where(d["razon_real"] > 1, "⬆️ Arriba de la típica", "⬇️ Debajo de la típica")
        tabla = d[["oficina", "Prioridad", "p_alta", OBJETIVO, "razon_real", "Este año"]].sort_values("p_alta", ascending=False)
        tabla.columns = ["Oficina", "Prioridad", "Prob. demanda alta (%)", "Servicios deportivos", "Veces la oficina típica", "Este año"]
        prioridades = tabla.copy()
        n_alta = int((tabla["Prob. demanda alta (%)"] >= 65).sum())
        n_baja = int((tabla["Prob. demanda alta (%)"] <= 35).sum())
        n_med = len(tabla) - n_alta - n_baja

        st.success(
            f"**En {anio_ref}, {n_alta} de {len(tabla)} oficinas tienen demanda alta** y conviene reforzarlas; "
            f"{n_baja} tienen demanda baja y conviene impulsar la participación; {n_med} requieren seguimiento."
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🔴 Reforzar", n_alta)
        m2.metric("🟡 Monitorear", n_med)
        m3.metric("🟢 Impulsar participación", n_baja)
        m4.metric("Servicios deportivos (total)", f"{tabla['Servicios deportivos'].sum():,.0f}")

        cizq, cder = st.columns(2)
        with cizq:
            with st.container(border=True):
                st.markdown("**🔴 Reforzar primero**")
                for _, f in tabla.head(5).iterrows():
                    st.write(f"- **{f['Oficina']}** · {de_cada_10(f['Prob. demanda alta (%)'])} apuntan a demanda alta")
        with cder:
            with st.container(border=True):
                st.markdown("**🟢 Impulsar participación**")
                for _, f in tabla.tail(5).iloc[::-1].iterrows():
                    st.write(f"- **{f['Oficina']}** · {de_cada_10(100 - f['Prob. demanda alta (%)'])} apuntan a demanda baja")

        st.markdown("**Probabilidad de demanda alta por oficina**")
        st.bar_chart(tabla.set_index("Oficina")["Prob. demanda alta (%)"])
        st.caption("Barras altas = más probable que la oficina necesite reforzarse.")
        st.markdown("**Tabla completa**")
        st.dataframe(
            tabla,
            hide_index=True,
            column_config={
                "Prob. demanda alta (%)": st.column_config.ProgressColumn(
                    "Prob. demanda alta (%)", format="%.0f%%", min_value=0, max_value=100
                ),
                "Servicios deportivos": st.column_config.NumberColumn(format="%d"),
                "Veces la oficina típica": st.column_config.NumberColumn(
                    format="%.1f", help="2.0 significa que tiene el doble de servicios deportivos que la oficina típica."
                ),
            },
        )
        st.caption(
            "La **prioridad** combina el historial de cada oficina con sus cifras, por eso puede diferir de la columna "
            "**Este año** (lo que realmente pasó ese año frente a la oficina típica)."
        )
        st.download_button(
            "⬇️ Descargar este resumen (CSV)",
            tabla.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"resumen_nacional_{anio_ref}.csv",
            mime="text/csv",
        )

        st.markdown("### 🤖 Plan de coordinación nacional")
        st.caption("La IA redacta un plan con prioridades, responsables y plazos a partir de este resumen.")
        if st.button("Generar plan de coordinación nacional", key="plan_nacional"):
            top = "; ".join(f"{f['Oficina']} ({f['Prob. demanda alta (%)']:.0f} %)" for _, f in tabla.head(5).iterrows())
            bajo = "; ".join(f"{f['Oficina']} ({100 - f['Prob. demanda alta (%)']:.0f} %)" for _, f in tabla.tail(5).iterrows())
            cuenta = H.groupby("oficina")["razon_real"].count()
            mejores = H.groupby("oficina")["razon_real"].mean()[cuenta >= 8].sort_values(ascending=False).head(3).index.tolist()
            linea_clima = ""
            clima_plan = obtener_clima()
            if clima_plan is not None:
                rc = resumen_clima(clima_plan)
                calor = ", ".join(rc[rc["calor"] > 0]["Oficina"].tolist()[:6]) or "ninguna"
                lluvia = ", ".join(rc[rc["lluvia"] > 0]["Oficina"].tolist()[:6]) or "ninguna"
                linea_clima = (
                    f"\n- Clima de los próximos 7 días: oficinas con calor extremo algún día: {calor}; "
                    f"con lluvia probable algún día: {lluvia}."
                )
            linea_inst = ""
            if INST is not None:
                ti_plan = tabla_instalaciones(INST)
                bajo_plan = float(ti_plan["por_100mil"].quantile(0.25))
                rojas_plan = tabla[tabla["Prob. demanda alta (%)"] >= 65][["Oficina"]].copy()
                rojas_plan["clave"] = rojas_plan["Oficina"].map(CLAVE_ENTIDAD)
                rojas_plan = rojas_plan.merge(ti_plan[["clave", "por_100mil"]], on="clave", how="left")
                pocas_plan = rojas_plan[rojas_plan["por_100mil"] <= bajo_plan]["Oficina"].tolist()
                linea_inst = (
                    f"\n- Oficinas con demanda alta que están entre el 25 % de estados con menos instalaciones deportivas por "
                    f"habitante ({bajo_plan:.0f} o menos por cada 100 mil habitantes, según el directorio DENUE de INEGI): "
                    f"{', '.join(pocas_plan[:8]) or 'ninguna'}."
                )
            usuario = f"""Panorama de servicios deportivos del ISSSTE en {anio_ref} (modelo de Machine Learning):
- Oficinas analizadas: {len(tabla)}; con demanda alta: {n_alta}.
- Oficinas donde reforzar primero (probabilidad de demanda alta): {top}.
- Oficinas donde impulsar la participación (el porcentaje es la probabilidad de que su demanda sea BAJA, es decir, que quede por debajo de la oficina típica del país; NO es probabilidad de aumento): {bajo}.
- Oficinas con mejor desempeño histórico (referentes de buenas prácticas): {', '.join(mejores)}.
- Servicios deportivos de la oficina típica del país: {mediana_ref:,.0f}.{linea_clima}{linea_inst}

Redacta en Markdown, en máximo 320 palabras, un plan para quien coordina el deporte a nivel nacional:
1. **Panorama:** qué muestra el mapa nacional.
2. **Prioridades de refuerzo:** 3 acciones con responsable y plazo (por ejemplo instalaciones, horarios, entrenadores).
3. **Coordinación entre oficinas:** cómo compartir buenas prácticas de las oficinas referentes hacia las de demanda baja.
4. **Indicadores de seguimiento:** 2 métricas.
5. **Impacto social esperado** en derechohabientes, pensionados y jubilados."""
            mostrar_groq(lambda k: consulta_groq(k, SISTEMA_GROQ, usuario, 1500))

# =============================== REVISAR UNA OFICINA ===========================
with tab_eval:
    st.subheader(f"Revisar a {oficina} ({anio_ref})")
    st.caption(
        "**Paso 1:** confirma las cifras (vienen de los datos oficiales; puedes cambiarlas para probar otro caso). "
        "**Paso 2:** presiona el botón."
    )
    aviso_datos_incompletos(anio_ref)
    c1, c2 = st.columns(2)
    fomento = c1.number_input(
        ET_FOMENTO,
        min_value=0,
        value=valor_hist(anio_ref, FOMENTO),
        step=10,
        key=f"ev_fom_{oficina}_{anio_ref}",
        help="Cuántas actividades de fomento deportivo se dieron a pensionados y jubilados ese año.",
    )
    dep_anterior = c2.number_input(
        ET_ANTERIOR,
        min_value=0,
        value=valor_hist(anio_ref - 1, OBJETIVO),
        step=10,
        key=f"ev_ant_{oficina}_{anio_ref}",
        help="Cuántos servicios deportivos se dieron a derechohabientes el año anterior.",
    )
    real = valor_hist(anio_ref, OBJETIVO)
    k1, k2, k3 = st.columns(3)
    k1.metric("Servicios deportivos ese año (real)", f"{real:,.0f}" if real else "sin dato")
    k2.metric("Oficina típica del país", f"{mediana_ref:,.0f}")
    k3.metric("Esta oficina vs. la típica", f"{real / mediana_ref:.1f} veces" if real and mediana_ref else "—")

    if st.button("🔍 Revisar esta oficina", type="primary", key="evaluar"):
        p_alta, _ = estimar(oficina, anio_ref, fomento, dep_anterior)
        alta = p_alta >= 50
        emo, corto, accion = semaforo(p_alta)
        prob_mostrada = p_alta if alta else 100 - p_alta
        with st.container(border=True):
            if alta:
                st.warning(f"{emo} **Demanda ALTA** de servicios deportivos — {de_cada_10(prob_mostrada)} ({prob_mostrada:.0f} %)")
            else:
                st.success(f"{emo} **Demanda BAJA** de servicios deportivos — {de_cada_10(prob_mostrada)} ({prob_mostrada:.0f} %)")
            st.write(f"**Qué hacer:** {accion}")
            st.caption(f"Confianza del modelo: {confianza(p_alta)}.")
            st.progress(min(max(p_alta / 100, 0.0), 1.0), text="Probabilidad de demanda alta")

        st.markdown("### 🤖 Recomendaciones de la IA")
        usuario = f"""Un modelo de Machine Learning evaluó la oficina de representación **{oficina}** del ISSSTE
con cifras de referencia del año {anio_ref}:
- Servicios deportivos a derechohabientes el año anterior: {dep_anterior:,.0f}
- Actividades de fomento deportivo para pensionados y jubilados: {fomento:,.0f}
- Servicios deportivos de la oficina típica del país ese año: {mediana_ref:,.0f}
- Diagnóstico del modelo: demanda de servicios deportivos {'ALTA' if alta else 'BAJA'} (probabilidad {prob_mostrada:.0f} %)

Redacta en Markdown, en máximo 280 palabras, para la persona que coordina el deporte:
1. **Diagnóstico:** qué significa este resultado para la oficina.
2. **Plan de acción (3 acciones):** concretas y aplicables (horarios, instalaciones deportivas, entrenadores, actividades).
3. **Impacto social esperado:** a quiénes beneficia (derechohabientes, pensionados y jubilados) y cómo.
4. **Indicador de seguimiento:** una métrica para medir si el plan funciona."""
        mostrar_groq(lambda k: consulta_groq(k, SISTEMA_GROQ, usuario))

# =============================== QUE HA FUNCIONADO =============================
with tab_hist:
    st.subheader("Qué ha funcionado mejor (2013 a 2025)")
    st.caption("Cada oficina se compara con la oficina típica de su año, para que los años sean comparables (antes y después de 2020).")
    conteo = H.groupby("oficina")["razon_real"].count()  # solo oficinas con historia suficiente
    prom = H.groupby("oficina")["razon_real"].mean()[conteo >= 8].sort_values(ascending=False)
    ultimo_completo = 2024
    d21 = H[H["anio"] == 2021][OBJETIVO].sum()
    d24 = H[H["anio"] == ultimo_completo][OBJETIVO].sum()
    f24 = H[H["anio"] == ultimo_completo][FOMENTO].sum()
    h1, h2, h3 = st.columns(3)
    h1.metric("Mejor desempeño histórico", prom.index[0], f"{prom.iloc[0]:.1f} veces la oficina típica")
    h2.metric(f"Servicios deportivos en {ultimo_completo}", f"{d24:,.0f}", f"{(d24 / d21 - 1) * 100:+.0f} % vs 2021")
    h3.metric(f"Fomento deportivo (pensionados) en {ultimo_completo}", f"{f24:,.0f}")

    st.markdown("**Oficinas que mejor lo han hecho** (promedio de veces la oficina típica)")
    st.bar_chart(prom.head(15))
    ca, cb = st.columns(2)
    with ca:
        st.markdown("**Deporte para derechohabientes y para pensionados** (total nacional)")
        vol = H[H["anio"] >= 2021].groupby("anio")[[OBJETIVO, FOMENTO]].sum()
        vol.columns = ["Derechohabientes", "Pensionados y jubilados"]
        vol.index = vol.index.astype(str)
        st.bar_chart(vol)
        st.caption("2025 parece incompleto en los datos oficiales.")
    with cb:
        st.markdown(f"**Recuperación tras 2020** (2021 → {ultimo_completo})")
        a = H[H["anio"] == 2021].set_index("oficina")[OBJETIVO]
        b = H[H["anio"] == ultimo_completo].set_index("oficina")[OBJETIVO]
        a = a[a >= 100]  # evita bases minimas que inflan el porcentaje
        rec = ((b / a - 1) * 100).dropna().sort_values(ascending=False)
        st.bar_chart(rec.head(12).rename("Variación (%)"))
        st.caption("Oficinas que más crecieron (en %); solo las que tenían al menos 100 servicios en 2021.")
    st.markdown("**Servicios deportivos de la oficina típica, por año**")
    serie = pd.Series({str(a): v for a, v in sorted(paquete["mediana_objetivo"].items())}, name="Oficina típica")
    st.line_chart(serie)
    st.caption("Desde 2020 las cifras oficiales bajan con fuerza (2016 sin dato).")

# =============================== REAL VS SIMULADO ==============================
with tab_sim:
    st.subheader("Datos reales vs. simulados")
    st.write(
        "**Real** = el dato oficial. **Simulado** = lo que el modelo estima para ese mismo dato sin haberlo visto. "
        "Si las dos líneas se parecen, el modelo entiende bien a la oficina."
    )
    s1, s2, s3 = st.columns(3)
    s1.metric("Acierto alta/baja", f"{MET['precision_fuera_de_muestra'] * 100:.0f} %", help="De cada 100 oficinas-año, en cuántas acierta si la demanda es alta o baja.")
    s2.metric("Qué tanto explica el volumen", f"{MET['r2_volumen'] * 100:.0f} %", help="R² del modelo de volumen.")
    s3.metric("Error típico", f"{MET['mae_razon']:.1f} veces la oficina típica", help="Cuánto se equivoca en promedio al estimar el volumen.")

    st.markdown(f"**{oficina}: real vs. simulado por año** (1.0 = la oficina típica)")
    comp = hist_of[["razon_real", "razon_sim"]].rename(columns={"razon_real": "Real", "razon_sim": "Simulado"})
    comp.index = comp.index.astype(str)
    st.line_chart(comp)

    st.markdown("**Todas las oficinas y años: real vs. simulado**")
    disp = H[["razon_real", "razon_sim"]].rename(columns={"razon_real": "Real", "razon_sim": "Simulado"})
    st.scatter_chart(disp, x="Real", y="Simulado")
    st.caption("Cada punto es una oficina en un año. Mientras más cerca de la diagonal, mejor estima el modelo.")

    st.markdown("### 🧪 Probar escenarios")
    st.write(f"¿Qué pasaría en **{oficina}** ({anio_ref}) si cambiaran estos datos? Mueve los controles y compara.")
    if anio_ref not in hist_of.index:
        st.info(f"{oficina} no tiene datos oficiales en {anio_ref}. Elige otro año u otra oficina en la barra lateral.")
    else:
        base_fom = valor_hist(anio_ref, FOMENTO)
        base_ant = valor_hist(anio_ref - 1, OBJETIVO)
        k1, k2 = st.columns(2)
        d_fom = k1.slider("Cambio en el fomento deportivo para pensionados", -50, 200, 0, 10, format="%d %%", key="sim_fom")
        d_ant = k2.slider("Cambio en los servicios deportivos del año previo", -50, 200, 0, 10, format="%d %%", key="sim_ant")
        p_base, s_base = estimar(oficina, anio_ref, base_fom, base_ant)
        p_esc, s_esc = estimar(oficina, anio_ref, base_fom * (1 + d_fom / 100), base_ant * (1 + d_ant / 100))
        real = valor_hist(anio_ref, OBJETIVO)
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Servicios deportivos reales", f"{real:,.0f}")
        r2.metric("Estimado (sin cambios)", f"{s_base:,.0f}")
        r3.metric("Estimado (con tus cambios)", f"{s_esc:,.0f}", f"{s_esc - s_base:+,.0f}")
        r4.metric("Prob. demanda alta", f"{p_esc:.0f} %", f"{p_esc - p_base:+.1f} puntos")
        graf = pd.DataFrame({"Servicios deportivos": [real, s_base, s_esc]}, index=["Real", "Estimado sin cambios", "Estimado con cambios"])
        st.bar_chart(graf)
        st.caption("El modelo detecta **asociaciones**, no causas: úsalo para explorar, no para prometer resultados.")

# =============================== CLIMA DE LA SEMANA ============================
with tab_clima:
    st.subheader("Clima de los próximos 7 días")
    st.caption(
        "Sirve para **programar actividades deportivas al aire libre**. Datos en vivo de Open-Meteo para la ciudad "
        "principal de cada oficina; se actualizan cada hora."
    )
    clima = obtener_clima()
    if clima is None:
        st.warning(
            "⚠️ No se pudo consultar el clima en este momento. Intenta de nuevo en unos minutos; el resto de la "
            "herramienta sigue funcionando."
        )
    else:
        rc = resumen_clima(clima)
        w1, w2, w3 = st.columns(3)
        w1.metric("✅ Oficinas con semana buena", int((rc["Días buenos (de 7)"] >= 5).sum()), help="5 o más días buenos para el aire libre.")
        w2.metric("🌡️ Con calor extremo algún día", int((rc["calor"] > 0).sum()), help="Máxima de 35 °C o más.")
        w3.metric("🌧️ Con lluvia probable algún día", int((rc["lluvia"] > 0).sum()), help="60 % o más de probabilidad de lluvia.")

        if prioridades is not None:
            rojas = prioridades[prioridades["Prob. demanda alta (%)"] >= 65]["Oficina"]
            cruce = rc[rc["Oficina"].isin(rojas)].sort_values("Días buenos (de 7)", ascending=False)
            st.markdown(f"**🔴 Oficinas que conviene reforzar ({anio_ref}) y qué tal estará el clima**")
            if cruce.empty:
                st.info("No hay oficinas con prioridad de refuerzo para el año elegido.")
            else:
                st.dataframe(
                    cruce[["Oficina", "Ciudad", "Días buenos (de 7)", "Recomendación"]],
                    hide_index=True,
                    column_config={
                        "Días buenos (de 7)": st.column_config.ProgressColumn("Días buenos (de 7)", format="%d", min_value=0, max_value=7)
                    },
                )

        st.markdown("**Todas las oficinas**")
        st.dataframe(
            rc.drop(columns=["calor", "lluvia"]).sort_values("Días buenos (de 7)", ascending=False),
            hide_index=True,
            column_config={
                "Días buenos (de 7)": st.column_config.ProgressColumn("Días buenos (de 7)", format="%d", min_value=0, max_value=7),
                "Máx. (°C)": st.column_config.NumberColumn(format="%.0f"),
                "Mín. (°C)": st.column_config.NumberColumn(format="%.0f"),
                "Prob. lluvia máx. (%)": st.column_config.NumberColumn(format="%.0f"),
            },
        )

        det = clima[clima["oficina"] == oficina].copy()
        if not det.empty:
            ciudad_det = det["ciudad"].iloc[0]
            titulo_det = oficina if ciudad_det == oficina else f"{oficina} ({ciudad_det})"
            dias_es = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
            det["día"] = det["fecha"].map(lambda f: f"{f:%m-%d} {dias_es[f.weekday()]}")  # mes-dia ordena bien
            det = det.set_index("día")
            st.markdown(f"**{titulo_det}: temperatura y lluvia por día**")
            tcol, lcol = st.columns(2)
            tcol.line_chart(det[["tmax", "tmin"]].rename(columns={"tmax": "Máxima (°C)", "tmin": "Mínima (°C)"}))
            if det["p_lluvia"].max() <= 0:
                lcol.success("☀️ Sin lluvia esperada en los próximos 7 días.")
            else:
                lcol.bar_chart(det["p_lluvia"].rename("Probabilidad de lluvia (%)"))
        st.caption("Calor extremo: 35 °C o más · Lluvia probable: 60 % o más · Frío intenso: 3 °C o menos.")

# =============================== INSTALACIONES DEPORTIVAS ======================
if tab_inst is not None:
    with tab_inst:
        st.subheader("Instalaciones deportivas por estado")
        fecha_inst = str(INST["fecha_consulta"].iloc[0]) if "fecha_consulta" in INST.columns else ""
        st.caption(
            "Gimnasios, centros de acondicionamiento físico y clubes deportivos, **públicos y privados**, según el directorio "
            f"DENUE de INEGI (consulta del {fecha_inst}). Es un directorio de unidades económicas: puede no incluir parques, "
            "canchas o espacios que no estén registrados así."
        )
        ti = tabla_instalaciones(INST)
        mediana_100 = float(ti["por_100mil"].median())
        i1, i2, i3 = st.columns(3)
        i1.metric("Instalaciones en el país", f"{ti['total'].sum():,.0f}")
        i2.metric("Por cada 100 mil habitantes (estado típico)", f"{mediana_100:,.0f}")
        i3.metric("Públicas del total", f"{ti['publicas'].sum() / max(ti['total'].sum(), 1) * 100:.0f} %")

        ent = CLAVE_ENTIDAD.get(oficina)
        fila = ti[ti["clave"] == ent]
        if not fila.empty:
            f = fila.iloc[0]
            lugar = int((ti["por_100mil"] > f["por_100mil"]).sum()) + 1
            nombre_ent = oficina if f["entidad"] == oficina else f"{oficina} ({f['entidad']})"
            st.info(
                f"**{nombre_ent}**: **{f['total']:,.0f}** instalaciones, **{f['por_100mil']:,.0f}** por cada 100 mil "
                f"habitantes: lugar {lugar} de {len(ti)} entre los estados."
            )

        st.markdown("**Instalaciones por cada 100 mil habitantes, por estado**")
        st.bar_chart(ti.set_index("entidad")["por_100mil"].sort_values(ascending=False).rename("Por 100 mil habitantes"))

        if prioridades is not None:
            rojas = prioridades[prioridades["Prob. demanda alta (%)"] >= 65][["Oficina"]].copy()
            rojas["clave"] = rojas["Oficina"].map(CLAVE_ENTIDAD)
            rojas = rojas.merge(ti[["clave", "entidad", "total", "por_100mil"]], on="clave", how="left")
            umbral_bajo = float(ti["por_100mil"].quantile(0.25))
            pocas = rojas[rojas["por_100mil"] <= umbral_bajo].sort_values("por_100mil")
            st.markdown(
                f"**🔴 Con demanda alta en {anio_ref} y pocas instalaciones** "
                f"(entre el 25 % de estados con menos: {umbral_bajo:.0f} o menos por cada 100 mil habitantes)"
            )
            if pocas.empty:
                st.success("Ninguna oficina con demanda alta está entre el 25 % de estados con menos instalaciones por habitante.")
            else:
                st.dataframe(
                    pocas[["Oficina", "entidad", "total", "por_100mil"]].rename(
                        columns={"entidad": "Estado", "total": "Instalaciones", "por_100mil": "Por 100 mil hab."}
                    ),
                    hide_index=True,
                    column_config={
                        "Instalaciones": st.column_config.NumberColumn(format="%d"),
                        "Por 100 mil hab.": st.column_config.NumberColumn(format="%.0f"),
                    },
                )
                st.caption("Son oficinas donde reforzar la oferta puede tener más efecto: mucha demanda y poca infraestructura.")

        mostrar = ti.rename(
            columns={"entidad": "Estado", "total": "Total", "clubes": "Clubes deportivos", "gimnasios": "Centros de acondicionamiento",
                     "publicas": "Públicas", "poblacion": "Población", "por_100mil": "Por 100 mil hab."}
        ).drop(columns=["clave"])
        st.markdown("**Tabla completa**")
        st.dataframe(
            mostrar.sort_values("Por 100 mil hab.", ascending=False),
            hide_index=True,
            column_config={
                "Población": st.column_config.NumberColumn(format="%d"),
                "Por 100 mil hab.": st.column_config.NumberColumn(format="%.0f"),
            },
        )

# =============================== INFORMACION TECNICA ===========================
with st.expander("📋 Información técnica: datos, modelos y confiabilidad"):
    st.markdown(
        f"- **Datos:** *Servicios culturales, sociales, deportivos y recreativos* del ISSSTE (datos.gob.mx, categoría Deporte), "
        f"**{MET['filas']} registros** de 2013 a 2025. **Solo se usan variables deportivas**: los servicios deportivos a "
        "derechohabientes, el fomento deportivo para pensionados y jubilados y la oficina. Se descartaron los servicios "
        "culturales, sociales y funerarios porque no son deportivos y no mejoraban la precisión.\n"
        f"- **Demanda alta o baja:** regresión logística. Acierta **{MET['precision_fuera_de_muestra'] * 100:.1f} %** con "
        f"validación cruzada y **{MET['precision_split'] * 100:.1f} %** en una sola división 80/20 ({MET['filas_prueba']} filas de prueba).\n"
        f"- **Volumen simulado:** regresión Ridge. Explica **{MET['r2_volumen'] * 100:.0f} %** de la variación (R² = "
        f"{MET['r2_volumen']:.2f}) y se equivoca en promedio **{MET['mae_razon']:.2f} veces la oficina típica**: sirve para ver "
        "tendencias, no cifras exactas.\n"
        "- Las cifras se comparan contra la oficina típica del año, porque los volúmenes bajaron mucho desde 2020.\n"
        "- Las estimaciones del resumen y del histórico son **fuera de muestra** (el modelo no vio ese dato al estimarlo).\n"
        "- Se omite *Issstehuixtla* de las vistas: es un centro recreativo con un dato aislado, no una oficina.\n"
        "- Es una herramienta de **apoyo a la decisión**: el modelo ve asociaciones, no causas."
    )
    st.markdown(
        "- **Clima:** [Open-Meteo](https://open-meteo.com) (API gratuita), pronóstico de 7 días en la ciudad principal de cada "
        "oficina; no entra al modelo, es una ayuda operativa para programar actividades al aire libre.\n"
        + (
            "- **Instalaciones:** directorio DENUE de INEGI (clases SCIAN 713941 a 713944) y población por estado de INEGI.\n"
            if INST is not None
            else ""
        )
    )
