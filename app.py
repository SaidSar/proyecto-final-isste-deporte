# ==============================================================================
# COORDINACIÓN DEL DEPORTE EN EL ISSSTE: MACHINE LEARNING + GROQ API
# Proyecto Final ISOF CLASS - datos.gob.mx (categoria Deporte)
# Usuario: la persona encargada de administrar y coordinar lo deportivo en el ISSSTE.
#   Pestanas: resumen nacional, revisar una oficina, que ha funcionado (historico)
#   y real vs. simulado (con simulador de escenarios).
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


# ------------------------------- Encabezado ------------------------------------
st.title("🏅 Coordinación del Deporte en el ISSSTE")
st.write(
    "Una herramienta para **la persona encargada de administrar y coordinar el deporte**: muestra cómo está cada oficina, "
    "avisa **dónde conviene reforzar o impulsar la participación** y sugiere qué hacer."
)

with st.expander("📖 ¿Cómo usar esta herramienta? (30 segundos)"):
    st.markdown(
        "1. **A la izquierda** elige la **oficina** y el **año** que quieres revisar.\n"
        "2. **Arriba** hay 4 pestañas:\n"
        "   - 🗺️ **Resumen nacional:** todas las oficinas con un semáforo de prioridad.\n"
        "   - 🔍 **Revisar una oficina:** el diagnóstico de una oficina y recomendaciones de la IA.\n"
        "   - 📈 **Qué ha funcionado:** el historial; qué oficinas lo han hecho mejor.\n"
        "   - 🧪 **Real vs. simulado:** compara los datos reales con los que estima el modelo y prueba escenarios.\n"
        "3. **Semáforo:** 🔴 reforzar · 🟡 monitorear · 🟢 impulsar la participación."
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


tab_panel, tab_eval, tab_hist, tab_sim = st.tabs(
    ["🗺️ Resumen nacional", "🔍 Revisar una oficina", "📈 Qué ha funcionado", "🧪 Real vs. simulado"]
)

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
            usuario = f"""Panorama de servicios deportivos del ISSSTE en {anio_ref} (modelo de Machine Learning):
- Oficinas analizadas: {len(tabla)}; con demanda alta: {n_alta}.
- Oficinas donde reforzar primero (probabilidad de demanda alta): {top}.
- Oficinas donde impulsar la participación (el porcentaje es la probabilidad de que su demanda sea BAJA, es decir, que quede por debajo de la oficina típica del país; NO es probabilidad de aumento): {bajo}.
- Oficinas con mejor desempeño histórico (referentes de buenas prácticas): {', '.join(mejores)}.
- Servicios deportivos de la oficina típica del país: {mediana_ref:,.0f}.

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
