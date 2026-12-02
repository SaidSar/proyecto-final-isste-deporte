# ==============================================================================
# COORDINACIÓN DE SERVICIOS DEPORTIVOS ISSSTE: MACHINE LEARNING + GROQ API
# Proyecto Final ISOF CLASS - datos.gob.mx (categoria Deporte)
# Usuario objetivo: area de servicios sociales y deportivos del ISSSTE.
#   Pestanas: panel nacional (administrar/coordinar), evaluar oficina,
#   historico (que funciona mejor) y real vs. simulado (con simulador de escenarios).
# ==============================================================================

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Coordinación de Servicios Deportivos ISSSTE", page_icon="🏅", layout="wide")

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
SERVICIOS = paquete["servicios"]
OBJETIVO = paquete["objetivo"]
ANTERIOR = paquete["anterior"]
MET = paquete["metricas"]
ETIQUETAS_TODAS = {**ETIQUETAS, OBJETIVO: "Servicios deportivos (derechohabientes)"}


# ------------------------------- Utilidades ------------------------------------
def obtener_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY")


def construir_entrada(oficina, anio_ref, valores, dep_anterior):
    """Convierte las cifras capturadas al mismo formato con el que se entrenaron los modelos."""
    fila = {"oficina": oficina}
    todos = {**valores, ANTERIOR: dep_anterior}
    for col in paquete["columnas_numericas"]:
        mediana = paquete["medianas"][col][anio_ref]
        fila[col] = float(np.log1p(max(todos[col], 0) / mediana))
    fila["tiene_dep_anterior"] = int(dep_anterior > 0)
    return pd.DataFrame([fila])[paquete["columnas_x"]]


def estimar(oficina, anio_ref, valores, dep_anterior):
    """Devuelve (probabilidad de demanda ALTA en %, servicios deportivos estimados)."""
    entrada = construir_entrada(oficina, anio_ref, valores, dep_anterior)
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
    "Eres un asesor experto en planeación y coordinación de servicios sociales, culturales y deportivos del ISSSTE "
    "(México). Escribes en español, claro y concreto, pensando en derechohabientes, pensionados y jubilados."
)


def mostrar_groq(generar):
    """Ejecuta una consulta a Groq mostrando el resultado o un aviso si falla (la app sigue funcionando)."""
    api_key = obtener_api_key()
    if not api_key:
        st.info("ℹ️ No hay clave de Groq configurada: se muestra solo el análisis de Machine Learning.")
        return
    try:
        with st.spinner("Generando con Groq..."):
            modelo_groq, texto = generar(api_key)
        st.caption(f"⚡ Generado con el modelo: `{modelo_groq}`")
        st.markdown(texto)
    except Exception as e:
        st.warning(
            "⚠️ No se pudo generar el texto con Groq (clave inválida, límite de peticiones o falla de red). "
            "El análisis de Machine Learning sigue siendo válido."
        )
        st.caption(f"Detalle técnico: {type(e).__name__}")


def prioridad(p_alta):
    if p_alta >= 65:
        return "🔴 Reforzar (demanda alta)"
    if p_alta <= 35:
        return "🟢 Impulsar participación (demanda baja)"
    return "🟡 Monitorear"


def aviso_datos_incompletos(anio):
    # solo el ultimo anio: ahi la caida si apunta a datos incompletos (la de 2020 fue la pandemia)
    med = paquete["mediana_objetivo"].get(int(anio))
    previa = paquete["mediana_objetivo"].get(int(anio) - 1)
    if int(anio) == max(paquete["mediana_objetivo"]) and med and previa and med < 0.5 * previa:
        st.warning(
            f"⚠️ Los datos de {anio} parecen **incompletos**: la mediana nacional cae a {med:,.0f} frente a "
            f"{previa:,.0f} el año anterior. Interpreten los resultados con cuidado."
        )


# ------------------------------- Encabezado ------------------------------------
st.title("🏅 Coordinación de Servicios Deportivos del ISSSTE")
st.write(
    "Herramienta para **administrar y coordinar la parte deportiva del ISSSTE**: muestra la situación de todas las "
    "oficinas, estima si su demanda de servicios deportivos será **alta o baja**, revisa qué ha funcionado mejor en el "
    "histórico y compara datos **reales contra simulados**. Combina **Machine Learning (scikit-learn)** con "
    "**Groq API** para generar recomendaciones con enfoque social."
)

with st.expander("ℹ️ Cómo funciona y qué tan confiable es"):
    st.markdown(
        f"- Datos oficiales: *Servicios culturales, sociales, deportivos y recreativos* del ISSSTE (datos.gob.mx, "
        f"categoría Deporte), **{MET['filas']} registros** de 2013 a 2025.\n"
        f"- **Demanda alta o baja:** regresión logística. Acierta **{MET['precision_fuera_de_muestra'] * 100:.1f} %** con "
        f"validación cruzada y **{MET['precision_split'] * 100:.1f} %** en una sola división 80/20 "
        f"({MET['filas_prueba']} filas de prueba).\n"
        f"- **Volumen simulado:** regresión Ridge. Explica **{MET['r2_volumen'] * 100:.0f} %** de la variación (R² = "
        f"{MET['r2_volumen']:.2f}) y se equivoca en promedio **{MET['mae_razon']:.2f} veces la mediana nacional**: sirve para "
        "ver tendencias, no cifras exactas.\n"
        "- Las cifras se comparan contra la mediana nacional del año, porque los volúmenes bajaron mucho desde 2020.\n"
        "- Las estimaciones del panel e histórico son **fuera de muestra** (el modelo no vio ese dato al estimarlo).\n"
        "- Se omite *Issstehuixtla* de las vistas: es un centro recreativo con un dato aislado, no una oficina.\n"
        "- Es una herramienta de **apoyo a la decisión**: el modelo ve asociaciones, no causas."
    )

st.sidebar.header("Filtros")
oficina = st.sidebar.selectbox("Oficina de representación", OFICINAS)
anios = paquete["anios_ref"]
anio_ref = int(st.sidebar.selectbox("Año de referencia", anios, index=len(anios) - 1))
st.sidebar.caption("El año de referencia aplica a todas las pestañas.")

hist_of = H[H["oficina"] == oficina].set_index("anio")
mediana_ref = paquete["mediana_objetivo"].get(anio_ref, float("nan"))


def valor_hist(anio, col):
    try:
        v = hist_of.loc[anio, col]
        return float(v) if pd.notna(v) else 0.0
    except KeyError:
        return 0.0


tab_panel, tab_eval, tab_hist, tab_sim = st.tabs(
    ["🗺️ Panel nacional", "🔍 Evaluar oficina", "📈 Histórico: qué funciona", "🧪 Real vs. simulado"]
)

# =============================== PANEL NACIONAL ================================
with tab_panel:
    st.subheader(f"Situación nacional {anio_ref}")
    aviso_datos_incompletos(anio_ref)
    d = H[H["anio"] == anio_ref].copy()
    if d.empty:
        st.info("No hay datos para el año seleccionado.")
    else:
        d["p_alta"] = d["prob_alta_oof"] * 100
        d["Prioridad"] = d["p_alta"].map(prioridad)
        tabla = d[["oficina", OBJETIVO, "mediana_nacional", "razon_real", "p_alta", "Prioridad"]].sort_values(
            "p_alta", ascending=False
        )
        tabla.columns = ["Oficina", "Servicios deportivos", "Mediana nacional", "Veces la mediana", "Prob. demanda alta (%)", "Prioridad"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Oficinas analizadas", f"{len(tabla)}")
        m2.metric("Con demanda ALTA", f"{int((tabla['Prob. demanda alta (%)'] >= 50).sum())}")
        m3.metric("Con demanda BAJA", f"{int((tabla['Prob. demanda alta (%)'] < 50).sum())}")
        m4.metric("Servicios deportivos (total)", f"{tabla['Servicios deportivos'].sum():,.0f}")

        cizq, cder = st.columns(2)
        with cizq:
            st.markdown("**🔴 Reforzar primero**")
            for _, f in tabla.head(5).iterrows():
                st.write(f"- **{f['Oficina']}** · {f['Prob. demanda alta (%)']:.0f} % de demanda alta")
        with cder:
            st.markdown("**🟢 Impulsar participación**")
            for _, f in tabla.tail(5).iloc[::-1].iterrows():
                st.write(f"- **{f['Oficina']}** · {100 - f['Prob. demanda alta (%)']:.0f} % de demanda baja")

        st.markdown("**Probabilidad de demanda alta por oficina**")
        st.bar_chart(tabla.set_index("Oficina")["Prob. demanda alta (%)"])
        st.dataframe(
            tabla,
            hide_index=True,
            column_config={
                "Prob. demanda alta (%)": st.column_config.ProgressColumn(
                    "Prob. demanda alta (%)", format="%.0f%%", min_value=0, max_value=100
                ),
                "Servicios deportivos": st.column_config.NumberColumn(format="%d"),
                "Mediana nacional": st.column_config.NumberColumn(format="%d"),
                "Veces la mediana": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        st.download_button(
            "⬇️ Descargar reporte (CSV)",
            tabla.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"panel_nacional_{anio_ref}.csv",
            mime="text/csv",
        )

        st.markdown("### 🤖 Plan de coordinación nacional (Groq API)")
        if st.button("Generar plan de coordinación nacional", key="plan_nacional"):
            top = "; ".join(f"{f['Oficina']} ({f['Prob. demanda alta (%)']:.0f} %)" for _, f in tabla.head(5).iterrows())
            bajo = "; ".join(f"{f['Oficina']} ({100 - f['Prob. demanda alta (%)']:.0f} %)" for _, f in tabla.tail(5).iterrows())
            cuenta = H.groupby("oficina")["razon_real"].count()
            mejores = (
                H.groupby("oficina")["razon_real"].mean()[cuenta >= 8].sort_values(ascending=False).head(3).index.tolist()
            )
            usuario = f"""Panorama de servicios deportivos del ISSSTE en {anio_ref} (modelo de Machine Learning):
- Oficinas analizadas: {len(tabla)}; con demanda alta: {int((tabla['Prob. demanda alta (%)'] >= 50).sum())}.
- Oficinas donde reforzar primero (prob. de demanda alta): {top}.
- Oficinas donde impulsar la participación (el porcentaje es la probabilidad de que su demanda sea BAJA, es decir, que quede por debajo de la mediana nacional; NO es probabilidad de aumento): {bajo}.
- Oficinas con mejor desempeño histórico (referentes de buenas prácticas): {', '.join(mejores)}.
- Mediana nacional de servicios deportivos por oficina: {mediana_ref:,.0f}.

Redacta en Markdown, en máximo 320 palabras, un plan para el área nacional que coordina lo deportivo:
1. **Panorama:** qué muestra el mapa nacional.
2. **Prioridades de refuerzo:** 3 acciones con responsable y plazo.
3. **Coordinación entre oficinas:** cómo compartir buenas prácticas de las oficinas referentes hacia las de demanda baja.
4. **Indicadores de seguimiento:** 2 métricas.
5. **Impacto social esperado** en derechohabientes, pensionados y jubilados."""
            mostrar_groq(lambda k: consulta_groq(k, SISTEMA_GROQ, usuario, 1500))

# =============================== EVALUAR OFICINA ===============================
with tab_eval:
    st.subheader(f"Evaluar a {oficina} ({anio_ref})")
    st.caption("Las cifras parten de los datos oficiales del año de referencia; puedes modificarlas para probar otros casos.")
    aviso_datos_incompletos(anio_ref)
    cols = st.columns(3)
    valores = {}
    for i, col in enumerate(SERVICIOS):
        valores[col] = cols[i % 3].number_input(
            ETIQUETAS[col], min_value=0.0, value=valor_hist(anio_ref, col), step=10.0, key=f"ev_{col}_{oficina}_{anio_ref}"
        )
    dep_anterior = cols[2].number_input(
        "Servicios deportivos (derechohab.), año previo",
        min_value=0.0,
        value=valor_hist(anio_ref - 1, OBJETIVO),
        step=10.0,
        key=f"ev_dep_ant_{oficina}_{anio_ref}",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Deportivos año anterior", f"{dep_anterior:,.0f}")
    c2.metric("Culturales (derechohab.)", f"{valores['serv_culturales_derechohab_publ']:,.0f}")
    c3.metric("Fomento deportivo pensionados", f"{valores['fome_deportivo_pensionados_jubl']:,.0f}")
    c4.metric("Mediana nacional deportivos", f"{mediana_ref:,.0f}")

    if st.button("🔍 Evaluar demanda y generar recomendaciones", type="primary", key="evaluar"):
        p_alta, _ = estimar(oficina, anio_ref, valores, dep_anterior)
        alta = p_alta >= 50
        st.subheader("📊 Diagnóstico del modelo predictivo")
        if alta:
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
        usuario = f"""Un modelo de Machine Learning evaluó la oficina de representación **{oficina}** del ISSSTE
con cifras de referencia del año {anio_ref}:
- Servicios deportivos del año anterior: {dep_anterior:,.0f}
- Servicios culturales (derechohabientes): {valores['serv_culturales_derechohab_publ']:,.0f}
- Fomento deportivo (pensionados y jubilados): {valores['fome_deportivo_pensionados_jubl']:,.0f}
- Mediana nacional de servicios deportivos ese año: {mediana_ref:,.0f}
- Diagnóstico del modelo: demanda de servicios deportivos {'ALTA' if alta else 'BAJA'} (probabilidad {p_alta if alta else 100 - p_alta:.0f} %)

Redacta en Markdown, en máximo 280 palabras:
1. **Diagnóstico:** qué significa este resultado para la oficina.
2. **Plan de acción (3 acciones):** concretas y aplicables por el área de servicios deportivos.
3. **Impacto social esperado:** a quiénes beneficia (derechohabientes, pensionados y jubilados) y cómo.
4. **Indicador de seguimiento:** una métrica para medir si el plan funciona."""
        mostrar_groq(lambda k: consulta_groq(k, SISTEMA_GROQ, usuario))

# =============================== HISTORICO =====================================
with tab_hist:
    st.subheader("Qué ha funcionado mejor (2013 a 2025)")
    st.caption("Cada oficina se mide contra la mediana nacional de su año, para que sean comparables antes y después de 2020.")
    # solo oficinas con historia suficiente (evita unidades con uno o dos datos sueltos)
    conteo = H.groupby("oficina")["razon_real"].count()
    prom = H.groupby("oficina")["razon_real"].mean()[conteo >= 8].sort_values(ascending=False)
    ultimo_completo = 2024
    tot = H[H["anio"] == ultimo_completo][[OBJETIVO] + SERVICIOS].sum()
    cortas = {
        OBJETIVO: "Deportivos",
        "serv_culturales_derechohab_publ": "Culturales",
        "serv_funerarios_derechohab_publ": "Funerarios",
        "serv_sociales_pensionados_jubl": "Sociales (pens.)",
        "fome_deportivo_pensionados_jubl": "Fomento deportivo",
        "serv_culturales_pensionados_jubl": "Culturales (pens.)",
    }
    mayor = cortas[tot.idxmax()]
    d21 = H[H["anio"] == 2021][OBJETIVO].sum()
    d24 = H[H["anio"] == ultimo_completo][OBJETIVO].sum()
    h1, h2, h3 = st.columns(3)
    h1.metric("Mejor desempeño histórico", prom.index[0], f"{prom.iloc[0]:.1f} veces la mediana")
    h2.metric(f"Servicio con más volumen ({ultimo_completo})", mayor)
    h3.metric(f"Servicios deportivos 2021 → {ultimo_completo}", f"{d24:,.0f}", f"{(d24 / d21 - 1) * 100:+.0f} % vs 2021")

    st.markdown("**Oficinas con mejor desempeño histórico** (promedio de veces la mediana nacional)")
    st.bar_chart(prom.head(15))
    ca, cb = st.columns(2)
    with ca:
        st.markdown("**Volumen nacional por tipo de servicio** (2021 a 2025)")
        vol = H[H["anio"] >= 2021].groupby("anio")[[OBJETIVO] + SERVICIOS].sum().rename(columns=ETIQUETAS_TODAS)
        vol.index = vol.index.astype(str)
        st.bar_chart(vol)
        st.caption("2025 parece incompleto en los datos oficiales.")
    with cb:
        st.markdown(f"**Recuperación tras 2020**: variación de servicios deportivos 2021 → {ultimo_completo}")
        a = H[H["anio"] == 2021].set_index("oficina")[OBJETIVO]
        b = H[H["anio"] == ultimo_completo].set_index("oficina")[OBJETIVO]
        a = a[a >= 100]  # evita bases minimas que inflan el porcentaje
        rec = ((b / a - 1) * 100).dropna().sort_values(ascending=False)
        st.bar_chart(rec.head(12).rename("Variación (%)"))
        st.caption("Oficinas con mayor crecimiento (en %); solo las que tenían al menos 100 servicios en 2021.")
    st.markdown("**Mediana nacional de servicios deportivos por año**")
    serie = pd.Series({str(a): v for a, v in sorted(paquete["mediana_objetivo"].items())}, name="Mediana nacional")
    st.line_chart(serie)
    st.caption("Desde 2020 las cifras oficiales bajan con fuerza (2016 sin dato).")

# =============================== REAL VS SIMULADO ==============================
with tab_sim:
    st.subheader("Gráficas reales vs. simuladas")
    s1, s2, s3 = st.columns(3)
    s1.metric("Acierto demanda alta/baja", f"{MET['precision_fuera_de_muestra'] * 100:.1f} %")
    s2.metric("R² del volumen simulado", f"{MET['r2_volumen']:.2f}")
    s3.metric("Error medio (veces la mediana)", f"{MET['mae_razon']:.2f}")
    st.caption(
        "**Real** = dato oficial. **Simulado** = lo que el modelo estima para ese mismo dato sin haberlo visto. "
        "Un valor de 1.0 equivale a la mediana nacional del año."
    )

    st.markdown(f"**{oficina}: real vs. simulado por año** (veces la mediana nacional)")
    comp = hist_of[["razon_real", "razon_sim"]].rename(columns={"razon_real": "Real", "razon_sim": "Simulado"})
    comp.index = comp.index.astype(str)
    st.line_chart(comp)

    st.markdown("**Todas las oficinas y años: real vs. simulado**")
    disp = H[["razon_real", "razon_sim"]].rename(columns={"razon_real": "Real", "razon_sim": "Simulado"})
    st.scatter_chart(disp, x="Real", y="Simulado")
    st.caption("Mientras más cerca de la diagonal, mejor estima el modelo.")

    st.markdown("### 🧪 Simulador de escenarios")
    st.write(
        f"¿Qué pasaría en **{oficina}** ({anio_ref}) si cambiaran algunos servicios? Mueve los controles y compara."
    )
    if anio_ref not in hist_of.index:
        st.info(f"{oficina} no tiene datos oficiales en {anio_ref}. Elige otro año u otra oficina en la barra lateral.")
    else:
        base_vals = {col: valor_hist(anio_ref, col) for col in SERVICIOS}
        base_ant = valor_hist(anio_ref - 1, OBJETIVO)
        k1, k2, k3 = st.columns(3)
        d_fom = k1.slider("Fomento deportivo (pensionados)", -50, 200, 0, 10, format="%d %%", key="sim_fom")
        d_cul = k2.slider("Servicios culturales (derechohab.)", -50, 200, 0, 10, format="%d %%", key="sim_cul")
        d_ant = k3.slider("Servicios deportivos del año previo", -50, 200, 0, 10, format="%d %%", key="sim_ant")
        esc_vals = dict(base_vals)
        esc_vals["fome_deportivo_pensionados_jubl"] = base_vals["fome_deportivo_pensionados_jubl"] * (1 + d_fom / 100)
        esc_vals["serv_culturales_derechohab_publ"] = base_vals["serv_culturales_derechohab_publ"] * (1 + d_cul / 100)
        esc_ant = base_ant * (1 + d_ant / 100)

        p_base, s_base = estimar(oficina, anio_ref, base_vals, base_ant)
        p_esc, s_esc = estimar(oficina, anio_ref, esc_vals, esc_ant)
        real = valor_hist(anio_ref, OBJETIVO)
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Servicios deportivos reales", f"{real:,.0f}")
        r2.metric("Simulado (base)", f"{s_base:,.0f}")
        r3.metric("Simulado (escenario)", f"{s_esc:,.0f}", f"{s_esc - s_base:+,.0f}")
        r4.metric("Prob. demanda alta", f"{p_esc:.0f} %", f"{p_esc - p_base:+.1f} pts")
        graf = pd.DataFrame({"Servicios deportivos": [real, s_base, s_esc]}, index=["Real", "Simulado base", "Simulado escenario"])
        st.bar_chart(graf)
        st.caption("El modelo detecta **asociaciones** entre servicios, no relaciones de causa: úsalo para explorar, no para prometer resultados.")
