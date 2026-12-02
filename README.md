# Coordinación del Deporte en el ISSSTE

Proyecto final de ISOF CLASS (categoría **Deporte** de [datos.gob.mx](https://datos.gob.mx)).

Herramienta para **la persona encargada de administrar y coordinar el deporte en el ISSSTE**: muestra cómo está cada
oficina, avisa **dónde conviene reforzar o impulsar la participación**, revisa **qué ha funcionado mejor** en el
histórico y compara datos **reales contra simulados**. La **API de Groq** redacta recomendaciones y planes con
enfoque social (derechohabientes, pensionados y jubilados).

## Qué incluye la app
| Pestaña | Para qué sirve |
|---|---|
| 🗺️ **Resumen nacional** | Todas las oficinas con un semáforo (🔴 reforzar · 🟡 monitorear · 🟢 impulsar participación), ranking, descarga en CSV y un plan de coordinación nacional generado con Groq. |
| 🔍 **Revisar una oficina** | Diagnóstico de una oficina con solo 2 cifras editables, probabilidad (`predict_proba()`), qué hacer y recomendaciones de Groq. |
| 📈 **Qué ha funcionado** | Oficinas con mejor desempeño, deporte para derechohabientes y para pensionados, y recuperación después de 2020. |
| 🧪 **Real vs. simulado** | Series reales contra estimadas por el modelo (fuera de muestra) y simulador de escenarios. |
| 🌦️ **Clima de la semana** | Pronóstico de 7 días por oficina (Open-Meteo, en vivo) para programar actividades al aire libre, cruzado con las oficinas que conviene reforzar. |
| 🏟️ **Instalaciones** | Gimnasios y clubes deportivos por estado (DENUE de INEGI), por cada 100 mil habitantes, cruzados con la demanda. Aparece cuando existe `instalaciones_deportivas.csv`. |

La interfaz usa lenguaje sencillo, pasos numerados, semáforos y ayudas contextuales.

## Datos
- Conjunto oficial: *Servicios culturales, sociales, deportivos y recreativos ofrecidos por el ISSSTE*
  ([datos.gob.mx](https://www.datos.gob.mx/dataset/servicios_culturales_sociales_deportivos_recreativos)).
- 494 registros (2013 a 2025), 424 con dato de servicios deportivos. Los nombres de las oficinas se unificaron
  porque cambian de un año a otro.
- **Solo se usan variables deportivas.** Los servicios culturales, sociales y funerarios del archivo se descartaron:
  no son deportivos y, al probarlos, no mejoraban la precisión (82.8 % con y sin ellos).
- Las cifras bajan mucho desde 2020, por eso cada oficina se compara con la **oficina típica de su año** (la mediana).
- Los datos de 2025 parecen incompletos (la mediana nacional cae a menos de la mitad frente a 2024).
- Se omite *Issstehuixtla* de las vistas: es un centro recreativo con un dato aislado, no una oficina.

## Modelos
- Entrada: oficina, fomento deportivo para pensionados y jubilados, y servicios deportivos del año anterior.
- **Demanda alta o baja** (regresión logística, `scikit-learn`):

| Medida | Resultado |
|---|---|
| `accuracy_score` con validación cruzada de 5 grupos (424 filas) | **83.5 %** |
| `accuracy_score` en una división 80/20 (85 filas de prueba) | 77.6 % |
| Modelo que siempre responde lo mismo | 51 % |

- **Volumen simulado** (regresión Ridge): explica **43 %** de la variación (R² = 0.43) y se equivoca en promedio
  0.69 veces la oficina típica. Sirve para ver tendencias y explorar escenarios, no para cifras exactas.
- El modelo detecta **asociaciones**, no relaciones de causa. Con pocos datos, una sola división 80/20 varía; por eso
  se reporta también la validación cruzada.

## Archivos
- `entrenar.py`: limpieza con `pandas`, evaluación, entrenamiento y exportación de `modelo_demanda_deportiva.pkl`
  (clasificador y regresor) y de `historico_issste_limpio.csv` (con estimaciones fuera de muestra).
- `app.py`: dashboard en Streamlit (cuatro pestañas, `st.metric`, gráficas, `predict_proba()` y Groq).
- `servicios_cult_soc_dep_rec_issste2025.csv`: dataset oficial.
- `actualizar_instalaciones.py`: consulta la API del DENUE y genera `instalaciones_deportivas.csv` (ver abajo).

## Datos externos
- **Clima:** [Open-Meteo](https://open-meteo.com), API gratuita y sin clave. No entra al modelo: es una ayuda operativa.
- **Instalaciones deportivas:** API del DENUE de INEGI (clases SCIAN 713941 a 713944) y población por estado del
  indicador 1002000001 de INEGI. Requieren un **token gratuito de INEGI**
  ([registro](https://www.inegi.org.mx/app/api/denue/tokenVerify/tokenverify.html)). El token **nunca se guarda en el
  repositorio**: se usa una vez en la computadora local y solo se sube el archivo resultante.

```powershell
$env:INEGI_TOKEN = "tu_token"
python actualizar_instalaciones.py
```

## Uso local
```bash
python -m pip install -r requirements.txt
python entrenar.py
python -m streamlit run app.py
```

## Clave de Groq
La clave **no está en el código**: se lee de `st.secrets["GROQ_API_KEY"]`. En local, crea
`.streamlit/secrets.toml` (ignorado por git):

```toml
GROQ_API_KEY = "tu_clave"
```

En Streamlit Community Cloud se agrega en *Advanced settings → Secrets*. Si la clave falta o es inválida, la app
sigue mostrando todo el análisis de Machine Learning.
