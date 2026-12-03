# Coordinación del Deporte en el ISSSTE

Proyecto final de ISOF CLASS (categoría **Deporte** de [datos.gob.mx](https://datos.gob.mx)).

Herramienta de **apoyo a la decisión** para quien coordina el deporte en el ISSSTE: muestra cómo está cada oficina,
señala **dónde conviene mirar primero** (revisar si alcanzan los recursos o investigar y promover la participación),
avisa cuando las señales **se contradicen** y propone **ideas para discutir** con la API de Groq. No sustituye el
criterio de quien coordina.

## Qué mide (y qué no)
- Mide la **actividad** deportiva: cuántos servicios deportivos da cada oficina frente a la **oficina típica** del
  país (la mediana de su año).
- **No** mide cuánta gente necesita o quiere hacer deporte, ni distingue entre poca oferta y poca participación.
- Las recomendaciones de la IA son ideas sin validar: no consideran costos ni capacidad.

## Qué incluye la app
| Pestaña | Para qué sirve |
|---|---|
| 🗺️ **Resumen nacional** | Todas las oficinas con un semáforo de actividad (🔴 alta · 🟡 seguimiento · 🔵 baja), lectura **por habitante**, avisos ⚠️ cuando el semáforo no coincide con el dato real o con la lectura por habitante, descarga en CSV e ideas de coordinación nacional generadas con Groq. |
| 🔍 **Revisar una oficina** | Diagnóstico de una oficina con solo 2 cifras editables, probabilidad (`predict_proba()`), qué mirar, lectura por habitante, avisos e ideas de Groq. |
| 📈 **Qué ha funcionado** | Oficinas con mejor desempeño, deporte para derechohabientes y para pensionados, y recuperación después de 2020. |
| 🧪 **Real vs. simulado** | Series reales contra estimadas por el modelo (fuera de muestra), comparación con una regla simple y simulador de escenarios. |
| 🌦️ **Clima de la semana** | Pronóstico de 7 días por oficina (Open-Meteo, en vivo) para programar actividades al aire libre. |
| 🏟️ **Instalaciones** | Gimnasios y clubes deportivos por estado (DENUE de INEGI), por cada 100 mil habitantes. |
| ℹ️ **Acerca de** | Quién hizo el proyecto (Said Sarmiento y Carlos Ponce), qué parte es trabajo propio y qué datos y herramientas son de terceros. |

## Equipo
Proyecto final de la materia **Cómputo en la Nube**, Universidad Autónoma de Occidente.

- **Said Sarmiento** · GitHub [SaidSar](https://github.com/SaidSar)
- **Carlos Ponce** · GitHub [Vikey471](https://github.com/Vikey471)

## Datos
- Conjunto oficial: *Servicios culturales, sociales, deportivos y recreativos ofrecidos por el ISSSTE*
  ([datos.gob.mx](https://www.datos.gob.mx/dataset/servicios_culturales_sociales_deportivos_recreativos)).
- 494 registros (2013 a 2025), 424 con dato de servicios deportivos. Los nombres de las oficinas se unificaron
  porque cambian de un año a otro.
- **Solo se usan variables deportivas.** Los servicios culturales, sociales y funerarios del archivo se descartaron:
  no son deportivos y, al probarlos, no mejoraban la precisión (82.8 % con y sin ellos).
- Las cifras bajan mucho desde 2020, por eso cada oficina se compara con la **oficina típica de su año**.
- Los datos de 2025 parecen incompletos (la mediana nacional cae a menos de la mitad frente a 2024).
- Se omite *Issstehuixtla* de las vistas: es un centro recreativo con un dato aislado, no una oficina.

## Modelos
- Entrada: oficina, fomento deportivo para pensionados y jubilados, y servicios deportivos del año anterior.
- **Actividad alta o baja** (regresión logística, `scikit-learn`):

| Medida | Resultado |
|---|---|
| `accuracy_score` con validación cruzada de 5 grupos (424 filas) | **83.5 %** |
| `accuracy_score` en una división 80/20 (85 filas de prueba) | 77.6 % |
| Regla simple «igual que el año anterior» (351 filas comparables) | 78.9 % (el modelo: 83.2 %) |
| Modelo que siempre responde lo mismo | 51 % |

- **Límite importante:** el modelo mejora a la regla simple solo en ~4 puntos; gran parte de lo que «sabe» es el
  historial de cada oficina. Por eso la app muestra avisos ⚠️ cuando el semáforo se contradice con el dato real del
  año o con la lectura por habitante.
- **Volumen simulado** (regresión Ridge): explica **43 %** de la variación (R² = 0.43) y se equivoca en promedio
  0.69 veces la oficina típica. Sirve para ver tendencias y explorar escenarios, no para cifras exactas.
- El modelo detecta **asociaciones**, no relaciones de causa. Con pocos datos, una sola división 80/20 varía; por eso
  se reporta también la validación cruzada.

## Archivos
- `entrenar.py`: limpieza con `pandas`, evaluación, entrenamiento y exportación de `modelo_demanda_deportiva.pkl`
  (clasificador y regresor) y de `historico_issste_limpio.csv` (con estimaciones fuera de muestra).
- `app.py`: dashboard en Streamlit (`st.metric`, gráficas, `predict_proba()` y Groq).
- `servicios_cult_soc_dep_rec_issste2025.csv`: dataset oficial.
- `actualizar_instalaciones.py` y `actualizar_poblacion.py`: consultan INEGI (ver abajo) y generan
  `instalaciones_deportivas.csv` y `poblacion_estados.csv`.

## Datos externos
- **Clima:** [Open-Meteo](https://open-meteo.com), API gratuita y sin clave. No entra al modelo: es una ayuda operativa.
- **Instalaciones deportivas:** API del DENUE de INEGI (clases SCIAN 713941 a 713944). Es un directorio de unidades
  económicas: casi todo son gimnasios privados y puede no incluir parques ni canchas.
- **Población por estado:** indicador 1002000001 de INEGI (datos cada 5 años; los años intermedios se estiman por
  interpolación). Se usa para los servicios **por cada 100 mil habitantes** (población total del estado, no solo
  derechohabientes; las 4 zonas de la CDMX y Oficinas Centrales se suman). Mientras no exista
  `poblacion_estados.csv`, la app usa la población de 2025 para todos los años.

Las consultas a INEGI requieren un **token gratuito**
([registro](https://www.inegi.org.mx/app/api/denue/tokenVerify/tokenverify.html)). El token **nunca se guarda en el
repositorio**: se usa una vez en la computadora local y solo se sube el archivo resultante.

```powershell
$env:INEGI_TOKEN = "tu_token"
python actualizar_instalaciones.py
python actualizar_poblacion.py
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
