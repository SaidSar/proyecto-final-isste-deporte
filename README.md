# Coordinación de Servicios Deportivos del ISSSTE

Proyecto final de ISOF CLASS (categoría **Deporte** de [datos.gob.mx](https://datos.gob.mx)).

Herramienta para el **área de servicios sociales y deportivos del ISSSTE**: permite **administrar y coordinar** lo
deportivo a nivel nacional, estima si una oficina de representación tendrá una demanda de servicios deportivos
**alta o baja**, revisa **qué ha funcionado mejor** en el histórico y compara datos **reales contra simulados**.
La **API de Groq** redacta recomendaciones y planes con enfoque social (derechohabientes, pensionados y jubilados).

## Qué incluye la app
| Pestaña | Para qué sirve |
|---|---|
| 🗺️ **Panel nacional** | Situación de todas las oficinas a la vez: probabilidad de demanda alta, prioridad (reforzar, monitorear o impulsar participación), ranking, descarga del reporte en CSV y un plan de coordinación nacional generado con Groq. |
| 🔍 **Evaluar oficina** | Predicción para una oficina con cifras editables, probabilidad (`predict_proba()`) y recomendaciones de Groq. |
| 📈 **Histórico: qué funciona** | Oficinas con mejor desempeño, volumen por tipo de servicio y recuperación después de 2020. |
| 🧪 **Real vs. simulado** | Series reales contra estimadas por el modelo (fuera de muestra) y un **simulador de escenarios** (¿qué pasa si cambian algunos servicios?). |

## Datos
- Conjunto oficial: *Servicios culturales, sociales, deportivos y recreativos ofrecidos por el ISSSTE*
  ([datos.gob.mx](https://www.datos.gob.mx/dataset/servicios_culturales_sociales_deportivos_recreativos)).
- 494 registros (2013 a 2025), 424 con dato de servicios deportivos. Los nombres de las oficinas se unificaron
  porque cambian de un año a otro.
- Las cifras bajan mucho desde 2020, por eso cada servicio se compara contra la **mediana nacional de su año**.
- Los datos de 2025 parecen incompletos (la mediana nacional cae a menos de la mitad frente a 2024).
- Se omite *Issstehuixtla* de las vistas: es un centro recreativo con un dato aislado, no una oficina.

## Modelos
- Entrada: oficina, 5 servicios (culturales, funerarios, sociales y de fomento deportivo para pensionados y
  jubilados) y los servicios deportivos del año anterior.
- **Demanda alta o baja** (regresión logística, `scikit-learn`):

| Medida | Resultado |
|---|---|
| `accuracy_score` con validación cruzada de 5 grupos (424 filas) | **83.0 %** |
| `accuracy_score` en una división 80/20 (85 filas de prueba) | 77.6 % |
| Modelo que siempre responde lo mismo | 51 % |

- **Volumen simulado** (regresión Ridge): explica **44 %** de la variación (R² = 0.44) y se equivoca en promedio
  0.68 veces la mediana nacional. Sirve para ver tendencias y explorar escenarios, no para cifras exactas.
- El modelo detecta **asociaciones**, no relaciones de causa. Con pocos datos, una sola división 80/20 varía; por eso
  se reporta también la validación cruzada.

## Archivos
- `entrenar.py`: limpieza con `pandas`, evaluación, entrenamiento y exportación de `modelo_demanda_deportiva.pkl`
  (clasificador y regresor) y de `historico_issste_limpio.csv` (con estimaciones fuera de muestra).
- `app.py`: dashboard en Streamlit (cuatro pestañas, `st.metric`, gráficas, `predict_proba()` y Groq).
- `servicios_cult_soc_dep_rec_issste2025.csv`: dataset oficial.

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
