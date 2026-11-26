# Planeador de Servicios Deportivos del ISSSTE

Proyecto final de ISOF CLASS (categoría **Deporte** de [datos.gob.mx](https://datos.gob.mx)).

Herramienta para el **área de servicios sociales y deportivos del ISSSTE**: estima si una oficina de
representación tendrá una demanda de servicios deportivos **alta o baja** frente a la mediana nacional de ese
año, y usa la **API de Groq** para redactar recomendaciones con enfoque social (derechohabientes, pensionados
y jubilados).

## Datos
- Conjunto oficial: *Servicios culturales, sociales, deportivos y recreativos ofrecidos por el ISSSTE*
  ([datos.gob.mx](https://www.datos.gob.mx/dataset/servicios_culturales_sociales_deportivos_recreativos)).
- 494 registros (2013 a 2025), 424 con dato de servicios deportivos. Los nombres de las oficinas se unificaron
  porque cambian de un año a otro (52 → 37 oficinas).
- Las cifras bajan mucho desde 2020, por eso cada servicio se compara contra la **mediana nacional de su año**.

## Modelo
- Entrada: oficina, 5 servicios (culturales, funerarios, sociales y de fomento deportivo para pensionados y
  jubilados) y los servicios deportivos del año anterior.
- Salida: demanda deportiva **alta (1)** o **baja (0)** frente a la mediana nacional del año.
- Regresión logística (`scikit-learn`).

| Medida | Resultado |
|---|---|
| `accuracy_score` con validación cruzada de 5 grupos (424 filas) | **83.0 %** |
| `accuracy_score` en una división 80/20 (85 filas de prueba) | 77.6 % |
| Modelo que siempre responde lo mismo | 51 % |

Con pocos datos, el resultado de una sola división 80/20 varía; por eso se reporta también la validación
cruzada.

## Archivos
- `entrenar.py`: limpieza con `pandas`, evaluación, entrenamiento y exportación de `modelo_demanda_deportiva.pkl`.
- `app.py`: dashboard en Streamlit (formulario, `st.metric`, gráficas, `predict_proba()` y Groq).
- `servicios_cult_soc_dep_rec_issste2025.csv`: dataset oficial.
- `historico_issste_limpio.csv`: datos limpios que usa la app para las gráficas.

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
sigue mostrando el diagnóstico de Machine Learning.
