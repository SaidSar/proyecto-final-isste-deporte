# ==============================================================================
# ENTRENAMIENTO: DEMANDA DE SERVICIOS DEPORTIVOS DEL ISSSTE POR OFICINA
# Proyecto Final ISOF CLASS - datos.gob.mx (categoria Deporte)
#
# Pregunta que responde el modelo:
#   "Dada una oficina de representacion del ISSSTE y su nivel de otros servicios,
#    su demanda de servicios deportivos estara POR ENCIMA o POR DEBAJO de la
#    mediana nacional de ese mismo anio?"
# ==============================================================================

import re
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

CARPETA = Path(__file__).resolve().parent
ARCHIVO_CSV = CARPETA / "servicios_cult_soc_dep_rec_issste2025.csv"
ARCHIVO_MODELO = CARPETA / "modelo_demanda_deportiva.pkl"
ARCHIVO_HISTORICO = CARPETA / "historico_issste_limpio.csv"

OBJETIVO = "serv_deportivos_derechohab_publ"
# Solo variables DEPORTIVAS. Los servicios culturales, sociales y funerarios del CSV se descartaron: no son deportivos
# y, al probarlos, no mejoraban la precision (82.8 % con y sin ellos).
SERVICIOS = [
    "fome_deportivo_pensionados_jubl",  # fomento deportivo para pensionados y jubilados
]
ANTERIOR = "dep_anterior"  # servicios deportivos de la misma oficina el anio previo
UMBRAL_PRECISION = 0.80


def normaliza_oficina(nombre):
    """Unifica los nombres de oficina, que cambian de un anio a otro en el CSV oficial."""
    n = str(nombre).strip()
    if re.search(r"reas Centrales", n, re.I) or n.startswith("Oficinas Centrales"):
        return "Oficinas Centrales"
    zona = re.search(r"(Norte|Sur|Oriente|Poniente)$", n)
    if zona and re.match(r"(Subdeleg|Delegacion|Regional)", n):
        return "CDMX " + zona.group(1)
    if re.match(r"Baja Calif(ornia)?\.? ?Norte", n) or n == "Baja California":
        return "Baja California"
    if re.match(r"Baja Calif(ornia)?\.? ?Sur", n):
        return "Baja California Sur"
    if n.startswith("Convive"):
        return "Convive CDMX"
    return n


# 1. Cargar el CSV oficial con pandas
print(f"1. Cargando '{ARCHIVO_CSV.name}'...")
try:
    df = pd.read_csv(ARCHIVO_CSV, encoding="utf-8")
except FileNotFoundError:
    sys.exit(f"Error: no se encontro '{ARCHIVO_CSV}'.")
except UnicodeDecodeError:
    df = pd.read_csv(ARCHIVO_CSV, encoding="latin-1")
print(f"   Registros leidos: {len(df)} | anios: {df['anio'].min()}-{df['anio'].max()}")

faltantes = [c for c in ["anio", "oficina_representacion", OBJETIVO] + SERVICIOS if c not in df.columns]
if faltantes:
    sys.exit(f"Error: faltan columnas en el CSV: {faltantes}")

# 2. Limpieza
df["oficina"] = df["oficina_representacion"].map(normaliza_oficina)
print(f"2. Limpieza: oficinas {df['oficina_representacion'].nunique()} -> {df['oficina'].nunique()} nombres unificados")
df = df.drop_duplicates(subset=["oficina", "anio"])

# servicios deportivos del anio anterior de cada oficina
previo = df[["oficina", "anio", OBJETIVO]].copy()
previo["anio"] += 1
df = df.merge(previo.rename(columns={OBJETIVO: ANTERIOR}), on=["oficina", "anio"], how="left")

# sin la variable objetivo no se puede entrenar (equivale a dropna sobre la etiqueta)
antes = len(df)
df = df.dropna(subset=[OBJETIVO]).copy()
print(f"   Filas sin dato de servicios deportivos eliminadas: {antes - len(df)} -> quedan {len(df)}")

# 3. Variable objetivo: 1 = la oficina esta por encima de la mediana nacional de SU anio
mediana_objetivo = df.groupby("anio")[OBJETIVO].median()
y = (df[OBJETIVO] > df["anio"].map(mediana_objetivo)).astype(int)
print(f"3. Objetivo: demanda ALTA = {y.mean() * 100:.0f}% | BAJA = {(1 - y.mean()) * 100:.0f}%")

# 4. Variables de entrada (X): cada servicio relativo a la mediana de su anio, en logaritmo.
#    Asi se elimina el cambio de escala que hubo a partir de 2020.
COLUMNAS_NUMERICAS = SERVICIOS + [ANTERIOR]
medianas = {c: df.groupby("anio")[c].median().dropna().to_dict() for c in COLUMNAS_NUMERICAS}
X = pd.DataFrame({"oficina": df["oficina"]})
for c in COLUMNAS_NUMERICAS:
    razon = df[c] / df["anio"].map(medianas[c])
    X[c] = np.log1p(razon.fillna(0))
X["tiene_dep_anterior"] = df[ANTERIOR].notna().astype(int)
COLUMNAS_X = ["oficina"] + COLUMNAS_NUMERICAS + ["tiene_dep_anterior"]


def crear_modelo():
    pre = ColumnTransformer([
        ("oficina", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["oficina"]),
        ("numericas", StandardScaler(), COLUMNAS_NUMERICAS + ["tiene_dep_anterior"]),
    ])
    return make_pipeline(pre, LogisticRegression(max_iter=2000))


def crear_regresor():
    """Estima el VOLUMEN de servicios deportivos (relativo a la mediana del anio): alimenta las graficas simuladas."""
    pre = ColumnTransformer([
        ("oficina", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["oficina"]),
        ("numericas", StandardScaler(), COLUMNAS_NUMERICAS + ["tiene_dep_anterior"]),
    ])
    return make_pipeline(pre, Ridge(alpha=1.0))


# 5. Evaluacion
print("4. Evaluando el modelo (RegresionLogistica)...")
cv = cross_val_score(crear_modelo(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="accuracy")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
precision_split = accuracy_score(y_test, crear_modelo().fit(X_train, y_train).predict(X_test))
# accuracy_score sobre predicciones fuera de muestra: cada fila se usa una vez como prueba
pred_cv = cross_val_predict(crear_modelo(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
precision_oof = accuracy_score(y, pred_cv)
base = max(y.mean(), 1 - y.mean())
print(f"   Precision division 80/20 (accuracy_score): {precision_split * 100:.1f}%  [{len(y_test)} filas de prueba]")
print(f"   Precision validacion cruzada 5 grupos:     {cv.mean() * 100:.1f}% (+-{cv.std() * 100:.1f})")
print(f"   accuracy_score con las {len(y)} filas (fuera de muestra): {precision_oof * 100:.1f}%")
print(f"   Referencia (modelo que siempre responde lo mismo): {base * 100:.0f}%")

# probabilidades fuera de muestra (mismas particiones) para el panel nacional
proba_oof = cross_val_predict(crear_modelo(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                              method="predict_proba")[:, list(np.unique(y)).index(1)]

# 5b. Modelo de volumen (regresion) para comparar series REALES vs SIMULADAS
y_reg = np.log1p(df[OBJETIVO] / df["anio"].map(mediana_objetivo))
pred_reg = cross_val_predict(crear_regresor(), X, y_reg, cv=KFold(5, shuffle=True, random_state=42))
r2_volumen = r2_score(y_reg, pred_reg)
mae_razon = mean_absolute_error(np.expm1(y_reg), np.expm1(pred_reg))
print(f"   Modelo de volumen (Ridge): R2={r2_volumen:.2f} | error medio = {mae_razon:.2f} veces la mediana nacional")

# Comparacion honesta: ¿el modelo mejora a la regla simple "igual que el anio anterior"?
_t = pd.DataFrame({"oficina": df["oficina"].values, "anio": df["anio"].values, "alta": y.values, "p": proba_oof})
_prev = _t[["oficina", "anio", "alta"]].copy()
_prev["anio"] += 1
_comp = _t.merge(_prev.rename(columns={"alta": "alta_prev"}), on=["oficina", "anio"], how="inner")
precision_regla_simple = float((_comp["alta_prev"] == _comp["alta"]).mean())
precision_modelo_comparable = float(((_comp["p"] >= 0.5).astype(int) == _comp["alta"]).mean())
print(f"   Regla simple 'igual que el anio anterior': {precision_regla_simple * 100:.1f}% vs modelo {precision_modelo_comparable * 100:.1f}% "
      f"({len(_comp)} filas comparables)")

if cv.mean() < UMBRAL_PRECISION:
    sys.exit("La precision promedio es menor a 80%. No se exporta el modelo.")

# 6. Entrenamiento final con todos los datos y exportacion
modelo = crear_modelo().fit(X, y)
regresor = crear_regresor().fit(X, y_reg)
nombres = modelo[:-1].get_feature_names_out()
pesos = pd.Series(modelo[-1].coef_[0], index=nombres).sort_values(key=abs, ascending=False)
print("5. Variables con mas peso en la prediccion (positivo = sube la demanda):")
for nombre, peso in pesos.head(6).items():
    print(f"   {nombre.split('__')[-1]:<40} {peso:+.2f}")

anios_ref = sorted(
    int(a) for a in mediana_objetivo.index
    if all(a in medianas[c] for c in COLUMNAS_NUMERICAS)
)
paquete = {
    "modelo": modelo,
    "regresor": regresor,
    "columnas_x": COLUMNAS_X,
    "columnas_numericas": COLUMNAS_NUMERICAS,
    "servicios": SERVICIOS,
    "anterior": ANTERIOR,
    "objetivo": OBJETIVO,
    "oficinas": sorted(df["oficina"].unique()),
    "medianas": medianas,
    "mediana_objetivo": {int(a): float(v) for a, v in mediana_objetivo.items()},
    "anios_ref": anios_ref,
    "metricas": {
        "precision_split": float(precision_split),
        "precision_cv": float(cv.mean()),
        "precision_fuera_de_muestra": float(precision_oof),
        "precision_regla_simple": precision_regla_simple,
        "precision_modelo_comparable": precision_modelo_comparable,
        "r2_volumen": float(r2_volumen),
        "mae_razon": float(mae_razon),
        "filas": int(len(df)),
        "filas_prueba": int(len(y_test)),
    },
}
joblib.dump(paquete, ARCHIVO_MODELO)
historico = df[["oficina", "anio", OBJETIVO, ANTERIOR] + SERVICIOS].copy()
mediana_anio = df["anio"].map(mediana_objetivo).values
historico["mediana_nacional"] = mediana_anio
historico["razon_real"] = df[OBJETIVO].values / mediana_anio
historico["razon_sim"] = np.expm1(pred_reg)  # estimada fuera de muestra
historico["servicios_sim"] = historico["razon_sim"] * mediana_anio
historico["prob_alta_oof"] = proba_oof
historico["alta_real"] = y.values
historico = historico.sort_values(["oficina", "anio"])
historico.to_csv(ARCHIVO_HISTORICO, index=False)
print(f"6. Exportado '{ARCHIVO_MODELO.name}' y '{ARCHIVO_HISTORICO.name}' ({len(historico)} filas, "
      f"{len(paquete['oficinas'])} oficinas, anios de referencia: {anios_ref})")
