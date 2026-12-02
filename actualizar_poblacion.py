# ==============================================================================
# ACTUALIZAR POBLACION POR ESTADO (INEGI)
#
# Descarga la poblacion total de cada entidad federativa (indicador 1002000001 de INEGI, datos cada 5 anios:
# 2000, 2005, 2010, 2015, 2020 y 2025) y estima los anios intermedios por interpolacion lineal.
# Guarda poblacion_estados.csv, que la app usa para mostrar los servicios POR CADA 100 MIL HABITANTES.
# La app NO usa el token; solo lee el archivo.
#
# Uso (una vez, en tu computadora):
#   $env:INEGI_TOKEN = "tu_token"     (el mismo token de INEGI de actualizar_instalaciones.py)
#   python actualizar_poblacion.py
# ==============================================================================

import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

CARPETA = Path(__file__).resolve().parent
SALIDA = CARPETA / "poblacion_estados.csv"
TOKEN = os.environ.get("INEGI_TOKEN", "").strip()
URL = "https://www.inegi.org.mx/app/api/indicadores/desarrolladores/jsonxml/INDICATOR/1002000001/es/{entidad}/false/BISE/2.0/{token}?type=json"
ANIO_MIN, ANIO_MAX = 2013, 2025  # los anios del archivo de servicios deportivos

ENTIDADES = {
    "01": "Aguascalientes", "02": "Baja California", "03": "Baja California Sur", "04": "Campeche", "05": "Coahuila",
    "06": "Colima", "07": "Chiapas", "08": "Chihuahua", "09": "Ciudad de Mexico", "10": "Durango", "11": "Guanajuato",
    "12": "Guerrero", "13": "Hidalgo", "14": "Jalisco", "15": "Estado de Mexico", "16": "Michoacan", "17": "Morelos",
    "18": "Nayarit", "19": "Nuevo Leon", "20": "Oaxaca", "21": "Puebla", "22": "Queretaro", "23": "Quintana Roo",
    "24": "San Luis Potosi", "25": "Sinaloa", "26": "Sonora", "27": "Tabasco", "28": "Tamaulipas", "29": "Tlaxcala",
    "30": "Veracruz", "31": "Yucatan", "32": "Zacatecas",
}


def main():
    if not TOKEN:
        sys.exit("Falta el token. En PowerShell:  $env:INEGI_TOKEN = 'tu_token'   y vuelve a ejecutar.")
    filas = []
    for clave, nombre in ENTIDADES.items():
        r = requests.get(URL.format(entidad=clave, token=TOKEN), timeout=40)
        r.raise_for_status()
        obs = r.json()["Series"][0]["OBSERVATIONS"]
        puntos = {int(o["TIME_PERIOD"]): float(o["OBS_VALUE"]) for o in obs if o.get("OBS_VALUE") not in (None, "")}
        puntos = {a: v for a, v in puntos.items() if a >= 2000}
        if len(puntos) < 3:
            sys.exit(f"Datos insuficientes para {nombre}: {puntos}")
        anios_ref = sorted(puntos)
        for anio in range(ANIO_MIN, ANIO_MAX + 1):
            # interpolacion lineal entre los dos datos de INEGI mas cercanos
            valor = pd.Series(puntos).reindex(range(min(anios_ref), max(anios_ref) + 1)).interpolate().loc[anio]
            filas.append(
                {"clave": clave, "entidad": nombre, "anio": anio, "poblacion": int(round(valor)),
                 "tipo": "INEGI" if anio in puntos else "interpolada"}
            )
        print(f"{clave} {nombre}: {sorted(puntos)} -> {ANIO_MIN}-{ANIO_MAX}")
        time.sleep(0.2)
    pd.DataFrame(filas).to_csv(SALIDA, index=False, encoding="utf-8")
    print(f"Listo: {SALIDA.name} ({len(filas)} filas). Sube este archivo al repositorio.")


if __name__ == "__main__":
    main()
