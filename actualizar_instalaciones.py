# ==============================================================================
# ACTUALIZAR INSTALACIONES DEPORTIVAS (DENUE de INEGI)
#
# Cuenta, por entidad federativa, los gimnasios, centros de acondicionamiento fisico y clubes
# deportivos (publicos y privados) del directorio DENUE, y agrega la poblacion de cada estado.
# Guarda el resultado en instalaciones_deportivas.csv, que la app lee (la app NO usa el token).
#
# Uso (una vez, en tu computadora):
#   1. Pide un token gratuito en https://www.inegi.org.mx/app/api/denue/tokenVerify/tokenverify.html
#      (documentacion: https://www.inegi.org.mx/servicios/api_denue.html)
#   2. En PowerShell:   $env:INEGI_TOKEN = "tu_token"
#                       python actualizar_instalaciones.py
#   3. Sube instalaciones_deportivas.csv al repositorio (el token NO se guarda en ningun archivo).
# ==============================================================================

import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

CARPETA = Path(__file__).resolve().parent
SALIDA = CARPETA / "instalaciones_deportivas.csv"
TOKEN = os.environ.get("INEGI_TOKEN", "").strip()

# Clases SCIAN de actividades deportivas (verificar contra el catalogo oficial del INEGI si se usa para tramites)
CLASES = {
    "713941": "Clubes deportivos (sector privado)",
    "713942": "Clubes deportivos (sector publico)",
    "713943": "Centros de acondicionamiento fisico (sector privado)",
    "713944": "Centros de acondicionamiento fisico (sector publico)",
}
ENTIDADES = {
    "01": "Aguascalientes", "02": "Baja California", "03": "Baja California Sur", "04": "Campeche", "05": "Coahuila",
    "06": "Colima", "07": "Chiapas", "08": "Chihuahua", "09": "Ciudad de Mexico", "10": "Durango", "11": "Guanajuato",
    "12": "Guerrero", "13": "Hidalgo", "14": "Jalisco", "15": "Estado de Mexico", "16": "Michoacan", "17": "Morelos",
    "18": "Nayarit", "19": "Nuevo Leon", "20": "Oaxaca", "21": "Puebla", "22": "Queretaro", "23": "Quintana Roo",
    "24": "San Luis Potosi", "25": "Sinaloa", "26": "Sonora", "27": "Tabasco", "28": "Tamaulipas", "29": "Tlaxcala",
    "30": "Veracruz", "31": "Yucatan", "32": "Zacatecas",
}
URL_DENUE = "https://www.inegi.org.mx/app/api/denue/v1/consulta/Cuantificar/{clase}/{entidad}/0/{token}"
URL_POBLACION = (
    "https://www.inegi.org.mx/app/api/indicadores/desarrolladores/jsonxml/INDICATOR/1002000001/es/{entidad}/false/BISE/2.0/{token}?type=json"
)


def extraer_total(datos):
    """Obtiene el numero de establecimientos de la respuesta de 'Cuantificar'. Falla con claridad si el formato es otro."""
    if isinstance(datos, dict):
        datos = [datos]
    if isinstance(datos, (int, float)):
        return int(datos)
    if isinstance(datos, list):
        if not datos:
            return 0  # sin establecimientos
        total, hallado = 0.0, False
        for fila in datos:
            if not isinstance(fila, dict):
                continue
            for clave, valor in fila.items():
                if any(s in clave.lower() for s in ("total", "cant", "cuant")):
                    try:
                        total += float(str(valor).replace(",", ""))
                        hallado = True
                    except ValueError:
                        pass
        if hallado:
            return int(total)
    raise ValueError(f"No se reconoce el formato de la respuesta: {json.dumps(datos, ensure_ascii=False)[:300]}")


def consultar(url):
    r = requests.get(url, timeout=40)
    r.raise_for_status()
    texto = r.text.strip()
    if "No autorizado" in texto:
        sys.exit("El token fue rechazado por INEGI ('No autorizado'). Revisa que lo copiaste completo.")
    return r.json()


def poblacion(entidad):
    """Poblacion mas reciente (2025) de la entidad, segun el indicador 1002000001 de INEGI."""
    datos = consultar(URL_POBLACION.format(entidad=entidad, token=TOKEN))
    obs = datos["Series"][0]["OBSERVATIONS"]
    ultimo = max(obs, key=lambda o: int(o["TIME_PERIOD"]))
    return int(round(float(ultimo["OBS_VALUE"]))), int(ultimo["TIME_PERIOD"])


def main():
    if not TOKEN:
        sys.exit("Falta el token. En PowerShell:  $env:INEGI_TOKEN = 'tu_token'   y vuelve a ejecutar.")
    filas, primera = [], True
    for entidad, nombre in ENTIDADES.items():
        pob, anio_pob = poblacion(entidad)
        for clase, descripcion in CLASES.items():
            datos = consultar(URL_DENUE.format(clase=clase, entidad=entidad, token=TOKEN))
            if primera:  # se muestra una vez la respuesta cruda, para verificar el formato la primera vez
                print("Primera respuesta de INEGI:", json.dumps(datos, ensure_ascii=False)[:300])
                primera = False
            total = extraer_total(datos)
            filas.append(
                {"clave": entidad, "entidad": nombre, "clase": clase, "descripcion": descripcion, "total": total,
                 "poblacion": pob, "anio_poblacion": anio_pob, "fecha_consulta": date.today().isoformat()}
            )
            time.sleep(0.2)
        print(f"{entidad} {nombre}: {sum(f['total'] for f in filas if f['clave'] == entidad):,} instalaciones")
    pd.DataFrame(filas).to_csv(SALIDA, index=False, encoding="utf-8")
    print(f"Listo: {SALIDA.name} ({len(filas)} filas). Sube este archivo al repositorio.")


if __name__ == "__main__":
    main()
