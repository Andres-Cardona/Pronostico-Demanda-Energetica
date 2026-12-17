"""Pronostica la demanda de pasado mañana. Uso: python futuro.py"""
import json
from datetime import date, timedelta

import pandas as pd
import requests

import pronostico as p


def temperatura_futura() -> pd.DataFrame:
    """Pronóstico vigente de Open-Meteo para los días recientes y siguientes."""
    series = {}
    for nombre, (lat, lon) in p.CIUDADES.items():
        r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=60, params={
            "latitude": lat, "longitude": lon, "hourly": "temperature_2m", "models": "gfs_seamless",
            "timezone": "America/Bogota", "past_days": 14, "forecast_days": 4})
        r.raise_for_status()
        h = r.json()["hourly"]
        series[nombre] = pd.Series(h["temperature_2m"], index=pd.to_datetime(h["time"]), dtype=float)
    return pd.DataFrame(series)


def main():
    # Solo descarga lo que falta desde la última vez
    y = p.descargar(actualizar=True)
    temp = p.temperatura(actualizar=True).combine_first(temperatura_futura())

    objetivo = pd.Timestamp(date.today() + timedelta(days=2))
    ultimo = y.last_valid_index().normalize()
    h = (objetivo - ultimo).days
    y = y.reindex(pd.date_range(y.index[0], objetivo + pd.Timedelta("23h"), freq="h"))
    X = p.construir_variables(y, temp, p.nino(actualizar=True), h=h, estricto=False)
    cols = [c for c in X.columns if c not in ("y", "nivel", "roni")]
    conocido, nuevo = X[X["y"].notna()], X[X.index.normalize() == objetivo]
    if len(nuevo) != 24:
        raise SystemExit("Faltan datos recientes para construir el pronóstico.")

    def punto(train, test):
        m = p.modelo(loss="absolute_error").fit(train[cols], train["y"] / train["nivel"])
        return m.predict(test[cols]) * test["nivel"]

    # Error esperado: se mide a esta misma distancia en los últimos 90 días
    corte = ultimo - pd.Timedelta("90D")
    train, test = conocido[conocido.index < corte], conocido[conocido.index >= corte]
    pred = punto(train, test)
    bajo, alto = p.intervalo(train, test, cols)
    info = {"objetivo": str(objetivo.date()), "ultimo_dato": str(ultimo.date()), "horizonte": h,
            "mape": float(((pred - test["y"]).abs() / test["y"]).mean() * 100),
            "cobertura": float(test["y"].between(bajo, alto).mean() * 100)}

    bajo, alto = p.intervalo(conocido, nuevo, cols)
    p.SALIDA.mkdir(exist_ok=True)
    pd.DataFrame({"pronostico": punto(conocido, nuevo), "p10": bajo, "p90": alto}
                 ).rename_axis("t").to_csv(p.SALIDA / "futuro.csv")
    (p.SALIDA / "futuro.json").write_text(json.dumps(info))
    print(info)


if __name__ == "__main__":
    main()
