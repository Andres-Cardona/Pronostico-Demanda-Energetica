"""Pronóstico horario de la demanda eléctrica del SIN colombiano (datos de XM).

Supuesto operativo: para pronosticar el día D solo se conocen datos hasta D-2,
por el rezago de publicación. Por eso ningún rezago es menor a 48 horas.
"""
from datetime import date, timedelta
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor

INICIO = date(2021, 1, 1)
CACHE = Path("data/demanda.csv")
SALIDA = Path("resultados")
MESES_PRUEBA = 12


def descargar(actualizar: bool = False) -> pd.Series:
    """Demanda real horaria en MWh. Con actualizar=True solo pide a XM los días recientes."""
    if actualizar or not CACHE.exists():
        from pydataxm.pydataxm import ReadDB
        api, fin, partes, desde = ReadDB(), date.today() - timedelta(days=1), [], INICIO
        if CACHE.exists():
            partes = [pd.read_csv(CACHE, parse_dates=["Date"])]
            # Se repiten 15 días porque XM completa o corrige datos recientes
            desde = partes[0]["Date"].max().date() - timedelta(days=15)
        for anio in range(desde.year, fin.year + 1):  # por año, para no saturar la API
            print(f"Descargando {anio}...")
            nuevo = api.request_data("DemaReal", "Sistema",
                                     max(desde, date(anio, 1, 1)), min(fin, date(anio, 12, 31)))
            if not nuevo.empty:
                nuevo["Date"] = pd.to_datetime(nuevo["Date"])
                partes.append(nuevo)
        CACHE.parent.mkdir(exist_ok=True)
        pd.concat(partes).drop_duplicates("Date", keep="last").sort_values("Date").to_csv(CACHE, index=False)

    df = pd.read_csv(CACHE, parse_dates=["Date"])
    horas = [f"Values_Hour{h:02d}" for h in range(1, 25)]
    largo = df.melt(id_vars="Date", value_vars=horas, var_name="hora", value_name="kwh")
    largo["t"] = largo["Date"] + pd.to_timedelta(largo["hora"].str[-2:].astype(int) - 1, unit="h")
    serie = largo.drop_duplicates("t").set_index("t")["kwh"].sort_index() / 1000
    serie = serie.asfreq("h")
    diaria = serie.resample("D").sum(min_count=24)
    tipica = diaria.rolling(28, min_periods=7).median()
    malos = diaria[diaria < 0.7 * tipica].index  # días que XM aún no tiene completos
    print("Días descartados:", [str(d.date()) for d in malos])
    serie[serie.index.normalize().isin(malos)] = np.nan
    return serie


CIUDADES = {"Bogota": (4.71, -74.07), "Medellin": (6.25, -75.57),
            "Cali": (3.45, -76.53), "Barranquilla": (10.97, -74.80)}


def temperatura(actualizar: bool = False) -> pd.DataFrame:
    """Temperatura por ciudad PRONOSTICADA 48 h antes (modelo GFS, vía Open-Meteo).

    Usar la observada sería fuga de información: el día anterior aún no se conoce.
    """
    cache = Path("data/temperatura_ciudades.csv")
    if actualizar or not cache.exists():
        fin, series, desde = date.today() - timedelta(days=3), {}, INICIO
        previo = None
        if cache.exists():
            previo = pd.read_csv(cache, parse_dates=["t"], index_col="t")
            desde = previo.index.max().date() - timedelta(days=15)
        for nombre, (lat, lon) in CIUDADES.items():
            print(f"Temperatura de {nombre}...")
            r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", timeout=300, params={
                "latitude": lat, "longitude": lon, "models": "gfs_seamless",
                "hourly": "temperature_2m_previous_day2", "timezone": "America/Bogota",
                "start_date": desde.isoformat(), "end_date": fin.isoformat()})
            r.raise_for_status()
            h = r.json()["hourly"]
            series[nombre] = pd.Series(h["temperature_2m_previous_day2"],
                                       index=pd.to_datetime(h["time"]), dtype=float)
        cache.parent.mkdir(exist_ok=True)
        tabla = pd.DataFrame(series)
        if previo is not None:
            tabla = tabla.combine_first(previo)  # lo nuevo tiene prioridad
        tabla.rename_axis("t").to_csv(cache)
    return pd.read_csv(cache, parse_dates=["t"], index_col="t")


def nino(actualizar: bool = False) -> pd.Series:
    """Índice RONI de NOAA, desplazado hasta cuando ya estaba publicado."""
    cache = Path("data/roni.txt")
    if actualizar or not cache.exists():
        r = requests.get("https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt", timeout=60)
        r.raise_for_status()
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(r.text)
    df = pd.read_csv(cache, sep=r"\s+")
    centro = {s: i for i, s in enumerate(
        "DJF JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ".split(), start=1)}
    mes = pd.to_datetime(dict(year=df["YR"], month=df["SEAS"].map(centro), day=1))
    # El trimestre centrado en el mes m se publica en m+2; se usa desde m+3
    return pd.Series(df["ANOM"].values, index=mes + pd.DateOffset(months=3))


def construir_variables(y: pd.Series, temp: pd.DataFrame, roni: pd.Series,
                        h: int = 2, estricto: bool = True) -> pd.DataFrame:
    """h: días entre el último dato conocido y el día que se pronostica."""
    X = pd.DataFrame({"y": y})
    t = X.index
    festivos = holidays.Colombia(years=range(t.year.min() - 1, t.year.max() + 2))
    dias = t.normalize()
    es_festivo = lambda d: np.array([x.date() in festivos for x in d], dtype=int)

    X["hora"], X["dia_semana"], X["mes"] = t.hour, t.dayofweek, t.month
    X["festivo"] = es_festivo(dias)
    X["vispera"] = es_festivo(dias + pd.Timedelta("1D"))
    X["post_festivo"] = es_festivo(dias - pd.Timedelta("1D"))

    # Nivel reciente: normalizar por él permite que los árboles sigan la tendencia
    semana = 7 * -(-h // 7)  # primer múltiplo de 7 días que ya se conoce
    X["nivel"] = y.shift(24 * h).rolling(168, min_periods=150 if estricto else 100).mean()
    for k in dict.fromkeys((24 * h, 24 * (h + 1), 24 * semana, 24 * (semana + 7))):
        X[f"rez_{k}"] = y.shift(k) / X["nivel"]
    X[f"festivo_rez{24 * semana}"] = X["festivo"].shift(24 * semana)
    for c in CIUDADES:
        X[f"temp_{c}"] = temp[c].reindex(t)
        X[f"temp24h_{c}"] = X[f"temp_{c}"].rolling(24, min_periods=20).mean()  # inercia térmica
        X[f"tempcambio_{c}"] = X[f"temp_{c}"] - temp[c].shift(168).reindex(t)
    X["roni"] = roni.reindex(t, method="ffill")
    # Para pronosticar el futuro "y" está vacía y los árboles toleran huecos en las pistas
    return X.dropna(subset=X.columns.drop("y") if estricto else ["nivel"])


TEMP = [f"{v}_{c}" for c in CIUDADES for v in ("temp", "temp24h", "tempcambio")]
VARIANTES = {"base": TEMP + ["roni"], "temp": ["roni"], "temp_nino": []}  # qué se excluye


def modelo(**kw):
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, min_samples_leaf=40, random_state=0, **kw)


def intervalo(train, test, cols):
    """Banda P10-P90 con calibración conforme sobre los últimos 90 días de train."""
    corte = train.index.max() - pd.Timedelta("90D")
    ajuste, calib = train[train.index <= corte], train[train.index > corte]
    q = {}
    for a in (0.1, 0.9):
        m = modelo(loss="quantile", quantile=a).fit(ajuste[cols], ajuste["y"] / ajuste["nivel"])
        q[a] = (m.predict(calib[cols]), m.predict(test[cols]))
    z = calib["y"] / calib["nivel"]
    margen = np.quantile(np.maximum(q[0.1][0] - z, z - q[0.9][0]), 0.8)
    return (q[0.1][1] - margen) * test["nivel"], (q[0.9][1] + margen) * test["nivel"]


def backtest(X: pd.DataFrame) -> pd.DataFrame:
    """Walk-forward mensual. Todas las variantes usan exactamente las mismas filas."""
    todas = [c for c in X.columns if c not in ("y", "nivel")]
    meses = X.index.to_period("M")
    resultados = []
    for mes in meses.unique()[-MESES_PRUEBA:]:
        train = X[X.index < mes.start_time - pd.Timedelta("1D")]
        test = X[meses == mes]
        objetivo = train["y"] / train["nivel"]
        r = pd.DataFrame({"real": test["y"], "ingenuo": test["rez_168"] * test["nivel"],
                          "festivo": test["festivo"], **{f"temp_{c}": test[f"temp_{c}"] for c in CIUDADES},
                          "roni": test["roni"]})

        def predecir(columnas, **kw):
            m = modelo(**kw).fit(train[columnas], objetivo)
            return m.predict(test[columnas]) * test["nivel"]

        for nombre, excluir in VARIANTES.items():
            r[nombre] = predecir([c for c in todas if c not in excluir], loss="absolute_error")
        r["p10"], r["p90"] = intervalo(train, test, [c for c in todas if c != "roni"])
        resultados.append(r)
        print(f"  {mes} listo")
    return pd.concat(resultados)


def reportar(r: pd.DataFrame) -> None:
    SALIDA.mkdir(exist_ok=True)
    r.rename_axis("t").to_csv(SALIDA / "predicciones.csv")
    filas = {}
    for col in ["ingenuo", *VARIANTES]:
        error = (r[col] - r["real"]).abs()
        ape = error / r["real"] * 100
        filas[col] = {"MAPE (%)": ape.mean(), "MAPE festivos (%)": ape[r["festivo"] == 1].mean(),
                      "MAE (MWh)": error.mean()}
    cobertura = r["real"].between(r["p10"], r["p90"]).mean() * 100
    texto = (f"{pd.DataFrame(filas).T.round(2).to_string()}\n\n"
             f"Cobertura P10-P90 (temp): {cobertura:.1f}% (ideal: 80%)\n")
    print(texto)
    (SALIDA / "metricas.txt").write_text(texto, encoding="utf-8")


if __name__ == "__main__":
    reportar(backtest(construir_variables(descargar(), temperatura(), nino())))
