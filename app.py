import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Demanda eléctrica en Colombia", page_icon="⚡", layout="wide")

# Cambia aquí la paleta
AZUL, CELESTE, VERDE, GRIS, ROJO = "#0B5FA5", "#A9CCE8", "#3C9D5D", "#333F4B", "#D1495B"
MODELOS = {"ingenuo": "Ingenuo", "base": "Calendario y rezagos",
           "temp": "+ temperatura", "temp_nino": "+ temperatura y El Niño"}


def eje_y(campo="MWh:Q"):
    return alt.Y(campo, scale=alt.Scale(zero=False))


def grafica_banda(datos, lineas):
    """datos con columnas t, p10, p90 y las de 'lineas' (columna: color)."""
    banda = alt.Chart(datos).mark_area(opacity=0.45, color=CELESTE).encode(
        x=alt.X("t:T", title=None), y=alt.Y("p10:Q", title="MWh", scale=alt.Scale(zero=False)), y2="p90:Q")
    largo = datos.melt("t", list(lineas), var_name="Serie", value_name="MWh")
    trazos = alt.Chart(largo).mark_line(strokeWidth=2).encode(
        x="t:T", y=eje_y(), tooltip=["t:T", "Serie:N", alt.Tooltip("MWh:Q", format=",.0f")],
        color=alt.Color("Serie:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(lineas), range=list(lineas.values()))))
    st.altair_chart(banda + trazos, width="stretch")


def grafica_error(tabla, titulo_x):
    largo = tabla.rename_axis("x").reset_index().melt("x", var_name="Modelo", value_name="MAPE (%)")
    st.altair_chart(alt.Chart(largo).mark_line(point=True).encode(
        x=alt.X("x:O", title=titulo_x), y="MAPE (%):Q",
        color=alt.Color("Modelo:N", legend=alt.Legend(orient="top", title=None),
                        scale=alt.Scale(domain=list(MODELOS.values()), range=[ROJO, GRIS, AZUL, VERDE])),
        tooltip=["x:O", "Modelo:N", alt.Tooltip("MAPE (%):Q", format=".2f")]), width="stretch")


def explicar(como_leer, metodo):
    a, b = st.columns(2)
    a.info(f"**Cómo leerlo**\n\n{como_leer}")
    b.success(f"**Cómo se hizo**\n\n{metodo}")


r = pd.read_csv("resultados/predicciones.csv", parse_dates=["t"], index_col="t")
ape = pd.DataFrame({n: (r[c] - r["real"]).abs() / r["real"] * 100 for c, n in MODELOS.items()})
cobertura = r["real"].between(r["p10"], r["p90"]).mean() * 100

st.title("⚡ ¿Cuánta energía consumirá Colombia?")
st.markdown(f"Pronóstico horario del Sistema Interconectado Nacional. Evaluado del "
            f"**{r.index.min():%d/%m/%Y}** al **{r.index.max():%d/%m/%Y}**. Fuente de demanda: XM.")
a, b, c, d = st.columns(4)
a.metric("Error del modelo (MAPE)", f"{ape['+ temperatura'].mean():.2f}%", help="Menor es mejor")
b.metric("Error del método ingenuo", f"{ape['Ingenuo'].mean():.2f}%", help="Repetir la semana anterior")
c.metric("Reducción del error", f"{(1 - ape['+ temperatura'].mean() / ape['Ingenuo'].mean()) * 100:.0f}%")
d.metric("Cobertura de la banda", f"{cobertura:.1f}%", help="Ideal: 80%")

uno, fut, dos, tres, cuatro = st.tabs(
    ["📈 Modelo", "🔮 Pasado mañana", "🔍 ¿Dónde falla?", "🌡️ Clima y El Niño", "📚 Glosario"])

with uno:
    explicar("La línea oscura corresponde al valor real y la azul a lo que el modelo habría pronosticado. \n\n"
             "La franja clara es la banda P10-P90: la línea real debería caer dentro unas 8 de cada 10 horas.",
             "Gradient boosting con calendario, festivos, demanda pasada y temperatura pronosticada. \n\n"
             "Cada mes se entrena solo con el pasado. La banda se calibra con los 90 días previos.")
    fin = r.index.max().date()
    rango = st.date_input("Periodo", (fin - pd.Timedelta("13D"), fin),
                          min_value=r.index.min().date(), max_value=fin)
    if len(rango) == 2:
        v = r.loc[str(rango[0]):str(rango[1])]
        grafica_banda(v.rename(columns={"real": "Real", "temp": "Pronóstico"}).reset_index()
                      [["t", "Real", "Pronóstico", "p10", "p90"]], {"Real": GRIS, "Pronóstico": AZUL})
        st.caption(f"En este periodo, la banda contuvo el "
                   f"{v['real'].between(v['p10'], v['p90']).mean():.0%} de las horas.")

with fut:
    if Path("resultados/futuro.json").exists():
        info = json.loads(Path("resultados/futuro.json").read_text())
        f = pd.read_csv("resultados/futuro.csv", parse_dates=["t"])
        st.subheader(f"Pronóstico para el {pd.Timestamp(info['objetivo']):%d/%m/%Y}")
        if pd.Timestamp(info["objetivo"]) < pd.Timestamp.today().normalize():
            st.warning("Esta fecha ya pasó. Ejecuta de nuevo futuro.py.")
        explicar("Aquí todavía no hay línea real: es una predicción. Entre más ancha la franja, mayor la duda.",
                 f"Último dato completo: {info['ultimo_dato']}, a {info['horizonte']} días del objetivo. "
                 f"A esa distancia, en los últimos 90 días de prueba el MAPE fue {info['mape']:.2f}% "
                 f"y la cobertura {info['cobertura']:.0f}%.")
        a, b = st.columns(2)
        a.metric("Energía del día", f"{f['pronostico'].sum() / 1000:,.1f} GWh")
        pico = f.loc[f["pronostico"].idxmax()]
        b.metric("Hora de mayor consumo", f"{pico['t']:%H:00}", f"{pico['pronostico']:,.0f} MWh", delta_color="off")
        grafica_banda(f.rename(columns={"pronostico": "Pronóstico"}), {"Pronóstico": AZUL})
    else:
        st.info("Aún no hay pronóstico. Ejecuta: python futuro.py")

with dos:
    explicar("El MAPE es cuánto se equivoca el modelo, en porcentaje, en promedio. La línea más baja gana. "
             "El método ingenuo es la vara mínima que hay que superar.",
             "Se comparan cuatro alternativas sobre las mismas horas, agregando un ingrediente cada vez.")
    st.subheader("Error por hora del día")
    grafica_error(ape.groupby(r.index.hour).mean(), "Hora")
    st.subheader("Error por mes")
    grafica_error(ape.groupby(r.index.strftime("%Y-%m")).mean(), "Mes")

with tres:
    explicar("Cada punto es un día. Si la nube sube hacia la derecha, los días cálidos coinciden con más consumo. "
             "Eso no demuestra que el calor sea la causa: fines de semana y festivos también influyen.",
             "Temperatura pronosticada 48 horas antes. RONI: índice de El Niño publicado por NOAA; "
             "sobre +0.5 indica condiciones cálidas y bajo −0.5, frías.")
    ciudad = st.selectbox("Ciudad", [c[5:] for c in r.columns if c.startswith("temp_") and c != "temp_nino"])
    dia = r[["real", f"temp_{ciudad}"]].resample("D").mean().dropna().reset_index()
    st.altair_chart(alt.Chart(dia).mark_circle(color=AZUL, opacity=0.6, size=60).encode(
        x=alt.X(f"temp_{ciudad}:Q", title="Temperatura media (°C)", scale=alt.Scale(zero=False)),
        y=alt.Y("real:Q", title="Demanda media (MWh)", scale=alt.Scale(zero=False)),
        tooltip=["t:T"]), width="stretch")
    st.subheader("Índice RONI disponible en cada fecha")
    st.altair_chart(alt.Chart(r["roni"].resample("D").last().reset_index()).mark_line(color=VERDE).encode(
        x=alt.X("t:T", title=None), y=alt.Y("roni:Q", title="RONI (°C)")), width="stretch")

with cuatro:
    st.markdown("""
| Término | En palabras sencillas |
|---|---|
| **SIN** | La red eléctrica que conecta la mayor parte del país |
| **MWh / GWh** | Unidades de energía: 1 GWh = 1.000 MWh |
| **MAPE** | Error promedio en porcentaje |
| **P10 / P90** | Límites inferior y superior de la banda |
| **Cobertura** | Porcentaje de horas en que la realidad cayó dentro de la banda |
| **Rezago** | Demanda de días anteriores usada como pista |
| **RONI** | Indicador de El Niño y La Niña |
""")

st.caption("Proyecto personal e independiente, sin afiliación ni respaldo de XM.")
