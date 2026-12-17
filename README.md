# Pronóstico de demanda eléctrica en Colombia (SIN)

**Problema.** Anticipar la demanda horaria apoya el despacho, las ofertas en el mercado y la planeación.

**Datos.** Demanda real horaria (`DemaReal`, Sistema) de la API de XM, desde 2021.

**Método.** Gradient boosting con calendario, festivos y rezagos de 48 h o más. Temperatura pronosticada
con 48 h de antelación (GFS vía Open-Meteo), una variable por ciudad, e índice RONI de NOAA, desplazado según su
publicación. Validación walk-forward de 12 meses y comparación por ablación.

## Ejecutar
    pip install -r requirements.txt
    python pronostico.py
    streamlit run app.py

## Resultados
_Pega aquí `resultados/metricas.txt` y una captura de la app._

## Conclusiones
_¿Cuánto aporta la temperatura? ¿Y El Niño? ¿Dónde falla el modelo?_

## Limitaciones
Solo cuatro ciudades. Pocos ciclos ENSO desde 2021. NOAA revisa los valores recientes del RONI.
