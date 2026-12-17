# ⚡ Pronóstico de demanda eléctrica en Colombia

Pronóstico horario de la demanda del Sistema Interconectado Nacional (SIN) con gradient boosting,
intervalos de incertidumbre y una app interactiva en Streamlit.

![Vista de la app](resultados/modelo_sample.png)

## El problema
Anticipar la demanda ayuda a programar la generación, planear la operación y gestionar riesgo en el mercado.
Este proyecto responde: **¿cuánta energía se consumirá cada hora, usando solo la información ya disponible?**

## Resultados principales
Validación walk-forward de 12 meses, pronóstico a 2 días:

| Modelo | MAPE | MAPE festivos | MAE (MWh) |
|---|---|---|---|
| Ingenuo (semana anterior) | 3,30 % | 10,71 % | 326,6 |
| Calendario y rezagos | 1,89 % | 2,75 % | 187,3 |
| **+ temperatura (elegido)** | **1,83 %** | **2,62 %** | **181,4** |
| + temperatura y El Niño | 1,85 % | 2,66 % | 184,2 |

- **45 % menos error** que repetir la semana anterior, y **76 % menos en festivos**.
- La temperatura aporta una mejora pequeña; el índice de El Niño no aporta a este horizonte.
- La banda P10-P90 cubría el 68,9 % de las horas; tras calibrarla, el **81,6 %** (objetivo: 80 %).

**Pronóstico con datos rezagados.** En la ejecución para el 18/12/2026, el último dato completo era del
10/12 (8 días antes). A esa distancia, en los 90 días de prueba: MAPE 2,31 % y cobertura 82,9 %.

## Datos
| Fuente | Variable |
|---|---|
| XM (`pydataxm`) | Demanda real horaria del SIN, desde 2021 |
| Open-Meteo (modelo GFS) | Temperatura pronosticada en Bogotá, Medellín, Cali y Barranquilla |
| NOAA CPC | Índice RONI (El Niño / La Niña) |
| `holidays` | Festivos de Colombia |

## Metodología
1. **Limpieza:** se descartan los días con consumo inferior al 70 % de la mediana de los 28 días previos.
2. **Variables:** hora, día, mes, festivos, demanda rezagada, nivel reciente y temperatura por ciudad.
3. **Objetivo:** demanda dividida por el nivel reciente, para que los árboles sigan la tendencia.
4. **Modelo:** `HistGradientBoostingRegressor` con error absoluto; pérdida cuantílica para P10 y P90.
5. **Calibración conforme:** la banda se ajusta con los últimos 90 días del entrenamiento.
6. **Evaluación:** cada mes se entrena solo con el pasado y se compara con un modelo ingenuo.

**Para evitar fuga de información** se usan rezagos acordes al horizonte, temperatura pronosticada
(no observada) y el RONI desplazado según su fecha de publicación.

## Cómo ejecutarlo
Requiere Python 3.10 o superior.

```bash
git clone https://github.com/TU_USUARIO/demanda-sin.git
cd demanda-sin
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python futuro.py                 # descarga datos y pronostica pasado mañana
python pronostico.py             # evalúa el modelo
streamlit run app.py
```

## Estructura
```
├── app.py              # App interactiva
├── pronostico.py       # Datos, variables, modelo y validación
├── futuro.py           # Pronóstico de pasado mañana
├── requirements.txt
├── .streamlit/         # Tema de la app
└── resultados/         # Predicciones y métricas
```

## Limitaciones
- XM publica con rezago, lo que alarga el horizonte real del pronóstico.
- El filtro de días incompletos también podría descartar un apagón real.
- Solo cuatro ciudades representan el clima del país.
- Hay pocos ciclos de El Niño en el periodo analizado.
- Hiperparámetros sin optimizar.

## Próximos pasos
- Analizar la demanda y su sensibilidad a la temperatura por regiones.
- Optimizar hiperparámetros con validación temporal.
- Automatizar la actualización con GitHub Actions.

## Autor
**Andrés Felipe Cardona Jiménez**: Ingeniero electricista, M.Sc. y Ph.D. en Física.

---
Proyecto independiente, sin afiliación con XM. Desarrollado con apoyo de IA (Claude).
