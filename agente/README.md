# Etapa 3 - Agente que consume el modelo

Agente asesor local en Python, que facilita consumir el modelo LambdaMART de la Etapa 2 sobre carreras de Hong Kong (1997–2005).
Se usa desde un menú o llamando a sus funciones. Cada número que muestra sale del modelo, a través de herramientas que
verifican lo que devuelve.

## Cómo funciona

Cada acción sigue los mismos cuatro pasos:

1. **Plan:** la acción define qué herramientas usar y en qué orden.
2. **Ejecutor** (`_ejecutar`): corre cada herramienta. Si una predicción falla o queda fuera de dominio, no explica
   ni revisa esa carrera.
3. **Verificador** (`verificar`): antes de usar una salida, comprueba que las probabilidades sumen 1 y estén en
  [0, 1], que no haya caballos repetidos y que los aportes SHAP sumen el score del modelo.
4. **Redactor** (`_redactar`): arma la respuesta basada en el modelo para guardarse en un log y tener registro de las acciones.

Cada acción queda registrada en `logs/` como un JSON.

## Archivos

| Archivo | Aplicación |
|---|---|
| `herramientas.py` | Interacciones con el modelo: carga, chequeo del dominio/rangos, predicción, SHAP, resultado real y verificador |
| `agente.py` | Las acciones del agente, el ejecutor, el redactor, el registro y el menú |
| `carrera_ejemplo.json` | Una carrera (la 5883) en el formato de entrada de una carrera nueva (para pruebas) |
| `carreras_prueba.json` | Las 10 carreras más recientes del dataset (28/08/2005), sin resultado ni cuotas (para pruebas) |
| `hkjc_20261206_ST_R1.json`, `hkjc_20261206_ST_R2.json` | Dos carreras reales recientes (Sha Tin, 06/12/2026), armadas con datos públicos del HKJC (para pruebas) |
| `Etapa3_Agente.ipynb` | Anotaciones, explicaciones, instructivo, ejemplos y pruebas |
| `logs/` | Un JSON por acción: `<accion>_<fecha>.json` |

## Requisitos

Se usa el `.venv` del proyecto, sin instalar nada nuevo. Necesita dos archivos de la Etapa 2:

| Archivo | Cómo generarlo |
|---|---|
| `data/processed/dataset_v1.parquet` | `python src/build_dataset.py --version v1` |
| `results/models.joblib` | `python scripts/run_experiments.py --data data/processed/dataset_v1.parquet --stage dev` |

## Uso

### Menú

Desde la raíz del repositorio:

```bash
python agente/agente.py
```

Esto desplegara las funciones que tiene el agente y permite ejecutarlas con ciertas validaciones, las cuales son:
  1. Listar carreras (2004 o 2005)
  2. Analizar una carrera
  3. Explicar por qué un caballo quedó donde quedó
  4. Revisar una carrera contra el resultado real
  5. Analizar una carrera nueva desde un archivo JSON
  6. Probar con las carreras de carreras_prueba.json
  7. Desempeño del modelo

### Desde Python

Las mismas funciones del menu se pueden usar en otros programas importando el archivo como libreria y llamando
a la funcion que se necesita:

```python
import sys
sys.path[:0] = ["src", "agente"]
import agente

agente.listar_carreras("test", 10)
agente.analizar_carrera(6000)
agente.explicar_caballo(6000, 14)
agente.revisar_carrera(5507)
agente.analizar_carrera_nueva("agente/carrera_ejemplo.json")
agente.probar_archivo()
agente.desempeno()
```

## Acciones del agente (`agente.py`)

Todas imprimen la respuesta y devuelven el registro completo (el mismo que se guarda en `logs/`). Con
`mostrar=False` no se imprimen.

| Acción | Parámetros | Devuelve | Qué hace |
|---|---|---|---|
| `listar_carreras` | `split` (`"val"` = 2004, `"test"` = 2005), `limite` (1 a 50) | Lista carreras disponibles |
| `analizar_carrera` | `race_id` | Ranking y probabilidad de ganar de cada caballo |
| `explicar_caballo` | `race_id`, `horse_no` (opcional) | Las 5 variables que más subieron o bajaron al caballo frente a sus rivales. Sin `horse_no`, explica al favorito del modelo |
| `revisar_carrera` | `race_id` | Predice y compara con el resultado real |
| `analizar_carrera_nueva` | `carrera` (diccionario o ruta a un JSON) | Predice una carrera que no está en el dataset |
| `probar_archivo` | `ruta` (por defecto `carreras_prueba.json`) | Predice cada carrera del archivo desde sus datos, la revisa y cuenta los aciertos |
| `desempeno` | — | Acierto real del modelo en test 2005, contra el azar y el mercado |

## Herramientas (`herramientas.py`)

El agente nunca llama a estas funciones directamente: pasa siempre por un handler que busca la función solicitada, atrapa los errores, pasa el verificador y devuelve `(salida, es_error)` para que el agente se encargue de manejar el error por su cuenta en caso de haber sin necesidad de detenerse.

| Herramienta | Entrada | Devuelve |
|---|---|---|
| `listar_carreras` | `split`, `limite` | `split`, `total` y la lista `carreras` (`race_id`, `fecha`, `pista`, `distancia`, `caballos`) |
| `predecir_carrera` | `race_id` | `race_id`, `fecha`, `split`, `dominio`, `prediccion` y `suma_prob` |
| `predecir_carrera_nueva` | `carrera` | `dominio`, `prediccion` y `suma_prob` |
| `explicar_caballo` | `race_id`, `horse_no` | `ranking`, `prob_ganar` y la lista `aportes` (`variable`, `familia`, `valor`, `aporte_vs_rivales`, `efecto`) |
| `resultado_real` | `race_id` | `ganadores`, `podio`, `prediccion_del_modelo`, `modelo_acerto`, `ranking_del_ganador_segun_modelo`, `favorito_del_mercado` |
| `desempeno_modelo` | — | El `acierto` (top-1) e `ic95` de los modelos `random`, `market`, `logreg` y `lambdamart` |

Detalle de algunos campos usados:

- prediccion: lista con ranking, horse_no, prob de ganar, es nulo si la carrera está fuera del dominio.
- dominio: lo forma el estado y motivos, donde estado puede ser:
  - "ok": todo dentro de lo visto en train; predice con normalidad.
  - "advertencia": carrera dentro de train, o ratings, edad, tasas, país fuera de lo visto; predice y avisa de los riesgos.
  - "fuera_de_dominio": algo estructural fuera de lo visto (cantidad de caballos, distancia, circuito, pista, pesos, cajón, o una tasa fuera de [0, 1]); no predice. Las variables que bloquean están en `MUST`.
- errores: el error que describe lo sucedido y el cmapo opcional de problemas que indica exactamente que parte dio error.

## Formato de los JSON

### Carrera nueva (`carrera_ejemplo.json`)

Es la entrada de analizar una carrera nueva. Tiene las condiciones de la carrera una sola vez y una lista con un diccionario por caballo:

```json
{
  "condiciones": {
    "venue": "ST", "config": "C+3", "surface": 0, "distance": 1400, "going": "GOOD TO FIRM",
    "horse_ratings": "60-40", "prize": 800000.0, "race_class": 4
  },
  "caballos": [
    {"horse_no": 1, "horse_age": 3, "horse_country": "AUS", "horse_type": "Gelding", "horse_rating": 61,
     "declared_weight": 1188.0, "actual_weight": 132, "draw": 8, "horse_win_rate": 0.0756,
     "jockey_win_rate": 0.1266, "trainer_win_rate": 0.118, "horse_days_since_last": 24.0,
     "horse_no_history": 0, "gear_any": 1}
  ]
}
```

Condiciones del formato:
- Tienen que estar todas las claves (son las de `COLS_RACE` y `COLS_HORSE`).
- Solo `prize` y `horse_days_since_last` pueden ser `null`.
- Tiene que haber entre 4 y 14 caballos para que el modelo prediga.

Para generar una carrera en este formato a partir del dataset: `h.carrera_a_dict(race_id)`.

### Archivo de prueba (`carreras_prueba.json`)

Es la entrada de `probar_archivo` y de la opción 6. Envuelve varias carreras, cada una con su `race_id` para poder
compararla después con el resultado real:

```json
{
  "descripcion": "Las 10 carreras más recientes del dataset ...",
  "fuente": "Kaggle gdaley/hkracing → data/processed/dataset_v1.parquet",
  "carreras": [
    {"race_id": 6339, "fecha": "2005-08-28", "carrera_del_dia": 1,
     "carrera": {"condiciones": {...}, "caballos": [...]}}
  ]
}
```

El campo `carrera` de cada elemento tiene el mismo formato que `carrera_ejemplo.json`. El archivo no incluye resultados
ni cuotas: esos datos se consultan aparte con la función de `resultado_real`.

### Carreras reales recientes (`hkjc_20261206_ST_R*.json`)

Muestran que `analizar_carrera_nueva` (opción 5) sirve con carreras actuales, que no están en el dataset y no
necesitan ningún ID. Tienen `condiciones` y `caballos` en el mismo formato que `carrera_ejemplo.json`, más tres
campos que el agente ignora:

- `fuente` y `como_se_calculo`: de qué páginas del HKJC sale cada dato y cómo se calcularon las tasas de victorias, con
  la misma fórmula del dataset (`(victorias + k · 0.0801) / (carreras + k)`). Las tasas de jinete y entrenador son de
  la temporada actual, sin contar ese día (para evitar data leakage), así que son una aproximación.
- `resultado`: ganador, favorito del mercado y puesto y cuota de cada caballo, para comparar a mano (estas carreras no
  están en el dataset, así que `resultado_real` no las conoce).

En la carrera 2, dos caballos cargaron 135 lb, pero en el archivo figuran con 133, que es el máximo limitado por el modelo,
así no queda fuera de dominio sond atos relativamente cercanos y se puede usar el ejemplo como prueba.

### Registro (`logs/<accion>_<fecha>.json`)

```json
{
  "fecha": "2026-12-06T15:56:00",
  "accion": "analizar_carrera",
  "entradas": {"race_id": 6000},
  "pasos": ["predecir_carrera", "desempeno_modelo"],
  "herramientas": [
    {"herramienta": "predecir_carrera", "titulo": null, "entrada": {"race_id": 6000},
     "salida": {"...": "salida completa de la herramienta"}, "es_error": false, "ms": 12},
    {"herramienta": "desempeno_modelo", "titulo": null, "entrada": {}, "salida": {"...": "..."},
     "es_error": false, "ms": 3}
  ],
  "respuesta": "Carrera 6000 (2005-02-20): el caballo con más chances ...",
  "segundos": 0.02
}
```

| Campo | Significado |
|---|---|
| `fecha`, `accion`, `entradas` | Cuándo se llamó, nombre de la acción que realizó y con qué parámetros |
| `pasos` | Herramientas planificadas y en que orden |
| `herramientas` | Lo que pasó en cada paso: entrada, salida, si fue error y cuánto tardó (`ms`). Un paso saltado aparece con `"omitida": true` y su `motivo` |
| `respuesta`, `segundos` | El texto que se mostró y la duración total |

Si la acción ni siquiera llega a ejecutar herramientas (por ejemplo, un archivo que no se puede leer), el registro
tiene `pasos` y `herramientas` vacíos y el motivo en `respuesta`.

## Declaración de IA

Esta se uso como soporte para entender el funcionamiento que debe de realizar un agente, validar el funcionamiento por si se paso algo en alto, redacción de los JSON (y base de la explicación del formato de los JSON en el README). Además, proporcionó una guía no final para pruebas del agente; así como para obtener los datos de la página oficial de hkjc y usar ejemplos actuales en las pruebas, en dicha página también se puede consultar más sobre las categorías contempladas.
