"""
Exporta el modelo de hkr para el agente y le facilita funciones para que lo utilice
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from hkr import data as dt
from hkr.calibration import race_softmax

RUTA_MODELOS = RAIZ / "results" / "models.joblib"
RUTA_DATOS = RAIZ / "data" / "processed" / "dataset_v1.parquet"

COLS_RACE = ["venue", "config", "surface", "distance", "going", "horse_ratings", "prize", "race_class"]
COLS_HORSE = ["horse_no", "horse_age", "horse_country", "horse_type", "horse_rating", "declared_weight",
              "actual_weight", "draw", "horse_win_rate", "jockey_win_rate", "trainer_win_rate",
              "horse_days_since_last", "horse_no_history", "gear_any"]

MUST = {"field_size", "distance", "draw", "declared_weight", "actual_weight", "surface", "race_class",
        "venue", "config", "going", "horse_ratings", "horse_type"}
MAYBE = {"prize", "horse_days_since_last"}
TASAS = ["horse_win_rate", "jockey_win_rate", "trainer_win_rate"]

data_cached = {}

# Cargar el modelo (una sola vez por sesión)
def cargar() -> dict:
    """Carga el modelo, el calibrador, la tabla y los rangos vistos en train"""
    if data_cached:
        return data_cached
    for ruta, como in [(RUTA_MODELOS, "python scripts/run_experiments.py --data data/processed/dataset_v1.parquet --stage dev"),
                       (RUTA_DATOS, "python src/build_dataset.py --version v1")]:
        if not ruta.exists():
            raise FileNotFoundError(f"Falta {ruta.relative_to(RAIZ)}. Generarlo con: {como}")

    artefact = joblib.load(RUTA_MODELOS)["lambdamart"]
    df = dt.load(RUTA_DATOS)
    features = json.loads((RAIZ / "results" / "features.json").read_text())
    train = df[df["split"] == "train"]

    rangos, categorias = {}, {}
    for c in features:
        if pd.api.types.is_numeric_dtype(df[c]):
            rangos[c] = (float(train[c].min()), float(train[c].max()))
        else:
            # lista con los tips que hay en esa columna categorica
            categorias[c] = sorted(train[c].dropna().astype(str).unique())

    familias = pd.read_csv(RAIZ / "results" / "shap_importance_lambdamart.csv").set_index("variable")["familia"]
    data_cached.update(modelo=artefact["model"], calibrador=artefact["calibrator"], df=df, features=features,
                  rangos=rangos, categorias=categorias, familias=familias.to_dict())
    return data_cached

def _carrera(race_id: int) -> pd.DataFrame:
    df = cargar()["df"]
    filas = df[df["race_id"] == int(race_id)]
    if filas.empty:
        raise ValueError(f"No existe la carrera {race_id}. Los race_id van de {df.race_id.min()} a {df.race_id.max()}.")
    return filas.sort_values("horse_no")

def _limpiar(v):
    """Valor de pandas/numpy -> valor de Python, sirve para JSON (NaN -> None)."""
    if pd.isna(v):
        return None
    return v.item() if hasattr(v, "item") else v

def carrera_a_dict(race_id: int) -> dict:
    """Exporta una carrera real en el formato que pide predecir_carrera_nueva"""
    filas = _carrera(race_id)
    return {"condiciones": {c: _limpiar(filas[c].iloc[0]) for c in COLS_RACE},
            "caballos": [{c: _limpiar(f[c]) for c in COLS_HORSE} for _, f in filas.iterrows()]}

# revisar que este en los rangos del dataset
def revisar_dominio(filas: pd.DataFrame) -> dict:
    """Compara una carrera con lo que el modelo sabe de train"""
    c = cargar()
    must, avisos = [], []

    n = len(filas)
    if not 4 <= n <= 14:
        must.append(f"La carrera tiene {n} caballos; el modelo solo vio carreras de 4 a 14.")

    for col in c["features"]:
        if col == "field_size":   # ya se reviso arriba
            continue
        valores = filas[col].dropna()
        if col in c["rangos"]:
            lo, hi = c["rangos"][col]
            fuera = valores[(valores < lo) | (valores > hi)] # serie con los valores que estan fuera de los rangos
            if col in TASAS and ((fuera < 0) | (fuera > 1)).any(): # de los valores fuera de train hay alguno que no sea una prob [0,1]
                must.append(f"{col}: una tasa debe estar entre 0 y 1.")
            elif len(fuera):
                msg = f"{col}: valores {sorted(set(fuera.round(3)))} fuera del rango de train [{lo:g}, {hi:g}]."
                (must if col in MUST else avisos).append(msg)
        else:
            nuevas = sorted(set(valores.astype(str)) - set(c["categorias"][col])) # resta el conjunto conocido para ver si hay algo extra
            if nuevas:
                msg = f"{col}: valores {nuevas} que el modelo nunca vio (conocidos: {c['categorias'][col]})."
                (must if col in MUST else avisos).append(msg)

    if "split" in filas and (filas["split"] == "train").any():
        avisos.append("Carrera de entrenamiento (≤ 2003): el modelo ya vio su resultado, así que el acierto no cuenta.")

    # estado: "ok" | "advertencia" (predice, pero avisa) | "fuera_de_dominio" (no predice)
    estado = "fuera_de_dominio" if must else ("advertencia" if avisos else "ok")
    return {"estado": estado, "motivos": must + avisos}


# auxiliares
def _predecir(filas: pd.DataFrame) -> pd.DataFrame:
    """Score de LambdaMART -> probabilidad calibrada que suma 1 en la carrera."""
    c = cargar()
    score = c["modelo"].score(filas)
    prob = race_softmax(score, np.zeros(len(filas), dtype=int), c["calibrador"].T_)
    out = pd.DataFrame({"horse_no": filas["horse_no"].to_numpy(), "prob_ganar": prob})
    out = out.sort_values("prob_ganar", ascending=False).reset_index(drop=True)
    out["ranking"] = np.arange(1, len(out) + 1)
    return out

def _tabla(pred: pd.DataFrame) -> list[dict]:
    return [{"ranking": int(r.ranking), "horse_no": int(r.horse_no), "prob_ganar": round(float(r.prob_ganar), 4)}
            for r in pred.itertuples()]

def listar_carreras(split: str = "test", limite: int = 10) -> dict:
    """Carreras disponibles de validación (2004) o prueba (2005)"""
    if split not in ("val", "test"):
        return {"error": "split debe ser 'val' (2004) o 'test' (2005). Las de train el modelo ya las vio."}
    df = cargar()["df"]
    carreras = (df[df["split"] == split].groupby("race_id")
                .agg(fecha=("date", "first"), pista=("venue", "first"), distancia=("distance", "first"),
                     caballos=("field_size", "first")).reset_index())
    filas = carreras.head(max(1, min(int(limite), 50)))
    return {"split": split, "total": len(carreras),
            "carreras": [{"race_id": int(r.race_id), "fecha": str(r.fecha.date()), "pista": r.pista,
                          "distancia": int(r.distancia), "caballos": int(r.caballos)} for r in filas.itertuples()]}


# predicciones
def predecir_carrera(race_id: int) -> dict:
    """Probabilidad de ganar de cada caballo de una carrera histórica del dataset"""
    filas = _carrera(race_id)
    dominio = revisar_dominio(filas)
    base = {"race_id": int(race_id), "fecha": str(filas["date"].iloc[0].date()), "split": filas["split"].iloc[0],
            "dominio": dominio}
    if dominio["estado"] == "fuera_de_dominio":
        return {**base, "prediccion": None}
    pred = _predecir(filas)
    # hay que comprobar que siempre sean 1 las probabilidades sumadas
    return {**base, "prediccion": _tabla(pred), "suma_prob": round(float(pred["prob_ganar"].sum()), 6)}


def predecir_carrera_nueva(carrera: dict) -> dict:
    """
    Predice una carrera que no está en el dataset, con los datos que se le pasan. No se
    rellena ningún dato, si falta una variable, se devuelve un error que dice cuál. Solo
    prize y horse_days_since_last pueden ser nulos, como en el dataset
    """
    if not isinstance(carrera, dict) or not isinstance(carrera.get("condiciones"), dict) \
            or not isinstance(carrera.get("caballos"), list) or not carrera["caballos"]:
        return {"error": "La carrera no cumple con el formato y debe contener al menos un caballo."}
    cond, caballos = carrera["condiciones"], carrera["caballos"]

    problemas = []
    faltan = [c for c in COLS_RACE if c not in cond]
    if faltan:
        problemas.append(f"condiciones: faltan {faltan}")
    sobran = sorted(set(cond) - set(COLS_RACE))
    if sobran:
        problemas.append(f"condiciones: variables que el modelo no usa {sobran}")
    
    for i, cab in enumerate(caballos, 1):
        faltan = [c for c in COLS_HORSE if c not in cab]
        sobran = sorted(set(cab) - set(COLS_HORSE))
        if faltan:
            problemas.append(f"caballo {cab.get('horse_no', f'#{i}')}: faltan {faltan}")
        if sobran:
            problemas.append(f"caballo {cab.get('horse_no', f'#{i}')}: variables que el modelo no usa {sobran}")
    if problemas:
        return {"error": "La carrera está incompleta o tiene datos de más.", "problemas": problemas}

    filas = pd.DataFrame([{**cond, **cab} for cab in caballos])
    filas["field_size"] = len(filas)
    vacios = [c for c in filas if c not in MAYBE and filas[c].isna().any()]
    if vacios:
        return {"error": f"Estas variables no pueden ir vacías: {vacios}. Solo {sorted(MAYBE)} admiten null."}
    for col in cargar()["rangos"]:
        convertidos = pd.to_numeric(filas[col], errors="coerce")
        malos = filas[col].notna() & convertidos.isna()
        if malos.any():
            return {"error": f"{col} debe ser numérico; se recibió {filas.loc[malos, col].unique().tolist()}."}
        filas[col] = convertidos
    if filas["horse_no"].duplicated().any():
        return {"error": "Hay números de caballo (horse_no) repetidos."}

    dominio = revisar_dominio(filas)
    if dominio["estado"] == "fuera_de_dominio":
        return {"dominio": dominio, "prediccion": None}
    pred = _predecir(filas)
    return {"dominio": dominio, "prediccion": _tabla(pred), "suma_prob": round(float(pred["prob_ganar"].sum()), 6)}



# explicabilidad
def explicar_caballo(race_id: int, horse_no: int) -> dict:
    """Las 5 variables que más subieron o bajaron a un caballo frente a sus rivales (SHAP)"""
    c = cargar()
    filas = _carrera(race_id)
    nums = filas["horse_no"].tolist()
    if int(horse_no) not in nums:
        return {"error": f"El caballo {horse_no} no corre en la carrera {race_id}. Caballos: {sorted(nums)}"}
    m = c["modelo"]
    X = m.enc_.transform(filas[m.features])
    contrib = m.model_.predict(X, pred_contrib=True)    # una columna por variable + valor base
    score = m.model_.predict(X)
    shap = pd.DataFrame(contrib[:, :-1], columns=m.features, index=nums)
    fila = (shap - shap.mean()).loc[int(horse_no)]        # aporte frente a los rivales de esa carrera
    top = fila.reindex(fila.abs().sort_values(ascending=False).index).head(5)
    valores = filas.set_index("horse_no").loc[int(horse_no)]
    pred = _predecir(filas).set_index("horse_no").loc[int(horse_no)]
    i = nums.index(int(horse_no))
    return {
        "race_id": int(race_id), "horse_no": int(horse_no),
        "ranking": int(pred["ranking"]), "prob_ganar": round(float(pred["prob_ganar"]), 4),
        "aportes": [{"variable": v, "familia": c["familias"].get(v, "?"), "valor": _limpiar(valores[v]),
                     "aporte_vs_rivales": round(float(a), 4), "efecto": "lo sube" if a > 0 else "lo baja"}
                    for v, a in top.items()],
        "control": {"suma_contrib": float(contrib[i].sum()), "score": float(score[i])},
    }

def resultado_real(race_id: int) -> dict:
    """Quién ganó de verdad y si el modelo acertó. Solo para revisar después de predecir"""
    filas = _carrera(race_id)
    pred = _predecir(filas)
    ganadores = filas.loc[filas["won"] == 1, "horse_no"].astype(int).tolist()
    podio = filas.sort_values("result")[["horse_no", "result"]].head(3)
    fav = filas.loc[filas["win_odds"].idxmin()]
    return {
        "race_id": int(race_id), "ganadores": ganadores,
        "podio": [{"horse_no": int(r.horse_no), "posicion": int(r.result)} for r in podio.itertuples()],
        "prediccion_del_modelo": int(pred["horse_no"].iloc[0]),
        "modelo_acerto": bool(pred["horse_no"].iloc[0] in ganadores),
        # puesto en que el modelo dejo al caballo que gano en verdad
        "ranking_del_ganador_segun_modelo": int(pred.loc[pred["horse_no"].isin(ganadores), "ranking"].min()),
        "favorito_del_mercado": {"horse_no": int(fav["horse_no"]), "cuota_final": float(fav["win_odds"]),
                                 "acerto": bool(fav["horse_no"] in ganadores)},
    }

def desempeno_modelo() -> dict:
    """Desempeño real medido en test 2005 (470 carreras), contra los baselines"""
    t = pd.read_csv(RAIZ / "results" / "test_metrics.csv").set_index("model")
    return {m: {"acierto": round(float(t.loc[m, "top1"]), 3),
                "ic95": [round(float(t.loc[m, "top1_lo"]), 3), round(float(t.loc[m, "top1_hi"]), 3)]}
            for m in ["random", "market", "logreg", "lambdamart"]}



# verificaciones
def verificar(salida: dict) -> list[str]:
    """Revisa la salida de una herramienta antes de usarla. Devuelve los problemas encontrados"""
    problemas = []
    pred = salida.get("prediccion")
    if pred:
        probs = [p["prob_ganar"] for p in pred]
        # que tanto margen de que se aleje de 1 se acepta
        if abs(salida.get("suma_prob", sum(probs)) - 1) > 1e-3:
            problemas.append(f"Las probabilidades suman {sum(probs):.4f}, no 1.")
        if any(not 0 <= p <= 1 for p in probs):
            problemas.append("Hay probabilidades fuera de [0, 1].")
        if len({p["horse_no"] for p in pred}) != len(pred):
            problemas.append("Hay caballos repetidos en el ranking.")
    control = salida.get("control")
    # que tanta diferencia del puntaje SHAP y la suma individual de las variables se acepta
    if control and abs(control["suma_contrib"] - control["score"]) > 1e-4:
        problemas.append("Los aportes SHAP no suman el score del modelo.")
    return problemas


FUNCIONES = {f.__name__: f for f in [listar_carreras, predecir_carrera, predecir_carrera_nueva,
                                     explicar_caballo, resultado_real, desempeno_modelo]}


def ejecutar_herramienta(nombre: str, entrada: dict) -> tuple[dict, bool]:
    """Corre una herramienta, la verifica y devuelve (salida, es_error)"""
    if nombre not in FUNCIONES:
        return {"error": f"Herramienta desconocida: {nombre}"}, True
    try:
        salida = FUNCIONES[nombre](**entrada)
    except (ValueError, TypeError, KeyError) as e:
        return {"error": str(e)}, True
    if "error" in salida:
        return salida, True
    problemas = verificar(salida)
    if problemas:
        return {"error": "El verificador rechazó la salida del modelo.", "problemas": problemas}, True
    salida.pop("control", None) # quitar lo que se uso para comprobar la explicacion
    return salida, False
