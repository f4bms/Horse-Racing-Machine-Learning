"""
Agente que facilita consumir el modelo hkr

Se usa llamando a sus funciones o desde un menú; y cada acción devuelve un registro y lo guarda en un JSON en agente/logs/.

Uso como funciones:
    import agente
    agente.<funcion>(<param si lo requiere>)

Uso con menú:
    python agente/agente.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import herramientas as h

CARPETA = Path(__file__).resolve().parent
CARPETA_LOGS = CARPETA / "logs"
ARCHIVO_PRUEBA = CARPETA / "carreras_prueba.json"

NOMBRES = {
    "jockey_win_rate": "qué tan seguido gana dicho jinete", "trainer_win_rate": "qué tan seguido gana dicho entrenador",
    "horse_win_rate": "qué tan seguido ganó el caballo antes de competir", "horse_rating": "rating oficial del caballo",
    "draw": "cajón de salida (1 = pegado al carril)", "actual_weight": "peso que carga (lb)",
    "declared_weight": "peso del caballo (lb)", "horse_age": "edad", "gear_any": "lleva equipo (1 = sí)",
    "horse_days_since_last": "días desde su última carrera", "horse_no_history": "es su primera carrera (1 = sí)",
    "horse_country": "país de origen", "horse_type": "tipo de caballo", "venue": "circuito",
    "distance": "distancia (m)", "going": "estado de la pista", "config": "configuración de la pista", "surface": "superficie (0 = césped)",
    "race_class": "clase de la carrera", "horse_ratings": "calificación durante la carrera asignada a cada caballo",
    "prize": "premio", "field_size": "número de caballos",
}



# ejecución y verificación de coherencia
def _ejecutar(pasos: list[tuple[str, dict]]) -> list[dict]:
    """Corre los pasos en orden, si una predicción falla, no explica ni revisa esa carrera"""
    hechos, prediccion_ok, favorito = [], True, None
    for nombre, entrada in pasos:
        if nombre in ("explicar_caballo", "resultado_real") and not prediccion_ok:
            hechos.append({"herramienta": nombre, "entrada": entrada, "omitida": True,
                           "motivo": "No hay una predicción válida que explicar o revisar."})
            continue
        if entrada.get("horse_no") == "favorito":
            entrada = {**entrada, "horse_no": favorito}
        entrada = dict(entrada)
        titulo = entrada.pop("titulo", None)
        t0 = time.time()
        salida, es_error = h.ejecutar_herramienta(nombre, entrada) # aqui se ejecutan las funciones
        hechos.append({"herramienta": nombre, "titulo": titulo, "entrada": entrada, "salida": salida, "es_error": es_error,
                       "ms": round(1000 * (time.time() - t0))})
        if nombre.startswith("predecir"): # si la funcion a ejecutar empieza con este nombre
            prediccion_ok = not es_error and salida.get("prediccion") is not None
            favorito = salida["prediccion"][0]["horse_no"] if prediccion_ok else None
    return hechos



# registrar uso y errores del agente
def _guardar(registro: dict) -> dict:
    CARPETA_LOGS.mkdir(exist_ok=True)
    ruta = CARPETA_LOGS / f"{registro['accion']}_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    ruta.write_text(json.dumps(registro, ensure_ascii=False, indent=2, default=str))
    return registro


def _correr(accion: str, entradas: dict, pasos: list[tuple[str, dict]], mostrar: bool) -> dict:
    t0 = time.time()
    hechos = _ejecutar(pasos)
    registro = _guardar({"fecha": datetime.now().isoformat(timespec="seconds"), "accion": accion,
                         "entradas": entradas, "pasos": [n for n, _ in pasos], "herramientas": hechos,
                         "respuesta": _redactar(hechos), "segundos": round(time.time() - t0, 3)})
    if mostrar:
        print(registro["respuesta"])
    return registro


def _registro_error(accion: str, entradas: dict, mensaje: str, mostrar: bool) -> dict:
    registro = _guardar({"fecha": datetime.now().isoformat(timespec="seconds"), "accion": accion,
                         "entradas": entradas, "pasos": [], "herramientas": [], "respuesta": mensaje, "segundos": 0})
    if mostrar:
        print(mensaje)
    return registro



# acciones del agente (lo que se llama desde afuera)
def analizar_carrera(race_id: int, mostrar: bool = True) -> dict:
    """Ranking y probabilidades de una carrera del dataset, con su confiabilidad"""
    return _correr("analizar_carrera", {"race_id": race_id},
                   [("predecir_carrera", {"race_id": race_id}), ("desempeno_modelo", {})], mostrar)

def explicar_caballo(race_id: int, horse_no: int | None = None, mostrar: bool = True) -> dict:
    """Explicabilidad de por qué el modelo puso a un caballo donde lo puso. Sin horse_no, explica al favorito del modelo"""
    return _correr("explicar_caballo", {"race_id": race_id, "horse_no": horse_no},
                   [("predecir_carrera", {"race_id": race_id}),
                    ("explicar_caballo", {"race_id": race_id, "horse_no": "favorito" if horse_no is None else horse_no}),
                    ("desempeno_modelo", {})], mostrar)

def revisar_carrera(race_id: int, mostrar: bool = True) -> dict:
    """Predice una carrera y después la compara con el resultado real"""
    return _correr("revisar_carrera", {"race_id": race_id},
                   [("predecir_carrera", {"race_id": race_id}), ("resultado_real", {"race_id": race_id}),
                    ("desempeno_modelo", {})], mostrar)

def analizar_carrera_nueva(carrera: dict | str | Path, mostrar: bool = True) -> dict:
    """Predice una carrera que se pasa como datos (diccionario o ruta a un JSON)"""
    origen = str(carrera) if isinstance(carrera, (str, Path)) else "diccionario"
    if isinstance(carrera, (str, Path)):
        try:
            carrera = json.loads(Path(carrera).read_text())
        except (OSError, json.JSONDecodeError) as e:
            return _registro_error("analizar_carrera_nueva", {"origen": origen}, f"No se pudo leer el archivo: {e}", mostrar)
    return _correr("analizar_carrera_nueva", {"origen": origen},
                   [("predecir_carrera_nueva", {"carrera": carrera}), ("desempeno_modelo", {})], mostrar)

def probar_archivo(ruta: str | Path = ARCHIVO_PRUEBA, mostrar: bool = True) -> dict:
    """Corre todas las carreras de un archivo de prueba y compara con su resultado real"""
    try:
        datos = json.loads(Path(ruta).read_text())
    except (OSError, json.JSONDecodeError) as e:
        return _registro_error("probar_archivo", {"ruta": str(ruta)}, f"No se pudo leer el archivo: {e}", mostrar)
    pasos = []
    for c in datos["carreras"]:
        titulo = f"Carrera {c['race_id']} ({c.get('fecha', 'sin fecha')})"
        pasos += [("predecir_carrera_nueva", {"carrera": c["carrera"], "titulo": titulo}),
                  ("resultado_real", {"race_id": c["race_id"]})]
    pasos.append(("desempeno_modelo", {}))
    return _correr("probar_archivo", {"ruta": str(ruta), "carreras": len(datos["carreras"])}, pasos, mostrar)

def desempeno(mostrar: bool = True) -> dict:
    """Qué tan bien funciona el modelo de verdad (test 2005)"""
    return _correr("desempeno", {}, [("desempeno_modelo", {})], mostrar)

def listar_carreras(split: str = "test", limite: int = 10, mostrar: bool = True) -> dict:
    """Carreras disponibles de 2004 ('val') o 2005 ('test')."""
    return _correr("listar_carreras", {"split": split, "limite": limite},
                   [("listar_carreras", {"split": split, "limite": limite})], mostrar)



# redacción para los logs
def _redactar(hechos: list[dict]) -> str:
    lineas, aciertos, revisadas = [], 0, 0
    intento_predecir = hubo_prediccion = False
    for hecho in hechos:
        if hecho.get("omitida"):
            continue
        s, nombre = hecho["salida"], hecho["herramienta"]
        if nombre.startswith("predecir"):
            intento_predecir = True
        
        if hecho["es_error"]:
            lineas.append(f"No se pudo completar {nombre}: {s['error']}")
            lineas += [f"  - {p}" for p in s.get("problemas", [])]
        elif nombre == "listar_carreras":
            lineas.append(f"Carreras de {'2004' if s['split'] == 'val' else '2005'} ({s['total']} en total):")
            lineas += [f"  - carrera {c['race_id']}: {c['fecha']}, {c['pista']}, {c['distancia']} m, "
                       f"{c['caballos']} caballos" for c in s["carreras"]]

        elif nombre in ("predecir_carrera", "predecir_carrera_nueva"):
            if nombre == "predecir_carrera":
                titulo = f"Carrera {s['race_id']} ({s['fecha']})"
            else:
                titulo = hecho.get("titulo") or "Carrera recibida"
            dominio, pred = s["dominio"], s.get("prediccion")
            if pred is None:
                lineas.append(f"{titulo}: no se predice porque la carrera está fuera de lo que el modelo conoce:")
                lineas += [f"  - {m}" for m in dominio["motivos"]]
                lineas.append("  Con datos así el modelo extrapola y su resultado no sería confiable.")
            else:
                hubo_prediccion = True
                lineas.append(f"{titulo}: el caballo con más chances según el modelo es el {pred[0]['horse_no']} "
                              f"({100 * pred[0]['prob_ganar']:.1f} % de probabilidad de ganar).")
                ranking = ", ".join(f"{p['ranking']}.º n.º {p['horse_no']} ({100 * p['prob_ganar']:.1f} %)"
                                    for p in pred[:5])
                lineas.append(f"  Ranking: {ranking}" + (" …" if len(pred) > 5 else ""))
                if dominio["estado"] == "advertencia":
                    lineas.append("  Advertencias:")
                    lineas += [f"    - {m}" for m in dominio["motivos"]]
                    
        elif nombre == "explicar_caballo":
            lineas.append(f"Por qué el caballo {s['horse_no']} quedó {s['ranking']}º. "
                            f"({100 * s['prob_ganar']:.1f}%), comparado con sus rivales en esa carrera:")
            for a in s["aportes"]:
                v = a["valor"]
                if v is None:
                    valor = "sin dato"
                elif a["variable"].endswith("_win_rate"):
                    valor = f"gana el {100 * v:.1f}% de sus carreras"
                elif isinstance(v, (int, float)):
                    valor = f"{v:.10g}"
                else:
                    valor = str(v)
                lineas.append(f"  - {NOMBRES.get(a['variable'], a['variable'])}: {valor} → {a['efecto']}.")
            lineas.append("  Esto describe cómo razona el modelo, no prueba que esa sea la causa real de ganar.")

        elif nombre == "resultado_real":
            revisadas += 1
            aciertos += s["modelo_acerto"]
            fav = s["favorito_del_mercado"]
            if s["modelo_acerto"]:
                veredicto = "acertó"
            else:
                veredicto = f"no acertó: al ganador lo había puesto {s['ranking_del_ganador_segun_modelo']}.º"
            lineas.append(f"  Resultado real: ganó el caballo {', '.join(map(str, s['ganadores']))}. "
                          f"El modelo eligió al {s['prediccion_del_modelo']} y {veredicto}.")
            lineas.append(f"  El favorito del mercado era el {fav['horse_no']} (cuota {fav['cuota_final']:g}) y "
                          f"{'acertó' if fav['acerto'] else 'no acertó'}.")

        elif nombre == "desempeno_modelo":
            if intento_predecir and not hubo_prediccion:
                continue
            if revisadas > 1:
                lineas.append(f"En estas {revisadas} carreras el modelo acertó {aciertos}.")
            lineas.append(f"Confiabilidad: en 2005 el modelo acertó al ganador en el {100 * s['lambdamart']['acierto']:.2f}% de las carreras (azar: {100 * s['random']['acierto']:.2f}%; favorito del mercado: {100 * s['market']['acierto']:.2f}%).")
    return "\n".join(lineas)



# menu
OPCIONES = """
=== Agente de carreras HKJC (1997–2005) ===
 1. Listar carreras (2004 o 2005)
 2. Analizar una carrera
 3. Explicar por qué un caballo quedó donde quedó
 4. Revisar una carrera contra el resultado real
 5. Analizar una carrera nueva desde un archivo JSON
 6. Probar con las carreras de carreras_prueba.json
 7. Desempeño del modelo
 8. Salir"""

def _pedir_entero(texto: str, opcional: bool = False):
    while True:
        valor = input(texto).strip()
        if opcional and not valor:
            return None
        if valor.isdecimal():
            return int(valor)
        print("  Escribí un número entero" + (" (o Enter para omitir)." if opcional else "."))

def menu():
    while True:
        print(OPCIONES)
        opcion = input("Opción: ").strip()
        print()
        if opcion == "1": # submenu
            eleccion = None
            while eleccion not in ("1", "2", "3"):
                if eleccion is not None:
                    print("  Elige una opción entre 1, 2 o 3.")
                print("Que año desea listar: \n1. 2004 (validación)\n2. 2005 (test)\n3. Volver al menú")
                eleccion = input(" Año: ").strip()
            if eleccion == "3":
                continue
            split = "val" if eleccion == "1" else "test"
            listar_carreras(split, _pedir_entero("Cantidad que desea listar (Enter = 10, máximo 50): ", opcional=True) or 10)
        elif opcion == "2":
            analizar_carrera(_pedir_entero("Número de carrera: "))
        elif opcion == "3":
            race_id = _pedir_entero("Número de carrera: ")
            explicar_caballo(race_id, _pedir_entero("Número de caballo (Enter = el favorito del modelo): ", opcional=True))
        elif opcion == "4":
            revisar_carrera(_pedir_entero("Número de carrera: "))
        elif opcion == "5":
            analizar_carrera_nueva(input("Ruta del JSON: ").strip() or CARPETA / "carrera_ejemplo.json")
        elif opcion == "6":
            probar_archivo()
        elif opcion == "7":
            desempeno()
        elif opcion == "8":
            break
        else:
            print("Opción no válida.")
        input("\n(Enter para volver al menú)")

if __name__ == "__main__":
    menu()
