"""
Exporta los modelos del widget de seguridad al formato que lee la versión
estática (`web/seguridad/`).

    python scripts/exportar_seguridad_web.py              # escribe
    python scripts/exportar_seguridad_web.py --verificar  # sólo compara

QUÉ ESCRIBE

- `web/seguridad/datos/config.json`: las cuatro preguntas, las opciones de cada
  desplegable con su código y los índices que arrancan elegidos. Es chico y se
  carga primero, así que el selector y el formulario se dibujan sin esperar a
  los modelos.
- `web/seguridad/datos/<slug>.json`: un archivo por pregunta con TODO lo que
  hace falta para reproducir el Python: coeficientes, las réplicas bootstrap
  con su tasa nacional apareada, el mapa de recalibración (central y por
  réplica) y la envolvente de especificación de esa pregunta.

LOS NÚMEROS SE COPIAN TAL CUAL, sin redondear ni recodificar. El JS tiene que
dar exactamente lo mismo que `widgets/seguridad/model.py`, y la forma más
segura de que eso pase es que lea los mismos valores que lee el Python. Lo que
se saca es sólo lo que el widget no usa: el modelo de neutralidad por perfil
(la tarjeta muestra la tasa general), los odds ratios y el `C` de cada réplica.

`--verificar` regenera en memoria y compara contra lo que hay en disco: es lo
que corre la CI de Pages para que un reentrenamiento sin re-exportar no deje
publicados los coeficientes viejos.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from widgets.seguridad import config as C  # noqa: E402
from widgets.seguridad.model import load_model, load_envolvente  # noqa: E402

DESTINO = ROOT / "web" / "seguridad" / "datos"

# Claves del JSON entrenado que viajan al navegador. Lo que no está acá no se
# publica: ver el docstring.
CLAVES_MODELO = (
    "pregunta_slug", "contrato", "nivel_calibrado", "predictores",
    "pregunta_titulo", "pregunta_titulo_corto", "pregunta_etiqueta",
    "pregunta_enunciado", "pregunta_afirma",
    "coefficients", "prob_favor_nacional", "prob_neutral_nacional",
    "stats_by_group", "referencias", "cobertura_perfiles",
    "tamanio_tramos_ideologicos", "model_info", "fuente", "credito",
    "entrenado", "robustez",
)

# Los índices que arrancan elegidos, los mismos que los `index=` de
# `components.render_inputs()`. Ese módulo importa Streamlit, así que no se
# importa acá; `tests/test_paridad.py` los compara contra él.
INDICES_DEFECTO = {
    "tramo_edad": 1,      # 30-44 años
    "es_mujer": 0,        # Hombre
    "nivel_educ": 2,      # Terciaria completa o más
    "ideologia": C.IDEOLOGIA_INDICE_DEFECTO,
    "victima": 0,         # No
    "es_montevideo": 1,   # Interior
}


def _opciones(mapa):
    return [{"etiqueta": k, "codigo": v} for k, v in mapa.items()]


def armar_config():
    return {
        "preguntas": [
            {"slug": s, "etiqueta": C.PREGUNTAS[s]["etiqueta"],
             "titulo": C.PREGUNTAS[s]["titulo"],
             "titulo_corto": C.PREGUNTAS[s]["titulo_corto"]}
            for s in C.SLUGS
        ],
        "pregunta_defecto": C.PREGUNTA_DEFECTO,
        "campos": {
            "tramo_edad": _opciones(C.EDAD_UI_TO_CODE),
            "es_mujer": _opciones({"Hombre": 0, "Mujer": 1}),
            "nivel_educ": _opciones(C.EDUC_UI_TO_CODE),
            "ideologia": _opciones(C.IDEOLOGIA_UI_TO_CODE),
            "victima": _opciones(C.VICTIMA_UI_TO_CODE),
            "es_montevideo": _opciones(C.REGION_UI_TO_CODE),
        },
        "indices_defecto": INDICES_DEFECTO,
        # Para armar las dummies ideológicas igual que `build_features()`:
        # recorriendo los tramos en orden y salteando la referencia.
        "ideol_tramos": [[n, a, b, e] for n, a, b, e in C.ESPEC_CRUDA["ideol_tramos"]],
        "ideol_referencia": C.ESPEC_CRUDA["ideol_referencia"],
        "predictores": list(C.PREDICTORES),
        "predictores_ocultos": list(C.PREDICTORES_OCULTOS),
    }


def armar_modelo(slug, envolvente):
    m = load_model(slug)
    web = {k: m[k] for k in CLAVES_MODELO if k in m}
    boot = m["bootstrap"]
    web["bootstrap"] = {k: boot[k] for k in ("orden", "replicas", "nacional")}
    if m.get("calibracion"):
        cal = m["calibracion"]
        web["calibracion"] = {k: cal[k] for k in ("grilla", "valores", "replicas")}
    pregunta = (envolvente or {}).get("preguntas", {}).get(slug)
    if pregunta:
        web["envolvente"] = {"contrato": pregunta["contrato"],
                             "perfiles": pregunta["perfiles"]}
    return web


def archivos():
    env = load_envolvente()
    salida = {"config.json": armar_config()}
    for slug in C.SLUGS:
        salida[f"{slug}.json"] = armar_modelo(slug, env)
    return salida


def serializar(obj):
    # Sin espacios: los modelos pesan 1,5-2,7 MB y Pages los sirve
    # comprimidos, pero el lector los baja igual.
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verificar", action="store_true",
                    help="no escribe: falla si lo exportado quedó viejo")
    args = ap.parse_args()

    viejos = []
    for nombre, obj in archivos().items():
        ruta = DESTINO / nombre
        texto = serializar(obj)
        if args.verificar:
            if not ruta.exists() or ruta.read_text(encoding="utf-8") != texto:
                viejos.append(nombre)
        else:
            DESTINO.mkdir(parents=True, exist_ok=True)
            ruta.write_text(texto, encoding="utf-8")
            print(f"{ruta.relative_to(ROOT)}: {len(texto.encode()) // 1024} KB")

    if viejos:
        sys.exit("web/seguridad/datos quedó desactualizado respecto de "
                 "widgets/seguridad/modelos en: " + ", ".join(viejos) +
                 ". Corré `python scripts/exportar_seguridad_web.py`.")
    if args.verificar:
        print("datos del widget de seguridad sincronizados")


if __name__ == "__main__":
    main()
