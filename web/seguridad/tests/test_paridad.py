"""
El widget estático de seguridad tiene que dar EXACTAMENTE lo mismo que el de
Streamlit, en todos los resultados que puede publicar.

La grilla es completa: 4 preguntas x 1.008 perfiles (4 edades x 2 sexos x 3
niveles educativos x 7 tramos ideológicos x 3 de victimización x 2 regiones) =
4.032 resultados. En cada uno se compara:

- el punto (con el mapa de recalibración de mano dura),
- el intervalo calibrado y ensanchado por la envolvente de especificación,
- la banda que decide sobre el 50%,
- el intervalo de la brecha contra el promedio nacional,
- y lo que de verdad se publica: el número, la frase sobre la mayoría y la
  línea contra el promedio nacional, carácter por carácter.

Los números se comparan con tolerancia de 1e-9: los dos lenguajes hacen la
misma cuenta en coma flotante de 64 bits pero `Math.exp` y `math.exp` pueden
diferir en el último bit. Cualquier error de porte —una dummy corrida, una
réplica de mapa que no es la suya, otro percentil— es de una magnitud que no
se confunde con eso. Los textos se comparan exactos.

Tarda unos minutos: el Python evalúa 10.000 réplicas por perfil, tres veces, en
Python puro. Es el precio de no comparar contra una muestra.
"""

import importlib.util
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

_WEB = Path(__file__).resolve().parent.parent
_ROOT = _WEB.parent.parent
sys.path.insert(0, str(_ROOT))

# `components.py` importa Streamlit arriba de todo, pero las tres funciones de
# texto que se comparan no lo usan. Para no instalar Streamlit en la CI de
# Pages sólo por eso, si no está se pone un módulo vacío en su lugar.
if importlib.util.find_spec("streamlit") is None:  # pragma: no cover
    sys.modules["streamlit"] = types.ModuleType("streamlit")

from widgets.seguridad import config as C  # noqa: E402
from widgets.seguridad import components as K  # noqa: E402
from widgets.seguridad.model import (  # noqa: E402
    load_model, predict_probability, intervalo_probabilidad, banda_decision,
    intervalo_brecha,
)

# En la CI (`IVE_EXIGIR_NODE=1`) no tener Node es un error, no un salteo: si
# no, la paridad quedaba "verde" sin haber comparado nada.
if os.environ.get("IVE_EXIGIR_NODE") and shutil.which("node") is None:
    raise RuntimeError("IVE_EXIGIR_NODE=1 y no hay node en el PATH")
necesita_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="hace falta node para correr el JS"
)

CAMPOS = ("tramo_edad", "es_mujer", "nivel_educ", "ideologia", "victima",
          "es_montevideo")


def _perfiles():
    return [
        dict(zip(CAMPOS, v)) for v in itertools.product(
            sorted(set(C.EDAD_UI_TO_CODE.values())), (0, 1),
            sorted(set(C.EDUC_UI_TO_CODE.values())),
            sorted(set(C.IDEOLOGIA_UI_TO_CODE.values())),
            sorted(set(C.VICTIMA_UI_TO_CODE.values())),
            sorted(set(C.REGION_UI_TO_CODE.values())))
    ]


def _python(slug, perfiles):
    """Lo que publica la versión Streamlit para cada perfil."""
    m = load_model(slug)
    nacional_r = round(m["prob_favor_nacional"])
    salida = []
    for p in perfiles:
        prob = predict_probability(m, **p)
        iv = intervalo_probabilidad(m, **p)
        bd = banda_decision(m, **p)
        br = intervalo_brecha(m, **p)
        _, frase = K.interpretar(prob, {"primary": ""}, iv, bd)
        salida.append({
            "prob": prob, "intervalo": list(iv), "banda": list(bd),
            "brecha": list(br),
            "numero": K.formato_pct(prob),
            "frase": frase,
            "nacional": K.formato_pct(m["prob_favor_nacional"]),
            "linea": K.brecha_nacional(round(prob), nacional_r, iv, br),
        })
    return salida


_JS = r"""
const path = require('path'), fs = require('fs');
const web = process.argv[1];
const M = require(path.join(web, 'modelo.js')).ModeloSeguridad;
const cfg = JSON.parse(fs.readFileSync(path.join(web, 'datos', 'config.json'), 'utf8'));
const modelo = JSON.parse(fs.readFileSync(path.join(web, 'datos', process.argv[2] + '.json'), 'utf8'));
const perfiles = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
process.stdout.write(JSON.stringify(perfiles.map(p => {
  const r = M.resultado(cfg, modelo, p);
  const t = M.textos(modelo, r);
  return {prob: r.prob, intervalo: r.intervalo, banda: r.banda, brecha: r.brecha,
          numero: t.numero, frase: t.frase, nacional: t.nacional, linea: t.brecha,
          corta: t.brechaCorta};
})));
"""


def _js(slug, perfiles, tmp_path):
    archivo = tmp_path / f"perfiles_{slug}.json"
    archivo.write_text(json.dumps(perfiles), encoding="utf-8")
    salida = subprocess.run(
        ["node", "-e", _JS, str(_WEB), slug, str(archivo)],
        capture_output=True, text=True, check=True, timeout=600,
    ).stdout
    return json.loads(salida)


@necesita_node
@pytest.mark.parametrize("slug", C.SLUGS)
def test_la_grilla_completa_publica_lo_mismo_en_python_y_en_js(slug, tmp_path):
    perfiles = _perfiles()
    assert len(perfiles) == 1008, f"la grilla no está completa: {len(perfiles)}"

    py = _python(slug, perfiles)
    js = _js(slug, perfiles, tmp_path)
    assert len(js) == len(py)

    peor = 0.0
    fallos = []
    for p, a, b in zip(perfiles, py, js):
        for clave in ("prob",):
            peor = max(peor, abs(a[clave] - b[clave]))
        for clave in ("intervalo", "banda", "brecha"):
            for x, y in zip(a[clave], b[clave]):
                peor = max(peor, abs(x - y))
        textos = [c for c in ("numero", "frase", "nacional", "linea") if a[c] != b[c]]
        # La web muestra la línea CORTA: tiene que afirmar exactamente donde
        # afirma la de Streamlit, con la misma cifra, y callar en el resto.
        if "este perfil está" in a["linea"]:
            esperada = " · " + a["linea"].split(" ", 1)[1]
        else:
            esperada = ""
        if b["corta"] != esperada:
            textos.append("corta")
            a = {**a, "corta": esperada}
        if (textos or peor > 1e-9) and len(fallos) < 5:
            fallos.append((p, textos, {c: (a[c], b[c]) for c in textos}, peor))

    assert not fallos, f"«{slug}»: perfiles con distinto resultado: {fallos}"
    assert peor < 1e-9

    # Que la grilla no haya pasado por vacío: tiene que haber abstenciones Y
    # afirmaciones, en la mayoría y en la brecha. Un JS que devolviera siempre
    # la misma frase empataría con un Python roto igual.
    frases = {r["frase"] for r in js}
    assert len(frases) >= 2, f"«{slug}»: una sola frase en toda la grilla"


@necesita_node
def test_los_extremos_se_publican_como_menos_de_uno(tmp_path):
    """
    Humillación tiene perfiles con estimaciones entre 0,18% y 0,5% que se
    publicaban como «0%». Tienen que salir «<1%» también en el JS.
    """
    perfiles = _perfiles()
    js = _js("humillacion_presos", perfiles, tmp_path)
    assert any(r["numero"] == "<1%" for r in js)


@pytest.mark.parametrize("slug", C.SLUGS)
def test_los_datos_del_web_son_los_del_modelo_entrenado(slug):
    """
    `web/seguridad/datos/<slug>.json` es una copia del artefacto entrenado. Un
    reentrenamiento sin re-exportar dejaría publicados los coeficientes viejos.
    """
    web = json.loads((_WEB / "datos" / f"{slug}.json").read_text(encoding="utf-8"))
    m = load_model(slug)
    assert web["coefficients"] == m["coefficients"]
    assert web["bootstrap"]["replicas"] == m["bootstrap"]["replicas"]
    assert web["bootstrap"]["nacional"] == m["bootstrap"]["nacional"]
    assert web["contrato"] == C.huella_contrato(slug)
    assert web["nivel_calibrado"] == m["nivel_calibrado"]
    if slug in C.PREGUNTAS_A_RECALIBRAR:
        assert web["calibracion"]["replicas"] == m["calibracion"]["replicas"]
    else:
        assert "calibracion" not in web
    # La envolvente tiene que estar: sin ella los intervalos salen más
    # angostos con la pantalla idéntica (ver model.load_envolvente).
    assert len(web["envolvente"]["perfiles"]) == 1008


def test_el_web_no_publica_lo_que_no_usa():
    for slug in C.SLUGS:
        web = json.loads((_WEB / "datos" / f"{slug}.json").read_text(encoding="utf-8"))
        for clave in ("coefficients_neutral", "odds_ratios", "model_info_neutral"):
            assert clave not in web


def test_el_perfil_que_abre_es_el_de_streamlit():
    """
    Los índices por defecto del exportador están escritos a mano porque
    `components.render_inputs()` los tiene como literales. Se leen de ahí.
    """
    fuente = Path(K.__file__).read_text(encoding="utf-8")
    cuerpo = fuente[fuente.index("def render_inputs"):fuente.index("def render_probability_bar")]
    literales = [int(x) for x in re.findall(r"index=(\d+)", cuerpo)]
    cfg = json.loads((_WEB / "datos" / "config.json").read_text(encoding="utf-8"))
    d = cfg["indices_defecto"]
    # Orden de aparición en render_inputs: edad, sexo, educación, (ideología
    # usa la constante), víctima, región.
    assert literales == [d["tramo_edad"], d["es_mujer"], d["nivel_educ"],
                         d["victima"], d["es_montevideo"]]
    assert d["ideologia"] == C.IDEOLOGIA_INDICE_DEFECTO


@necesita_node
@pytest.mark.parametrize("valor, esperado", [
    (66.95, 67), (0.5, 0), (1.5, 2), (2.5, 2), (49.5, 50), (50.5, 50),
    (76.5000000001, 77), (77.4999999999, 77), (-0.5, 0),
])
def test_el_redondeo_del_js_es_el_de_python(valor, esperado):
    salida = subprocess.run(
        ["node", "-e",
         f"const M=require('{_WEB}/modelo.js').ModeloSeguridad;"
         f"process.stdout.write(String(M.redondear({valor})))"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert int(salida) == esperado == round(valor)


@necesita_node
@pytest.mark.parametrize("url, esperado", [
    ("https://www.elobservador.com.uy/nacional/x-n123", "https://www.elobservador.com.uy/nacional/x-n123"),
    ("https://elobservador.com.uy/", "https://elobservador.com.uy/"),
    ("http://www.elobservador.com.uy/x", None),
    ("https://elobservador.com.uy.malo.com/x", None),
    ("https://malo.com/?elobservador.com.uy", None),
    ("javascript:alert(1)", None),
])
def test_el_enlace_a_la_nota_solo_va_al_diario(url, esperado):
    salida = subprocess.run(
        ["node", "-e",
         f"const M=require('{_WEB}/modelo.js').ModeloSeguridad;"
         f"process.stdout.write(JSON.stringify(M.enlaceNota([{json.dumps(url)}])))"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert json.loads(salida) == esperado


@necesita_node
@pytest.mark.parametrize("slug", C.SLUGS)
def test_la_comparacion_por_grupos_y_los_neutrales_son_los_de_python(slug):
    """
    Lo que la tarjeta y el desplegable muestran fuera del perfil: el «Aparte,
    N%» y cada cifra de grupo con su diferencia. Python: el `:.0f` de
    `render_result_card` y la cuenta de `render_comparisons`.
    """
    m = load_model(slug)
    nac = m["prob_favor_nacional"]
    esperado = {"neutral": f"{m['prob_neutral_nacional']:.0f}%", "grupos": {}}
    for k, v in m["stats_by_group"].items():
        d = round(v) - round(nac)
        delta = (f"{'+' if d > 0 else '−'}{abs(d)}pp" if d else "igual al promedio")
        esperado["grupos"][k] = [f"{round(v)}%", delta]
    js = r"""
      const fs = require('fs'), path = require('path');
      const M = require(path.join(process.argv[1], 'modelo.js')).ModeloSeguridad;
      const m = JSON.parse(fs.readFileSync(path.join(process.argv[1], 'datos', process.argv[2] + '.json'), 'utf8'));
      const g = {};
      for (const [k, v] of Object.entries(m.stats_by_group)) {
        const c = M.cifraGrupo(v, m.prob_favor_nacional); g[k] = [c.valor, c.delta];
      }
      process.stdout.write(JSON.stringify({neutral: M.pctNeutral(m.prob_neutral_nacional), grupos: g}));
    """
    salida = subprocess.run(["node", "-e", js, str(_WEB), slug],
                            capture_output=True, text=True, check=True).stdout
    assert json.loads(salida) == esperado
