"""El widget de seguridad en un navegador de verdad.

`test_paridad.py` prueba la cuenta en Node; esto prueba lo que la cuenta no
ve: que la página arranque en sus cuatro variantes, que los desplegables abran
y cierren, que el iframe embebido siga la altura del contenido, que no haya
scroll horizontal en celular y que cambiar de pregunta cambie el número.

Igual que el IVE: sin Playwright/Chrome se saltea, salvo con
`IVE_EXIGIR_NAVEGADOR=1` (la CI de Pages), donde no poder correr es un error.
"""

import functools
import http.server
import os
import threading
from pathlib import Path

import pytest

EXIGIR = bool(os.environ.get("IVE_EXIGIR_NAVEGADOR"))
if EXIGIR:
    import playwright.sync_api as playwright_api
else:
    playwright_api = pytest.importorskip("playwright.sync_api")

WEB = Path(__file__).resolve().parents[2]

# Una página que embebe el widget como lo hará el diario.
NOTA = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0"><p>Texto de la nota.</p>
<div class="seguridad-embed" data-src="/seguridad/?pregunta=pena_muerte"></div>
<script src="/seguridad/embed.js"></script><p>Sigue la nota.</p></body></html>"""


@pytest.fixture(scope="module")
def base():
    class Callado(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path.startswith("/_nota.html"):
                cuerpo = NOTA.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(cuerpo)))
                self.end_headers()
                self.wfile.write(cuerpo)
                return
            super().do_GET()

    srv = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Callado, directory=str(WEB)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture(scope="module")
def navegador():
    with playwright_api.sync_playwright() as p:
        try:
            b = p.chromium.launch(headless=True, channel="chrome")
        except Exception as e:
            if EXIGIR:
                raise
            pytest.skip(f"no hay Chrome para Playwright: {e}")
        yield b
        b.close()


def _abrir(navegador, url, ancho):
    pg = navegador.new_page(viewport={"width": ancho, "height": 900})
    errores = []
    pg.on("pageerror", lambda e: errores.append(str(e)))
    pg.goto(url)
    pg.wait_for_selector("#widget:not([hidden])", timeout=20000)
    pg.evaluate("document.fonts.ready")
    return pg, errores


@pytest.mark.parametrize("ancho", [320, 390, 1440])
@pytest.mark.parametrize("query", ["", "?pregunta=humillacion_presos",
                                   "?pregunta=pena_muerte&resumen=1"])
def test_arranca_sin_errores_y_sin_scroll_horizontal(navegador, base, query, ancho):
    pg, errores = _abrir(navegador, f"{base}/seguridad/{query}", ancho)
    assert not errores
    assert pg.text_content(".result-number").strip().endswith("%")
    assert pg.evaluate("document.documentElement.scrollWidth") <= ancho
    assert pg.is_hidden("#error")
    pg.close()


def test_pregunta_fija_sin_selector_y_con_selector_sin_fijar(navegador, base):
    pg, _ = _abrir(navegador, f"{base}/seguridad/?pregunta=cadena_perpetua", 390)
    assert pg.query_selector("#selector-pregunta") is None
    assert "cadena perpetua" in pg.text_content("#titulo")
    pg.close()

    pg, _ = _abrir(navegador, f"{base}/seguridad/", 390)
    assert pg.is_visible("#selector-pregunta")
    antes = pg.text_content("#titulo")
    pg.click('#selector-pregunta [data-slug="humillacion_presos"]')
    pg.wait_for_function("!document.getElementById('widget').classList.contains('cargando')"
                         " && document.getElementById('titulo').textContent.includes('humillación')")
    assert pg.text_content("#titulo") != antes
    assert pg.get_attribute('[data-slug="humillacion_presos"]', "aria-checked") == "true"
    pg.close()


def test_los_desplegables_arrancan_cerrados_y_abren_y_cierran(navegador, base):
    pg, _ = _abrir(navegador, f"{base}/seguridad/?pregunta=pena_muerte", 390)
    for bloque in ("#bloque-comparacion", "#bloque-metodologia"):
        cuerpo = f"{bloque} .cuerpo"
        assert pg.is_hidden(cuerpo)
        pg.click(f"{bloque} summary")
        assert pg.is_visible(cuerpo)
        pg.click(f"{bloque} summary")
        assert pg.is_hidden(cuerpo)
    pg.close()


def test_la_home_no_trae_desplegables_y_el_enlace_solo_va_al_diario(navegador, base):
    nota = "https://www.elobservador.com.uy/nacional/x-n1"
    pg, _ = _abrir(navegador, f"{base}/seguridad/?pregunta=pena_muerte&resumen=1&nota={nota}", 390)
    assert pg.query_selector("#bloque-comparacion") is None
    assert pg.query_selector("#bloque-metodologia") is None
    assert pg.get_attribute(".enlace-nota", "href") == nota
    assert pg.get_attribute(".enlace-nota", "target") == "_top"
    pg.close()

    pg, _ = _abrir(navegador, f"{base}/seguridad/?pregunta=pena_muerte&resumen=1&nota=https://malo.com/", 390)
    assert pg.query_selector(".enlace-nota") is None
    pg.close()


@pytest.mark.parametrize("ancho", [320, 390, 600])
def test_la_caja_de_portada_corta_en_la_barra_y_lleva_a_la_nota(navegador, base, ancho):
    """`?home=1` (Tomer, 14/12/2026): título, campos y barra; sin tarjeta; abajo
    "Ingrese aquí para ver más detalles" con el enlace a la nota."""
    nota = "https://www.elobservador.com.uy/nacional/x-n1"
    pg, errores = _abrir(navegador, f"{base}/seguridad/?pregunta=pena_muerte&home=1&nota={nota}", ancho)
    assert not errores
    assert pg.query_selector(".result-card") is None
    assert pg.query_selector("#bloque-metodologia") is None
    assert pg.text_content(".prob-label").strip().endswith("%")
    assert pg.text_content(".enlace-home").strip() == "Ingrese aquí para ver más detalles"
    assert pg.get_attribute(".enlace-home", "href") == nota
    assert pg.get_attribute(".enlace-home", "target") == "_top"
    assert pg.evaluate("document.documentElement.scrollWidth") <= ancho
    # Cambiar un campo mueve la barra.
    antes = pg.text_content(".prob-label")
    pg.select_option("#campos select >> nth=0", index=3)
    pg.wait_for_timeout(200)
    assert pg.text_content(".prob-label") != antes
    pg.close()


@pytest.mark.parametrize("ancho", [390, 1440])
def test_el_iframe_sigue_la_altura_al_abrir_y_cerrar(navegador, base, ancho):
    pg = navegador.new_page(viewport={"width": ancho, "height": 900})
    pg.goto(f"{base}/_nota.html")
    marco = pg.frame_locator(".seguridad-embed iframe")
    marco.locator("#widget:not([hidden])").wait_for(timeout=20000)

    def alturas():
        frame = pg.frame(name="seguridad-1")
        contenido = frame.evaluate(
            "Math.ceil(document.getElementById('widget').getBoundingClientRect().bottom + scrollY)")
        return int(pg.get_attribute(".seguridad-embed iframe", "height")), contenido

    # Se mide con la altura ya ASENTADA: el primer aviso sale antes de que
    # bajen las fuentes de Google, y con la tipografía final el widget crece.
    pg.frame(name="seguridad-1").evaluate("document.fonts.ready")
    pg.wait_for_timeout(1500)
    cerrado, contenido = alturas()
    assert abs(cerrado - contenido) <= 2

    marco.locator("#bloque-metodologia summary").click()
    pg.wait_for_function(f"+document.querySelector('.seguridad-embed iframe').height > {cerrado + 200}")
    abierto, contenido = alturas()
    assert abs(abierto - contenido) <= 2

    marco.locator("#bloque-metodologia summary").click()
    pg.wait_for_function(f"+document.querySelector('.seguridad-embed iframe').height < {abierto - 200}")
    vuelta, _ = alturas()
    assert abs(vuelta - cerrado) <= 2
    pg.close()


def test_un_fallo_tardio_de_otra_pregunta_no_tapa_la_que_se_ve(navegador, base):
    """
    Clic en B (que tarda y falla) y enseguida en C (que carga bien). Cuando B
    termina de fallar, el lector está viendo C: no puede aparecer el error.
    """
    pg, _ = _abrir(navegador, f"{base}/seguridad/", 390)

    def falla_tarde(ruta):
        pg.wait_for_timeout(1500)
        ruta.abort()

    pg.route("**/datos/cadena_perpetua.json", falla_tarde)
    # Las otras ya están en caché del prefetch; cadena perpetua se pide de
    # nuevo porque la ruta intercepta antes de la caché del navegador sólo si
    # todavía no bajó: se fuerza vaciando la caché del widget con una recarga.
    pg.reload()
    pg.wait_for_selector("#widget:not([hidden])", timeout=20000)
    pg.click('#selector-pregunta [data-slug="cadena_perpetua"]')
    pg.click('#selector-pregunta [data-slug="pena_muerte"]')
    pg.wait_for_function("document.getElementById('titulo').textContent.includes('pena de muerte')")
    pg.wait_for_timeout(2500)
    assert pg.is_visible("#widget")
    assert pg.is_hidden("#error")
    assert "pena de muerte" in pg.text_content("#titulo")
    pg.close()


def test_si_falla_al_cambiar_de_pregunta_se_queda_la_que_se_veia(navegador, base):
    pg, _ = _abrir(navegador, f"{base}/seguridad/", 390)
    pg.route("**/datos/cadena_perpetua.json", lambda r: r.abort())
    pg.reload()
    pg.wait_for_selector("#widget:not([hidden])", timeout=20000)
    titulo = pg.text_content("#titulo")
    pg.click('#selector-pregunta [data-slug="cadena_perpetua"]')
    pg.wait_for_selector(".aviso-selector:not([hidden])", timeout=10000)
    assert pg.is_visible("#widget") and pg.is_hidden("#error")
    assert pg.text_content("#titulo") == titulo
    assert pg.get_attribute('[data-slug="politico_mano_dura"]', "aria-checked") == "true"
    # Y se puede volver a intentar: sin la ruta que falla, carga.
    pg.unroute("**/datos/cadena_perpetua.json")
    pg.click('#selector-pregunta [data-slug="cadena_perpetua"]')
    pg.wait_for_function("document.getElementById('titulo').textContent.includes('cadena perpetua')")
    assert pg.is_hidden(".aviso-selector")
    pg.close()


def test_un_slug_mal_escrito_es_un_error_y_no_otra_pregunta(navegador, base):
    pg = navegador.new_page(viewport={"width": 390, "height": 900})
    pg.goto(f"{base}/seguridad/?pregunta=pena_de_muerte")
    pg.wait_for_selector("#error:not([hidden])", timeout=20000)
    assert "pena_de_muerte" in pg.text_content("#error")
    assert pg.is_hidden("#widget")
    pg.close()


def test_la_ayuda_se_abre_tocandola(navegador, base):
    pg, _ = _abrir(navegador, f"{base}/seguridad/?pregunta=pena_muerte", 390)
    assert pg.is_hidden("#ayuda-victima")
    pg.click("#campo-victima >> xpath=.. >> button.ayuda")
    assert pg.is_visible("#ayuda-victima")
    assert "12 meses" in pg.text_content("#ayuda-victima")
    pg.click("#campo-victima >> xpath=.. >> button.ayuda")
    assert pg.is_hidden("#ayuda-victima")
    pg.close()
