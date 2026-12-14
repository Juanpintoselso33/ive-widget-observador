/* ===========================================================================
   Widget de seguridad pública — El Observador. Versión estática.

   Todo corre en el navegador: punto, intervalo calibrado, banda de decisión y
   brecha contra el promedio nacional salen de las 10.000 réplicas bootstrap
   que trae cada `datos/<pregunta>.json`. La cuenta es un porte literal de
   `widgets/seguridad/model.py` y vive en modelo.js; `tests/test_paridad.py`
   la compara contra el Python en los 4.032 resultados posibles.

   VERSIONES, por la URL del iframe:
     (nada)                  las cuatro preguntas con selector
     ?pregunta=pena_muerte   una sola, sin selector (las notas de a una)
     ?resumen=1              la versión corta para la home
     &nota=https://…         en la home, enlace a la nota ampliada
     ?home=1                 la caja de la portada (pedido de Tomer, 14/12/2026):
                             corta en la barra, sin tarjeta, y abajo una línea
                             "Ingrese aquí para ver más detalles" con `&nota=`
   =========================================================================== */

(function () {
  "use strict";

  var M = window.ModeloSeguridad;

  // [clave, etiqueta, ayuda]. El orden en el DOM es por COLUMNAS —quién sos
  // de un lado, qué pensás y qué te pasó del otro— como en la versión
  // Streamlit; el CSS los acomoda con `grid-auto-flow: column`.
  var CAMPOS = [
    ["tramo_edad", "Edad", "Tu tramo de edad"],
    ["es_mujer", "Sexo", "La encuesta relevó esta variable de forma binaria, así que el modelo sólo puede estimar sobre esas dos categorías."],
    ["nivel_educ", "Nivel educativo", "El máximo nivel que alcanzaste"],
    ["ideologia", "Ideología", "En política se habla normalmente de izquierda y derecha. En una escala de 0 a 10, ¿dónde te ubicarías? Los números entre paréntesis son los valores de esa escala."],
    // Etiqueta corta: la pregunta entera partía en dos renglones a media
    // columna de celular y abría un hueco en la fila. Va completa en la ayuda.
    ["victima", "Víctima de delito", "¿Fuiste víctima de un delito en los últimos 12 meses?"],
    ["es_montevideo", "Región", null]
  ];

  // Las dimensiones del bloque comparativo, en orden de lectura (izquierda a
  // derecha, menor a mayor) y no por valor. `components.GRUPOS_ORDEN`.
  function gruposOrden(cfg) {
    return [
      ["Ideología", cfg.ideol_tramos.map(function (t) { return "ideol_" + t[0]; })],
      ["Victimización", ["victima", "no_victima"]],
      ["Educación", ["educ_secundaria", "educ_ter_incompleta", "educ_ter_completa"]],
      ["Edad", ["edad_18_29", "edad_60_plus"]],
      ["Sexo", ["hombres", "mujeres"]],
      ["Región", ["montevideo", "interior"]]
    ];
  }

  function gruposLabel(cfg) {
    var l = {
      victima: "Fue víctima de un delito", no_victima: "No fue víctima",
      hombres: "Hombres", mujeres: "Mujeres",
      montevideo: "Montevideo", interior: "Interior",
      edad_18_29: "18 a 29 años", edad_60_plus: "60 años o más",
      educ_secundaria: "Secundaria o menos",
      educ_ter_incompleta: "Terciaria incompleta",
      educ_ter_completa: "Terciaria completa"
    };
    cfg.ideol_tramos.forEach(function (t) { l["ideol_" + t[0]] = t[3]; });
    return l;
  }

  // ---------------------------------------------------------------------
  // Utilidades
  // ---------------------------------------------------------------------

  function crear(tag, clase, texto) {
    var el = document.createElement(tag);
    if (clase) el.className = clase;
    if (texto !== undefined && texto !== null) el.textContent = texto;
    return el;
  }

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function enumerar(items) {
    if (!items.length) return "";
    if (items.length === 1) return items[0];
    return items.slice(0, -1).join(", ") + " y " + items[items.length - 1];
  }

  // Los decimales con coma, como se escriben en el diario.
  function num(v) {
    return v === undefined || v === null ? "—" : String(v).replace(".", ",");
  }

  // Miles con punto: 3.377, no 3377.
  function miles(v) {
    return v === undefined || v === null ? "—" : String(v).replace(/\B(?=(\d{3})+(?!\d))/g, ".");
  }

  var cache = {};
  function cargar(nombre) {
    if (!cache[nombre]) {
      cache[nombre] = fetch("datos/" + nombre + ".json").then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status + " en " + nombre);
        return r.json();
      });
      // Si falla, que el próximo intento vuelva a pedirlo en vez de reusar
      // la promesa rechazada para siempre.
      cache[nombre].catch(function () { delete cache[nombre]; });
    }
    return cache[nombre];
  }

  // ---------------------------------------------------------------------
  // Formulario
  // ---------------------------------------------------------------------

  function construirCampos(contenedor, cfg, alCambiar) {
    CAMPOS.forEach(function (campo) {
      var clave = campo[0];
      var opciones = cfg.campos[clave];
      var div = crear("div", "campo");
      var id = "campo-" + clave;

      var lab = crear("label", null, campo[1]);
      lab.setAttribute("for", id);
      if (campo[2]) {
        // Un botón y no un `span` con `title`: el `title` no se ve en un
        // celular, y ahí la ayuda es la única forma de leer la escala
        // ideológica o la pregunta completa de victimización. Al tocarlo
        // abre el texto debajo de la etiqueta; vuelve a tocarlo y se cierra.
        var ayuda = crear("button", "ayuda", "?");
        ayuda.type = "button";
        ayuda.title = campo[2];
        ayuda.setAttribute("aria-label", "Ayuda: " + campo[1]);
        ayuda.setAttribute("aria-expanded", "false");
        var texto = crear("div", "ayuda-texto", campo[2]);
        texto.id = "ayuda-" + clave;
        texto.hidden = true;
        ayuda.setAttribute("aria-controls", texto.id);
        ayuda.addEventListener("click", function (e) {
          e.preventDefault();  // dentro del <label> enfocaría el desplegable
          texto.hidden = !texto.hidden;
          this.setAttribute("aria-expanded", texto.hidden ? "false" : "true");
        });
        lab.appendChild(ayuda);
      }

      var sel = document.createElement("select");
      sel.id = id;
      sel.dataset.clave = clave;
      opciones.forEach(function (o, i) {
        var opt = document.createElement("option");
        opt.textContent = o.etiqueta;
        opt.value = String(i);
        sel.appendChild(opt);
      });
      sel.value = String(cfg.indices_defecto[clave]);
      sel.addEventListener("change", alCambiar);

      div.appendChild(lab);
      div.appendChild(sel);
      // El texto de ayuda va DEBAJO del desplegable: arriba corría el
      // desplegable y desalineaba la fila al abrirlo.
      if (campo[2]) div.appendChild(texto);
      contenedor.appendChild(div);
    });
  }

  /** El perfil con los CÓDIGOS de config.py, a partir de los índices elegidos. */
  function leerPerfil(contenedor, cfg) {
    var p = {};
    CAMPOS.forEach(function (campo) {
      var clave = campo[0];
      var i = parseInt(contenedor.querySelector('[data-clave="' + clave + '"]').value, 10);
      p[clave] = cfg.campos[clave][i].codigo;
    });
    return p;
  }

  function construirSelector(raiz, cfg, actual, alElegir) {
    raiz.hidden = false;
    raiz.appendChild(crear("span", "selector-etiqueta", "Elegí la medida:"));
    var botones = cfg.preguntas.map(function (q, i) {
      var b = crear("button", "solapa", q.etiqueta);
      b.type = "button";
      b.setAttribute("role", "radio");
      b.dataset.slug = q.slug;
      b.addEventListener("click", function () { alElegir(q.slug); });
      b.addEventListener("keydown", function (e) {
        var salto = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
        if (!salto) return;
        e.preventDefault();
        var j = (i + salto + botones.length) % botones.length;
        botones[j].focus();
        alElegir(cfg.preguntas[j].slug);
      });
      raiz.appendChild(b);
      return b;
    });
    function marcar(slug) {
      botones.forEach(function (b) {
        var si = b.dataset.slug === slug;
        b.setAttribute("aria-checked", si ? "true" : "false");
        b.tabIndex = si ? 0 : -1;
      });
    }
    marcar(actual);
    return marcar;
  }

  // ---------------------------------------------------------------------
  // Resultado
  // ---------------------------------------------------------------------

  function pintarResultado(n, modelo, r) {
    var t = M.textos(modelo, r);
    n.indicador.style.left = r.prob + "%";
    n.pastilla.textContent = t.numero;
    n.numero.textContent = t.numero;
    n.frase.textContent = t.frase;
    n.nacional.textContent = t.nacional;
    n.brecha.textContent = t.brechaCorta;
    // El color sigue al signo: azul arriba del promedio, naranja abajo. No
    // valora la medida, dice de qué lado del promedio cae el perfil.
    n.brecha.className = "result-nacional-diff" +
      (t.signo > 0 ? " grupo-celda-delta--sube" : t.signo < 0 ? " grupo-celda-delta--baja" : "");
    n.refGrupos.innerHTML = "Tu perfil: <strong>" + esc(t.numero) + "</strong> · " +
      "promedio nacional: <strong>" + esc(t.nacional) + "</strong>";
  }

  function pintarPregunta(cfg, modelo, resumen) {
    document.getElementById("titulo").textContent = modelo.pregunta_titulo;
    if (!resumen) {
      construirComparacion(document.getElementById("comparacion"), cfg, modelo);
      document.getElementById("metodologia").innerHTML = metodologiaHtml(cfg, modelo);
      document.getElementById("pie-completo").innerHTML =
        "<strong>El Observador</strong> | " + esc(modelo.fuente || "Encuesta El Observador") +
        "<br>" + esc(modelo.credito || "");
    }
  }

  function construirComparacion(raiz, cfg, modelo) {
    raiz.textContent = "";
    var stats = modelo.stats_by_group || {};
    var labels = gruposLabel(cfg);
    var nacionalR = M.redondear(modelo.prob_favor_nacional);

    var dims = gruposOrden(cfg).map(function (d) {
      return [d[0], d[1].filter(function (k) {
        return stats[k] !== undefined && stats[k] !== null && labels[k];
      })];
    }).filter(function (d) { return d[1].length; });
    if (!dims.length) return;

    var solapas = crear("div", "solapas");
    solapas.setAttribute("role", "tablist");
    solapas.setAttribute("aria-label", "Dimensiones de comparación");
    var botones = [], paneles = [];

    function activar(i) {
      botones.forEach(function (b, j) {
        b.setAttribute("aria-selected", j === i ? "true" : "false");
        b.tabIndex = j === i ? 0 : -1;
      });
      paneles.forEach(function (p, j) { p.hidden = j !== i; });
    }

    dims.forEach(function (d, i) {
      var b = crear("button", "solapa", d[0]);
      b.type = "button";
      b.setAttribute("role", "tab");
      b.id = "solapa-" + i;
      b.setAttribute("aria-controls", "panel-" + i);
      var panel = crear("div", "grupo-cifras");
      panel.setAttribute("role", "tabpanel");
      panel.id = "panel-" + i;
      panel.setAttribute("aria-labelledby", "solapa-" + i);

      d[1].forEach(function (k) {
        var v = stats[k];
        var celda = crear("div", "grupo-celda");
        celda.appendChild(crear("div", "grupo-celda-label", labels[k]));
        // La cifra y la diferencia salen de modelo.js, donde la paridad las
        // compara contra el Python.
        var c = M.cifraGrupo(v, modelo.prob_favor_nacional);
        celda.appendChild(crear("div", "grupo-celda-valor", c.valor));
        celda.appendChild(crear("div", "grupo-celda-delta" +
          (c.signo ? " grupo-celda-delta--" + (c.signo > 0 ? "sube" : "baja") : ""), c.delta));
        panel.appendChild(celda);
      });

      b.addEventListener("click", function () { activar(i); });
      b.addEventListener("keydown", function (e) {
        var salto = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        var dest = null;
        if (salto) dest = (i + salto + dims.length) % dims.length;
        else if (e.key === "Home") dest = 0;
        else if (e.key === "End") dest = dims.length - 1;
        if (dest === null) return;
        e.preventDefault();
        activar(dest);
        botones[dest].focus();
      });
      solapas.appendChild(b);
      botones.push(b);
      paneles.push(panel);
    });

    raiz.appendChild(solapas);
    paneles.forEach(function (p) { raiz.appendChild(p); });
    raiz.appendChild(crear("div", "grupo-nota-ref",
      "A favor en cada grupo de la encuesta, sin ajustar por lo demás. La diferencia es contra el promedio nacional (" + nacionalR + "%)."));
    activar(0);
  }

  /**
   * La ficha técnica, corta y para lectores: el molde del IVE ("¿Cómo
   * funciona este modelo?", cinco puntos). El detalle técnico —calibración
   * de cobertura, envolvente de especificación, validación ordinal— está en
   * `widgets/seguridad/WIDGET_README.md`, que es donde lo leen los pares; en
   * la nota sólo alargaba (Juan, 9/12/2026).
   */
  function metodologiaHtml(cfg, modelo) {
    var info = modelo.model_info || {};
    var cob = modelo.cobertura_perfiles || {};
    var tam = modelo.tamanio_tramos_ideologicos || {};
    var neutral = modelo.prob_neutral_nacional;
    var extremos = cfg.ideol_tramos.filter(function (t) {
      return tam["ideol_" + t[0]] !== undefined && (t[0] === "izq_extrema" || t[0] === "der_extrema");
    }).map(function (t) { return esc(t[3].toLowerCase()) + " (" + tam["ideol_" + t[0]] + " casos)"; });
    var orden = modelo.robustez
      ? ""
      : "<li>Todavía no se verificó qué diferencias entre grupos se sostienen con otra forma de " +
        "estimar: tomá el orden con reserva.</li>";

    return "<p class=\"ficha-enunciado\">Frase leída a los encuestados: <em>«" +
      esc(modelo.pregunta_enunciado) + "»</em>. El porcentaje es la proporción que se declara de acuerdo.</p>" +
      "<p>Este widget usa un <strong>modelo de regresión logística</strong> entrenado con la " +
      "encuesta de seguridad pública de El Observador, la UMAD y Juan Pablo Ferreira (mayo de 2026), " +
      "ponderada para representar a la población.</p><ul>" +
      "<li>El porcentaje es entre quienes tienen <strong>opinión formada</strong>" +
      (neutral !== undefined ? ": el " + M.pctNeutral(neutral) + " que no toma posición queda afuera" : "") +
      ".</li>" +
      "<li>Describe tendencias de grupo, no predice qué piensa una persona ni explica causas.</li>" +
      "<li>Con unas " + miles(info.n_efectivo_kish) + " respuestas efectivas el margen es amplio. No se " +
      "muestra, pero decide lo que dice la tarjeta: si no alcanza, no afirma de qué lado está la " +
      "mayoría ni que el perfil difiera del promedio.</li>" +
      "<li>De " + miles(cob.posibles) + " combinaciones posibles, " + miles(cob.observados) +
      " aparecen en la encuesta; las demás se estiman a partir de perfiles parecidos." +
      (extremos.length ? " Los grupos más chicos son " + enumerar(extremos) + "." : "") + "</li>" +
      orden + "</ul>" +
      "<p class=\"ficha-datos\">" + miles(info.n_encuesta) + " encuestados · " + miles(info.n) +
      " con opinión formada · pseudo-R² " + num(info.mcfadden_r2) + "</p>";
  }

  // ---------------------------------------------------------------------
  // Disposición de la versión resumida (igual que el IVE)
  // ---------------------------------------------------------------------

  function acomodarResumen() {
    var raiz = document.getElementById("widget");
    var campos = document.getElementById("campos");
    var tarjeta = raiz.querySelector(".result-card");
    var barra = raiz.querySelector(".prob-bar-wrapper");
    var fila = crear("div", "fila-apaisada");
    campos.parentNode.insertBefore(fila, campos);

    var actual = null;
    function aplicar() {
      var modo = M.disposicion(raiz.parentNode.getBoundingClientRect().width);
      if (modo === actual) return;
      actual = modo;
      var conFoco = document.activeElement;
      if (modo === "columnas") {
        raiz.classList.add("apaisado");
        fila.appendChild(campos);
        fila.appendChild(tarjeta);
      } else {
        raiz.classList.remove("apaisado");
        fila.parentNode.insertBefore(campos, fila);
        barra.parentNode.insertBefore(tarjeta, barra.nextSibling);
      }
      if (conFoco && conFoco !== document.activeElement && raiz.contains(conFoco)) {
        conFoco.focus({ preventScroll: true });
      }
    }
    aplicar();
    window.addEventListener("resize", aplicar);
  }

  /**
   * Si la opción elegida no entra en su desplegable, baja la letra de TODOS,
   * parejo, con piso de 11px. Mismo mecanismo que el IVE: en celular
   * "Terciaria completa o más" o "Extrema izquierda (0)" no entran a media
   * columna.
   */
  var LETRA_MINIMA = 11;
  function ajustarLetraDesplegables() {
    var lienzo = document.createElement("canvas").getContext("2d");
    var selects = [].slice.call(document.querySelectorAll("#campos select"));
    function ajustar() {
      selects.forEach(function (s) { s.style.fontSize = ""; });
      var letra = Infinity;
      selects.forEach(function (s) {
        var cs = getComputedStyle(s);
        var base = parseFloat(cs.fontSize);
        var util = s.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
        lienzo.font = cs.fontWeight + " " + base + "px " + cs.fontFamily;
        var ancho = lienzo.measureText(s.options[s.selectedIndex].text).width;
        var entra = ancho > util && util > 0 ? Math.floor(base * util / ancho * 10) / 10 : base;
        letra = Math.min(letra, entra);
      });
      var base0 = parseFloat(getComputedStyle(selects[0]).fontSize);
      if (letra < base0) {
        var px = Math.max(LETRA_MINIMA, letra) + "px";
        selects.forEach(function (s) { s.style.fontSize = px; });
      }
    }
    selects.forEach(function (s) { s.addEventListener("change", ajustar); });
    ajustar();
    window.addEventListener("resize", ajustar);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(ajustar);
  }

  // ---------------------------------------------------------------------
  // Altura para el iframe
  // ---------------------------------------------------------------------

  /**
   * Avisa al que embebe cuánto mide el CONTENIDO (no el documento, que dentro
   * de un iframe mide lo que el iframe ya mide). Ver el IVE para la historia.
   */
  function avisarAltura() {
    if (window.parent === window) return;
    var raiz = document.getElementById("widget");
    if (!raiz || raiz.hidden) raiz = document.getElementById("error");
    if (!raiz) return;
    var alto = Math.ceil(raiz.getBoundingClientRect().bottom + window.scrollY);
    window.parent.postMessage({ tipo: "seguridad-widget:alto", alto: alto, id: window.name || null }, "*");
  }

  function vigilarAltura() {
    avisarAltura();
    if (typeof ResizeObserver === "function") {
      new ResizeObserver(avisarAltura).observe(document.documentElement);
    }
    window.addEventListener("resize", avisarAltura);
    // Abrir o cerrar un desplegable cambia el alto: el ResizeObserver lo ve,
    // y esto es por si el navegador no lo tiene.
    document.addEventListener("toggle", avisarAltura, true);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(avisarAltura);
    [120, 400, 1200].forEach(function (ms) { setTimeout(avisarAltura, ms); });
  }

  // ---------------------------------------------------------------------
  // Arranque
  // ---------------------------------------------------------------------

  function error(e) {
    var aviso = document.getElementById("error");
    document.getElementById("widget").hidden = true;
    aviso.hidden = false;
    aviso.textContent = "No se pudo cargar el modelo (" + e.message + ").";
    avisarAltura();
  }

  function iniciar(cfg) {
    var q = new URLSearchParams(window.location.search);
    var home = M.parametroActivo(q.getAll("home"));
    // La caja de portada es una versión resumida más corta: hereda todo lo
    // del resumen y además corta después de la barra.
    var resumen = home || M.parametroActivo(q.getAll("resumen"));
    var fija = M.preguntaFija(cfg, q.getAll("pregunta"));
    // Un `?pregunta=` que no existe es un error del embed, no un pedido de
    // las cuatro con selector: caer al selector en silencio publicaba otra
    // pregunta en la nota sin que nadie lo notara (lo marcó la revisión).
    if (!fija && q.getAll("pregunta").length) {
      throw new Error("no existe la pregunta «" + q.getAll("pregunta").pop() +
        "»; las válidas son " + cfg.preguntas.map(function (x) { return x.slug; }).join(", "));
    }
    var nota = M.enlaceNota(q.getAll("nota"));
    var slug = fija || cfg.pregunta_defecto;

    var w = document.getElementById("widget");
    var campos = document.getElementById("campos");
    var nodos = {
      indicador: w.querySelector(".prob-indicator"),
      pastilla: w.querySelector(".prob-label"),
      numero: w.querySelector(".result-number"),
      frase: document.getElementById("frase"),
      nacional: document.getElementById("nacional"),
      brecha: document.getElementById("brecha"),
      refGrupos: document.getElementById("referencia-grupos")
    };

    if (resumen) {
      w.classList.add("resumen");
      ["bloque-comparacion", "bloque-metodologia", "pie-completo"]
        .forEach(function (id) { document.getElementById(id).remove(); });
      var pie = document.getElementById("pie-caja");
      pie.textContent = "Encuesta El Observador-UMAD-Ferreira, mayo de 2026.";
      if (home) {
        w.classList.add("home");
        // Sin tarjeta, el porcentaje lo anuncia la pastilla de la barra.
        var tarjeta = w.querySelector(".result-card");
        tarjeta.parentNode.removeChild(tarjeta);
        var pastilla = w.querySelector(".prob-label");
        pastilla.setAttribute("role", "status");
        pastilla.setAttribute("aria-live", "polite");
        pie.textContent = "";
        pie.className = "pie-home";
        if (nota) {
          var mas = crear("a", "enlace-home", "Ingrese aquí para ver más detalles");
          mas.href = nota;
          mas.target = "_top";
          pie.appendChild(mas);
        }
      } else if (nota) {
        var a = crear("a", "enlace-nota", "Ver la nota completa →");
        a.href = nota;
        // La home es la página que embebe: el enlace tiene que reemplazarla,
        // no abrirse adentro del iframe.
        a.target = "_top";
        pie.appendChild(document.createTextNode(" "));
        pie.appendChild(a);
      }
    } else {
      document.getElementById("pie-caja").remove();
    }

    var modelo = null;
    function actualizar() {
      if (!modelo) return;
      pintarResultado(nodos, modelo, M.resultado(cfg, modelo, leerPerfil(campos, cfg)));
    }

    var pedido = 0;
    var slugVisible = null;
    var avisoSelector = crear("p", "aviso-selector", "No se pudo cargar esa pregunta. Probá de nuevo.");
    avisoSelector.setAttribute("role", "alert");
    avisoSelector.hidden = true;
    function elegir(s) {
      if (marcar) marcar(s);
      var mio = ++pedido;
      w.classList.add("cargando");
      return cargar(s).then(function (m) {
        if (mio !== pedido) return;  // el lector ya eligió otra
        if (m.pregunta_slug !== s) throw new Error("el archivo de «" + s + "» es de otra pregunta");
        modelo = m;
        slugVisible = s;
        avisoSelector.hidden = true;
        pintarPregunta(cfg, m, resumen);
        actualizar();
        w.classList.remove("cargando");
      }, function (e) {
        // Una carga que falla cuando el lector ya eligió otra pregunta no es
        // un error de lo que está viendo: se ignora. Sin esto, un fallo tardío
        // de B tapaba con el aviso de error a C, que había cargado bien.
        if (mio !== pedido) return;
        throw e;
      });
    }

    construirCampos(campos, cfg, actualizar);
    var marcar = null;
    if (!fija) {
      marcar = construirSelector(document.getElementById("selector-pregunta"), cfg, slug,
        function (s) {
          elegir(s).catch(function (e) {
            // Si ya se ve una pregunta, un fallo al cambiar a otra (un corte
            // de red en el celular) NO tira el widget entero: se queda la que
            // estaba, con un aviso, y se puede volver a intentar.
            if (!modelo) return error(e);
            marcar(slugVisible);
            w.classList.remove("cargando");
            avisoSelector.hidden = false;
          });
        });
      document.getElementById("selector-pregunta").appendChild(avisoSelector);
    } else {
      document.getElementById("selector-pregunta").remove();
    }

    return elegir(slug).then(function () {
      w.hidden = false;
      if (resumen && !home) acomodarResumen();
      ajustarLetraDesplegables();
      vigilarAltura();
      // Con selector, las otras tres se bajan después de mostrar la primera,
      // para que cambiar de pregunta sea instantáneo sin demorar el arranque.
      if (!fija) {
        cfg.preguntas.forEach(function (q2) {
          if (q2.slug !== slug) cargar(q2.slug).catch(function () {});
        });
      }
    });
  }

  fetch("datos/config.json")
    .then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    })
    .then(iniciar)
    .catch(error);
})();
