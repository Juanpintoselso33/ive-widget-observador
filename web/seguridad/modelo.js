/* ===========================================================================
   La inferencia del widget de seguridad, sin nada de interfaz.

   PORTE LITERAL de `widgets/seguridad/model.py` y de las funciones de texto de
   `widgets/seguridad/components.py` (formato_pct, interpretar,
   brecha_nacional). Va en su propio archivo para que `tests/test_paridad.py`
   lo cargue en Node y lo compare contra el Python en los 4.032 resultados
   posibles —4 preguntas x 1.008 perfiles—: punto, intervalo mostrado, banda de
   decisión, intervalo de la brecha y las frases que se publican.

   EL ORDEN DE LAS OPERACIONES ES EL DEL PYTHON, a propósito. La coma flotante
   no es asociativa: sumar los términos en otro orden o calcular la cola como
   `(1 - nivel/100)/2` en vez de `(100 - nivel)/2/100` da números que difieren
   en el último bit, y un extremo que cae justo en x,5 redondea distinto. Por
   eso cada función repite la cuenta tal como está escrita allá.
   =========================================================================== */

(function (raiz) {
  "use strict";

  // ---------------------------------------------------------------------
  // Modelo — model.py
  // ---------------------------------------------------------------------

  /**
   * Las dummies del perfil, como `build_features()`. Los códigos son los de
   * config.py (edad 1-4, educación 1-3, ideología 1-7, víctima 1-3, sexo y
   * región 0/1). Las dummies ideológicas salen de recorrer los tramos en orden
   * salteando la referencia, igual que allá: escribirlas a mano es como se
   * aplica el coeficiente de un tramo a otro sin que nada lo delate.
   */
  function features(cfg, p) {
    var f = {
      edad_30_44: p.tramo_edad === 2 ? 1 : 0,
      edad_45_59: p.tramo_edad === 3 ? 1 : 0,
      edad_60_plus: p.tramo_edad === 4 ? 1 : 0,
      es_mujer: p.es_mujer ? 1 : 0,
      educ_ter_incomp: p.nivel_educ === 2 ? 1 : 0,
      educ_ter_comp: p.nivel_educ === 3 ? 1 : 0,
      victima_sin_violencia: p.victima === 2 ? 1 : 0,
      victima_con_violencia: p.victima === 3 ? 1 : 0,
      // Siempre 0: existen para el entrenamiento, la UI nunca las enciende.
      victima_sin_dato: 0,
      es_montevideo: p.es_montevideo ? 1 : 0,
      ideol_no_ubica: 0
    };
    cfg.ideol_tramos.forEach(function (tramo, i) {
      if (tramo[0] !== cfg.ideol_referencia) {
        f["ideol_" + tramo[0]] = p.ideologia === i + 1 ? 1 : 0;
      }
    });
    return f;
  }

  function z(cfg, coef, f) {
    var s = coef.intercept;
    for (var i = 0; i < cfg.predictores.length; i++) {
      var n = cfg.predictores[i];
      s += coef[n] * f[n];
    }
    return s;
  }

  function sigmoidPct(x) {
    return (1 / (1 + Math.exp(-x))) * 100;
  }

  /** Interpolación lineal en una grilla monótona: `_interp()` y `_calibrar()`. */
  function interp(xs, ys, x) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    var lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) {
      var mid = Math.floor((lo + hi) / 2);
      if (xs[mid] <= x) lo = mid; else hi = mid;
    }
    var t = (x - xs[lo]) / (xs[hi] - xs[lo]);
    return ys[lo] + t * (ys[hi] - ys[lo]);
  }

  function calibrar(modelo, pct) {
    var cal = modelo.calibracion;
    if (!cal) return pct;
    // `_calibrar` multiplica por 100 DESPUÉS de interpolar, incluidos los dos
    // extremos: `ys[0] * 100`. Mismo orden acá.
    return interp(cal.grilla, cal.valores, pct / 100.0) * 100;
  }

  function predecir(cfg, modelo, p) {
    return calibrar(modelo, sigmoidPct(z(cfg, modelo.coefficients, features(cfg, p))));
  }

  /** Las B probabilidades del perfil, una por réplica. `_probabilidades_bootstrap`. */
  function probabilidadesBootstrap(cfg, modelo, p, ordenar) {
    var boot = modelo.bootstrap;
    if (!boot || !boot.replicas || !boot.replicas.length) return null;
    var f = features(cfg, p);
    var orden = boot.orden;
    // Los valores de las features en el orden de las columnas de la réplica.
    var vec = [];
    for (var j = 1; j < orden.length; j++) vec.push(f[orden[j]]);

    var reps = (modelo.calibracion && modelo.calibracion.replicas) || [];
    var out = new Array(boot.replicas.length);
    for (var i = 0; i < boot.replicas.length; i++) {
      var fila = boot.replicas[i];
      var s = fila[0];
      for (var k = 1; k < fila.length; k++) s += fila[k] * vec[k - 1];
      var pct = sigmoidPct(s);
      if (reps.length) {
        var mapa = reps[i % reps.length];
        out[i] = interp(mapa[0], mapa[1], pct / 100.0) * 100;
      } else {
        out[i] = calibrar(modelo, pct);
      }
    }
    if (ordenar !== false) out.sort(function (a, b) { return a - b; });
    return out;
  }

  /** Percentil tipo 7 (numpy/R). `_percentil`. */
  function percentil(ordenados, q) {
    if (!(q >= 0.0 && q <= 1.0)) throw new Error("q fuera de 0-1: " + q);
    if (!ordenados.length) return null;
    if (ordenados.length === 1) return ordenados[0];
    var pos = q * (ordenados.length - 1);
    var bajo = Math.trunc(pos);
    var alto = Math.min(bajo + 1, ordenados.length - 1);
    var peso = pos - bajo;
    return ordenados[bajo] * (1 - peso) + ordenados[alto] * peso;
  }

  function clavePerfil(p) {
    return [p.tramo_edad, p.es_mujer, p.nivel_educ, p.ideologia, p.victima,
            p.es_montevideo].map(function (v) { return String(Math.trunc(v)); }).join("-");
  }

  /** (mín, máx) de las especificaciones admitidas para el perfil, o null. */
  function envolventePerfil(modelo, p) {
    var env = modelo.envolvente;
    if (!env || !env.perfiles) return null;
    var par = env.perfiles[clavePerfil(p)];
    if (!par || par.length !== 2) return null;
    return [par[0], par[1]];
  }

  function ensanchar(iv, env, desplazamiento) {
    if (!iv) return null;
    if (!env) return iv;
    desplazamiento = desplazamiento || 0.0;
    return [Math.min(iv[0], env[0] - desplazamiento),
            Math.max(iv[1], env[1] - desplazamiento)];
  }

  function nivelDe(modelo) {
    return modelo.nivel_calibrado !== undefined ? modelo.nivel_calibrado : 95;
  }

  /** El intervalo que se calcula y gobierna las frases. `intervalo_probabilidad`. */
  function intervalo(cfg, modelo, p) {
    var probs = probabilidadesBootstrap(cfg, modelo, p, true);
    if (!probs) return null;
    var cola = (100 - nivelDe(modelo)) / 2 / 100;
    var iv = [percentil(probs, cola), percentil(probs, 1 - cola)];
    return ensanchar(iv, envolventePerfil(modelo, p));
  }

  var Z_MC = 1.959964;

  /** Extremos conservadores para decidir sobre el 50%. `banda_decision`. */
  function banda(cfg, modelo, p) {
    var probs = probabilidadesBootstrap(cfg, modelo, p, true);
    if (!probs) return null;
    var b = probs.length;
    var cola = (100 - nivelDe(modelo)) / 2 / 100;
    var qBajo = cola, qAlto = 1 - cola;
    var hBajo = Z_MC * Math.sqrt(qBajo * (1 - qBajo) / b);
    var hAlto = Z_MC * Math.sqrt(qAlto * (1 - qAlto) / b);
    var bd = [percentil(probs, Math.max(0.0, qBajo - hBajo)),
              percentil(probs, Math.min(1.0, qAlto + hAlto))];
    return ensanchar(bd, envolventePerfil(modelo, p));
  }

  /** Intervalo de la diferencia perfil − promedio nacional. `intervalo_brecha`. */
  function intervaloBrecha(cfg, modelo, p) {
    var nacional = modelo.bootstrap && modelo.bootstrap.nacional;
    if (!nacional || !nacional.length) return null;
    var probs = probabilidadesBootstrap(cfg, modelo, p, false);
    if (!probs) return null;
    if (probs.length !== nacional.length) return null;
    var dif = probs.map(function (pi, i) { return pi - nacional[i]; });
    dif.sort(function (a, b) { return a - b; });
    var cola = (100 - nivelDe(modelo)) / 2 / 100;
    var iv = [percentil(dif, cola), percentil(dif, 1 - cola)];
    var desp = modelo.prob_favor_nacional !== undefined ? modelo.prob_favor_nacional : 0.0;
    return ensanchar(iv, envolventePerfil(modelo, p), desp);
  }

  /** Todo lo que la tarjeta necesita de un perfil, en una pasada. */
  function resultado(cfg, modelo, p) {
    return {
      prob: predecir(cfg, modelo, p),
      intervalo: intervalo(cfg, modelo, p),
      banda: banda(cfg, modelo, p),
      brecha: intervaloBrecha(cfg, modelo, p)
    };
  }

  // ---------------------------------------------------------------------
  // Texto — components.py
  // ---------------------------------------------------------------------

  /**
   * `round()` de Python: al par en el empate exacto. `Math.round(76.5)` da 77
   * y Python 76. El empate se detecta exacto, sin tolerancia (ver el widget
   * IVE, donde un margen de 1e-9 hacía diferir casi-empates).
   */
  function redondear(x) {
    var piso = Math.floor(x);
    if (x - piso !== 0.5) return Math.round(x);
    return piso % 2 === 0 ? piso : piso + 1;
  }

  /** `formato_pct`: «<1%» y «>99%» en vez de afirmar 0% o 100%. */
  function formatoPct(v) {
    if (v > 0 && v < 0.5) return "<1%";
    if (v > 99.5 && v < 100) return ">99%";
    return redondear(v) + "%";
  }

  var INTENSIDAD = [
    [70, "La mayoría de las personas con este perfil está a favor"],
    [55, "Más de la mitad de las personas con este perfil está a favor"],
    [45, "Las personas con este perfil se dividen casi por la mitad"],
    [30, "La mayoría de las personas con este perfil está en contra"],
    [0, "La amplia mayoría de las personas con este perfil está en contra"]
  ];

  var MARCA_ABSTENCION = "con estos datos no se puede afirmar";

  function capitalizar(s) {
    // `str.capitalize()` de Python: primera en mayúscula y EL RESTO EN
    // MINÚSCULA. La marca ya viene toda en minúscula, así que da lo mismo,
    // pero se replica entero por si cambia.
    return s.charAt(0).toUpperCase() + s.slice(1).toLowerCase();
  }

  /** La frase de la tarjeta. `interpretar()`, sin el color. */
  function interpretar(prob, iv, bd) {
    var decisorio = bd || iv;
    if (decisorio && redondear(decisorio[0]) <= 50 && 50 <= redondear(decisorio[1])) {
      return capitalizar(MARCA_ABSTENCION) + " de qué lado está la mayoría en este perfil";
    }
    for (var i = 0; i < INTENSIDAD.length; i++) {
      if (prob >= INTENSIDAD[i][0]) return INTENSIDAD[i][1];
    }
    return INTENSIDAD[INTENSIDAD.length - 1][1];
  }

  /** La línea contra el promedio nacional. `brecha_nacional()`. */
  function brechaNacional(probR, nacionalR, iv, brechaIv) {
    var diff = probR - nacionalR;
    if (!diff) return "= este perfil coincide con el promedio";
    var flecha = diff > 0 ? "↑" : "↓";
    var posicion = diff > 0 ? "por encima" : "por debajo";
    var dentro;
    if (brechaIv) {
      dentro = redondear(brechaIv[0]) <= 0 && 0 <= redondear(brechaIv[1]);
    } else {
      dentro = !!iv && redondear(iv[0]) <= nacionalR && nacionalR <= redondear(iv[1]);
    }
    if (dentro) {
      return flecha + " la estimación da " + Math.abs(diff) + "pp " + posicion +
        ", pero " + MARCA_ABSTENCION + " la diferencia";
    }
    return flecha + " este perfil está " + Math.abs(diff) + "pp " + posicion;
  }

  /**
   * La versión CORTA de la línea contra el promedio, la que muestra la web.
   *
   * Afirma exactamente en los mismos casos que `brechaNacional()` —la de
   * Streamlit— y en los demás no dice nada: cuando el margen no alcanza, la
   * web no explica por qué no afirma, simplemente no afirma. Así la tarjeta
   * queda en una línea (pedido de Juan, 9/12/2026: "texto por demás") sin
   * perder el resguardo. La paridad verifica que afirme en los mismos perfiles.
   */
  function brechaCorta(probR, nacionalR, iv, brechaIv) {
    var larga = brechaNacional(probR, nacionalR, iv, brechaIv);
    if (larga.indexOf("este perfil está") === -1) return "";
    var diff = probR - nacionalR;
    return " · este perfil está " + Math.abs(diff) + "pp " +
      (diff > 0 ? "por encima" : "por debajo");
  }

  /** Lo que se publica para un perfil: los textos y cifras de la tarjeta. */
  function textos(modelo, r) {
    var probR = redondear(r.prob);
    var nacionalR = redondear(modelo.prob_favor_nacional);
    return {
      numero: formatoPct(r.prob),
      frase: interpretar(r.prob, r.intervalo, r.banda),
      nacional: formatoPct(modelo.prob_favor_nacional),
      brecha: brechaNacional(probR, nacionalR, r.intervalo, r.brecha),
      brechaCorta: brechaCorta(probR, nacionalR, r.intervalo, r.brecha),
      signo: probR - nacionalR
    };
  }

  /**
   * Una celda de la comparación por grupos: `render_comparisons()`. La
   * diferencia es contra el promedio nacional, sobre los valores YA
   * redondeados, que son los que se ven.
   */
  function cifraGrupo(valor, nacional) {
    var d = redondear(valor) - redondear(nacional);
    return {
      valor: redondear(valor) + "%",
      delta: d ? (d > 0 ? "+" : "−") + Math.abs(d) + "pp" : "igual al promedio",
      signo: d
    };
  }

  /** El «Aparte, N%» de los que no toman posición: el `:.0f` de Python. */
  function pctNeutral(v) {
    return redondear(v) + "%";
  }

  // ---------------------------------------------------------------------
  // Versión pedida por la URL
  // ---------------------------------------------------------------------

  var VERDADEROS = ["1", "true", "si", "sí"];
  function parametroActivo(valores) {
    if (!valores || !valores.length) return false;
    var ultimo = valores[valores.length - 1];
    return VERDADEROS.indexOf(String(ultimo).trim().toLowerCase()) !== -1;
  }

  /**
   * La pregunta fija que pide la URL (`?pregunta=pena_muerte`), o null si no
   * pide ninguna o pide una que no existe. Con una pregunta fija el widget no
   * muestra el selector: es el pedido de Tomer de publicar las cuatro por
   * separado, una cada pocos días. Sin el parámetro, las cuatro con selector.
   */
  function preguntaFija(cfg, valores) {
    if (!valores || !valores.length) return null;
    var pedida = String(valores[valores.length - 1]).trim();
    for (var i = 0; i < cfg.preguntas.length; i++) {
      if (cfg.preguntas[i].slug === pedida) return pedida;
    }
    return null;
  }

  /**
   * El enlace a la nota para la versión de la home, o null. Sólo se acepta una
   * URL https de elobservador.com.uy: el parámetro viaja en la URL del iframe y
   * sin esta restricción cualquiera podría armar un embed que mande al lector a
   * otro sitio con la marca del diario encima.
   */
  function enlaceNota(valores) {
    if (!valores || !valores.length) return null;
    var u;
    try { u = new URL(String(valores[valores.length - 1])); } catch (e) { return null; }
    if (u.protocol !== "https:") return null;
    if (u.hostname !== "elobservador.com.uy" && !/\.elobservador\.com\.uy$/.test(u.hostname)) return null;
    return u.href;
  }

  // Mismo corte que el IVE: desde 1100px la versión resumida va en columnas.
  var ANCHO_COLUMNAS = 1100;
  function disposicion(ancho) {
    return ancho >= ANCHO_COLUMNAS ? "columnas" : "caja";
  }

  raiz.ModeloSeguridad = {
    features: features,
    predecir: predecir,
    probabilidadesBootstrap: probabilidadesBootstrap,
    percentil: percentil,
    clavePerfil: clavePerfil,
    intervalo: intervalo,
    banda: banda,
    intervaloBrecha: intervaloBrecha,
    resultado: resultado,
    redondear: redondear,
    formatoPct: formatoPct,
    interpretar: interpretar,
    brechaNacional: brechaNacional,
    brechaCorta: brechaCorta,
    textos: textos,
    cifraGrupo: cifraGrupo,
    pctNeutral: pctNeutral,
    MARCA_ABSTENCION: MARCA_ABSTENCION,
    parametroActivo: parametroActivo,
    preguntaFija: preguntaFija,
    enlaceNota: enlaceNota,
    disposicion: disposicion,
    ANCHO_COLUMNAS: ANCHO_COLUMNAS
  };
})(typeof module !== "undefined" && module.exports ? module.exports : window);
