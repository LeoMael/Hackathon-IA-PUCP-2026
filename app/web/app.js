/* Roya 3K · lógica de la interfaz. Lee el pronóstico de /api/pronostico; si no hay servidor,
   usa window.DATOS_EJEMPLO (sintético) y lo anuncia en pantalla.

   Lo que el equipo agrega (parcelas, etapas, verificaciones y reportes de roya) se guarda en el
   servidor y lo ven todos; sin servidor, solo en este navegador. */
(function () {
  "use strict";

  const ETAPAS = {
    emergencia: "Emergencia",
    macollamiento: "Macollamiento",
    encanado_espigado: "Encañado – espigado",
    llenado_madurez: "Llenado – madurez",
  };
  const PESO_ETAPA = { emergencia: 1.0, macollamiento: 1.2, encanado_espigado: 1.5, llenado_madurez: 0 };
  const NIVEL = ["Sin alerta", "Bajo", "Medio", "Alto"];
  const TIPO_REPORTE = { rayas: "rayas amarillas (síntoma)", polvillo: "polvillo anaranjado (signo)" };
  const PERFIL_DEFECTO = {
    rh_min: 90, t_rango_c: [5, 15], rmse_rh: 8.5,
    viento_foco: { velocidad_min_ms: 3.0, horizonte_h: 48, abanico_grados: 30, alcance_km: 15 },
    descenso_brusco: { caida_min_c: 4, horas_min_dia: 18 },
  };
  const CLAVE = "roya3k:";

  const estado = {
    datos: null, modo: "vivo", servidor: false, perfil: PERFIL_DEFECTO, horizonte: 72, cultivo: "todos", fuente: "3km",
    dia: null,            // null = el mapa muestra el horizonte; número = un día concreto
    seleccion: null, temporal: null, climaAbierto: false, reproduciendo: null,   // temporal: punto del mapa inspeccionado (no se guarda)
    compartido: { parcelas: [], reportes: [], etapas: {}, obs: {} },
    graficos: [],
  };

  /* ---------- utilidades ---------- */
  /* Cada modo (pronóstico de hoy sin servidor, ejemplo, caso histórico) guarda lo suyo por separado. */
  function guardado(k, def) { try { return JSON.parse(localStorage.getItem(CLAVE + estado.modo + ":" + k)) ?? def; } catch { return def; } }
  function guardar(k, v) { localStorage.setItem(CLAVE + estado.modo + ":" + k, JSON.stringify(v)); }
  function esc(s) { return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
  function fechaUTC(s) { return new Date(Date.UTC(+s.slice(0, 4), +s.slice(4, 6) - 1, +s.slice(6, 8), +s.slice(8, 10))); }
  const fmtDiaHora = new Intl.DateTimeFormat("es-PE", { timeZone: "America/Lima", weekday: "short", hour: "2-digit", minute: "2-digit", hour12: false });
  const fmtHora = new Intl.DateTimeFormat("es-PE", { timeZone: "America/Lima", hour: "2-digit", minute: "2-digit", hour12: false });
  const fmtDia = new Intl.DateTimeFormat("es-PE", { timeZone: "America/Lima", day: "numeric", month: "short" });
  const fmtSemana = new Intl.DateTimeFormat("es-PE", { timeZone: "UTC", weekday: "short" });
  const fmtSemanaLarga = new Intl.DateTimeFormat("es-PE", { timeZone: "UTC", weekday: "long", day: "numeric" });
  const fmtCompleto = new Intl.DateTimeFormat("es-PE", { timeZone: "America/Lima", weekday: "long", day: "numeric", month: "long", hour: "2-digit", minute: "2-digit", hour12: false });
  function hora(i) { return fechaUTC(estado.datos.horas_utc[i]); }
  function fechaDia(k) { return new Date(estado.datos.dias[k].fecha + "T12:00:00Z"); }
  function etiquetaDia(k) { const d = fechaDia(k); return `${fmtSemana.format(d).replace(".", "")} ${d.getUTCDate()}`; }
  function nombreCorto(n) { return n.replace(/^Parcela demo · /, ""); }
  function insignia(n, extra = "") { return `<span class="nivel n${n} ${extra}">${NIVEL[n]}</span>`; }
  function hace(iso) {
    const h = (Date.now() - new Date(iso).getTime()) / 3.6e6;
    return h < 1 ? "hace menos de 1 h" : h < 48 ? `hace ${Math.round(h)} h` : `hace ${Math.round(h / 24)} días`;
  }

  /* ---------- íconos (trazo, 24×24, heredan el color del texto) ---------- */
  const TRAZOS = {
    alerta: '<path d="M12 3.5l9 16H3z"/><path d="M12 10v4M12 17v.01"/>',
    rombo: '<path d="M12 3l9 9-9 9-9-9z"/><path d="M12 8.5v4M12 15.5v.01"/>',
    calendario: '<rect x="3.5" y="5" width="17" height="15" rx="2"/><path d="M3.5 10h17M8 3v4M16 3v4"/>',
    mapa: '<path d="M9 4L3.5 6v14L9 18l6 2 5.5-2V4L15 6z"/><path d="M9 4v14M15 6v14"/>',
    gota: '<path d="M12 3.5c3.5 4.2 6 7.6 6 10.5a6 6 0 0 1-12 0c0-2.9 2.5-6.3 6-10.5z"/>',
    termometro: '<path d="M10 4.5a2 2 0 0 1 4 0v9a4 4 0 1 1-4 0z"/><path d="M12 9v7"/>',
    viento: '<path d="M3 9h11a3 3 0 1 0-3-3M3 15h14a3 3 0 1 1-3 3M3 12h6"/>',
    reloj: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>',
    espiga: '<path d="M12 21V8"/><path d="M12 12c-2.5 0-4-1.5-4-4 2.5 0 4 1.5 4 4zm0 0c2.5 0 4-1.5 4-4-2.5 0-4 1.5-4 4zm0-4.5c-1.8 0-3-1.2-3-3 1.8 0 3 1.2 3 3zm0 0c1.8 0 3-1.2 3-3-1.8 0-3 1.2-3 3z"/>',
    montana: '<path d="M3 19l6-10 4 6 2-3 6 7z"/>',
    play: '<path d="M8 5.5v13l10.5-6.5z" fill="currentColor" stroke="none"/>',
    pausa: '<path d="M8 5.5h3v13H8zM13 5.5h3v13h-3z" fill="currentColor" stroke="none"/>',
  };
  function ic(nombre, clase = "") {
    return `<svg class="ic ${clase}" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${TRAZOS[nombre]}</svg>`;
  }

  /* ---------- ayudas (?), avisos y confirmaciones dentro de la página ---------- */
  const AYUDA = {
    riesgo: "Se calcula con el clima a 3 km. Cuenta las horas seguidas con humedad de 90 % o más y temperatura entre 5 y 15 °C: Bajo desde 4 h, Medio desde 6 h, Alto desde 10 h.",
    ventana: "Las horas de más riesgo: la racha más larga de horas favorables para la roya en el período elegido, en hora de Lima. Es cuando el clima más ayuda a que la roya infecte.",
    global: "El mismo cálculo con el pronóstico global (GFS, celdas de 27 km), sin nuestro modelo. Sirve para ver qué cambia con el detalle de 3 km.",
    revisar: "La humedad del modelo tiene un margen de error de ±8,5 %. Con ese margen, el riesgo podría ser mayor: conviene mirar la chacra.",
    dias: "Cada día cuenta la racha más larga de horas favorables que empieza ese día (una noche húmeda se cuenta entera). Los síntomas de una infección suelen verse 1 a 3 semanas después.",
  };

  function mostrarGlobo(boton) {
    const g = document.getElementById("globo");
    if (!g.hidden && g.dataset.de === boton.dataset.info) { g.hidden = true; return; }
    g.textContent = AYUDA[boton.dataset.info] || "";
    g.dataset.de = boton.dataset.info;
    g.hidden = false;
    const r = boton.getBoundingClientRect(), ancho = Math.min(280, window.innerWidth - 16);
    g.style.width = ancho + "px";
    g.style.left = Math.max(8, Math.min(window.innerWidth - ancho - 8, r.left + r.width / 2 - ancho / 2)) + "px";
    g.style.top = (r.bottom + 8) + "px";
  }
  document.addEventListener("click", (e) => {
    const b = e.target.closest(".info");
    if (b) { e.stopPropagation(); e.preventDefault(); mostrarGlobo(b); return; }
    document.getElementById("globo").hidden = true;
  }, true);
  window.addEventListener("scroll", () => { document.getElementById("globo").hidden = true; }, true);

  function info(clave) { return `<button type="button" class="info" data-info="${clave}" aria-label="Más información">?</button>`; }

  function aviso(texto, tipo = "ok") {
    const caja = document.createElement("div");
    caja.className = `aviso-toast ${tipo}`;
    caja.textContent = texto;
    document.getElementById("avisos").appendChild(caja);
    setTimeout(() => { caja.classList.add("saliendo"); setTimeout(() => caja.remove(), 300); }, tipo === "error" ? 6000 : 3500);
  }

  function confirmar(texto, boton = "Quitar") {
    const d = document.getElementById("dlg-confirmar");
    document.getElementById("confirmar-texto").textContent = texto;
    document.getElementById("confirmar-si").textContent = boton;
    d.returnValue = "";
    d.showModal();
    return new Promise((ok) => d.addEventListener("close", () => ok(d.returnValue === "si"), { once: true }));
  }

  /* ---------- almacén: servidor (compartido) o este navegador ---------- */
  async function api(metodo, ruta, cuerpo) {
    const r = await fetch(ruta, { method: metodo, headers: cuerpo ? { "Content-Type": "application/json" } : {},
                                   body: cuerpo ? JSON.stringify(cuerpo) : undefined });
    if (!r.ok) { let m = r.status; try { m = (await r.json()).detail || m; } catch { /* */ } throw new Error(m); }
    return r.json();
  }

  const almacen = {
    async cargar() {
      if (estado.servidor) {
        estado.compartido = await api("GET", "/api/compartido");
      } else {
        estado.compartido = { parcelas: guardado("parcelas", []), reportes: guardado("reportes", []),
                              etapas: guardado("etapas", {}), obs: guardado("obs", {}) };
      }
    },
    local() { const c = estado.compartido; guardar("parcelas", c.parcelas); guardar("reportes", c.reportes); guardar("etapas", c.etapas); guardar("obs", c.obs); },
    async crearParcela(p) {
      if (estado.servidor) { const n = await api("POST", "/api/parcelas", p); await this.cargar(); return n.id; }
      const n = { ...p, id: "u" + Date.now() };
      estado.compartido.parcelas.push(n); this.local(); return n.id;
    },
    async borrarParcela(id) {
      if (estado.servidor) { await api("DELETE", `/api/parcelas/${encodeURIComponent(id)}`); return this.cargar(); }
      const c = estado.compartido;
      c.parcelas = c.parcelas.filter((p) => p.id !== id); c.reportes = c.reportes.filter((r) => r.parcela !== id); this.local();
    },
    async etapa(id, etapa) {
      if (estado.servidor) { await api("PUT", `/api/etapas/${encodeURIComponent(id)}`, { etapa }); return this.cargar(); }
      estado.compartido.etapas[id] = etapa; this.local();
    },
    async obs(id, obs) {
      if (estado.servidor) { await api("PUT", `/api/obs/${encodeURIComponent(id)}`, obs); return this.cargar(); }
      estado.compartido.obs[id] = obs; this.local();
    },
    async crearReporte(r) {
      if (estado.servidor) { await api("POST", "/api/reportes", r); return this.cargar(); }
      const c = estado.compartido;
      if (r.parcela) c.reportes = c.reportes.filter((x) => x.parcela !== r.parcela);
      c.reportes.push({ ...r, id: "r" + Date.now(), fecha_utc: new Date().toISOString() }); this.local();
    },
    async borrarReporte(id) {
      if (estado.servidor) { await api("DELETE", `/api/reportes/${encodeURIComponent(id)}`); return this.cargar(); }
      estado.compartido.reportes = estado.compartido.reportes.filter((r) => r.id !== id); this.local();
    },
  };

  async function guardarYRender(promesa) {
    let ok = true;
    try { await promesa; } catch (e) { ok = false; aviso("No se pudo guardar: " + e.message, "error"); }
    render();
    return ok;
  }

  /* ---------- niveles desde las matrices de celdas (parcelas sin serie, puntos inspeccionados) ---------- */
  function celdaEnMatriz(m, c) { const n = m[c[0]][c[1]]; return n < 0 ? 0 : n; }
  function enZona(c) { return estado.datos.celdas.nivel_3km[String(estado.datos.horizontes[0])][c[0]][c[1]] >= 0; }

  function completarDesdeCeldas(p) {
    const c = estado.datos.celdas;
    const por_horizonte = {};
    estado.datos.horizontes.forEach((h) => {
      por_horizonte[h] = { nivel_3km: celdaEnMatriz(c.nivel_3km[h], p.celda), nivel_gfs: celdaEnMatriz(c.nivel_gfs[h], p.celda), revisar_campo: false, ventana: null };
    });
    const por_dia = (c.dia_3km || []).map((m, k) => ({ nivel_3km: celdaEnMatriz(m, p.celda), nivel_gfs: celdaEnMatriz(c.dia_gfs[k], p.celda), revisar_campo: false, horas: null }));
    const alt = estado.datos.grilla.dem ? estado.datos.grilla.dem[p.celda[0]][p.celda[1]] : null;
    return { altitud: alt, ...p, por_horizonte: p.por_horizonte || por_horizonte, por_dia: p.por_dia || por_dia };
  }

  /* ---------- parcelas, reportes y focos ---------- */
  function todasLasParcelas() {
    return estado.datos.parcelas.concat(estado.compartido.parcelas.map((p) => (p.por_horizonte ? p : completarDesdeCeldas({ ...p, celda: p.celda || Mapa.celdaMasCercana(p.lat, p.lon) }))));
  }
  function esDelEquipo(id) { return estado.compartido.parcelas.some((p) => p.id === id); }
  function reporteDe(id) { return estado.compartido.reportes.find((r) => r.parcela === id); }

  function rumboViento(u, v) { return (Math.atan2(u, v) * 180 / Math.PI + 360) % 360; }

  /* Sin servidor los reportes no traen viento: se usa la serie de la parcela con datos más cercana. */
  function serieViento(r) {
    if (r.serie) return r.serie;
    let mejor = null, dmin = Infinity;
    estado.datos.parcelas.forEach((p) => {
      if (!p.serie) return;
      const { km } = Mapa.distanciaYRumbo(r.lat, r.lon, p.lat, p.lon);
      if (km < dmin) { dmin = km; mejor = p.serie; }
    });
    return mejor;
  }

  function nombreReporte(r) {
    const p = r.parcela && todasLasParcelas().find((x) => x.id === r.parcela);
    return p ? nombreCorto(p.nombre) : "punto reportado";
  }

  /* Cada reporte de roya es un foco: horas con viento ≥ umbral en las próximas 48 h y parcelas dentro del abanico. */
  function calcularFocos() {
    const cfg = estado.perfil.viento_foco;
    const parcelas = todasLasParcelas();
    const fuentes = [];
    const horasPorParcela = {};
    estado.compartido.reportes.forEach((r) => {
      const serie = serieViento(r);
      const cunas = [];
      if (serie) {
        const n = Math.min(cfg.horizonte_h, serie.u_ms.length);
        for (let i = 0; i < n; i++) {
          const u = serie.u_ms[i], v = serie.v_ms[i];
          if (Math.hypot(u, v) >= cfg.velocidad_min_ms) cunas.push({ i, rumbo: rumboViento(u, v) });
        }
      }
      const foco = { id: r.id, lat: r.lat, lon: r.lon, nombre: nombreReporte(r), reporte: r };
      let afectadas = 0;
      const objetivos = [];
      parcelas.forEach((p) => {
        if (p.id === r.parcela) return;
        const { km, rumbo } = Mapa.distanciaYRumbo(r.lat, r.lon, p.lat, p.lon);
        if (km > cfg.alcance_km || km < 0.5) return;     // a menos de 500 m es el mismo lugar del reporte
        const h = cunas.filter((c) => Math.abs(((rumbo - c.rumbo + 540) % 360) - 180) <= cfg.abanico_grados).length;
        if (h > 0) {
          afectadas++;
          objetivos.push({ lat: p.lat, lon: p.lon, horas: h });
          if (!horasPorParcela[p.id] || h > horasPorParcela[p.id].horas) horasPorParcela[p.id] = { horas: h, desde: foco.nombre };
        }
      });
      fuentes.push({ foco, cunas, afectadas, objetivos });
    });
    return { fuentes, horasPorParcela };
  }

  function enriquecer(p, horasPorParcela) {
    const h = String(estado.horizonte);
    const etapa = estado.compartido.etapas[p.id] || p.etapa;
    const ph = p.por_horizonte ? p.por_horizonte[h] : null;
    const nivel = ph ? ph.nivel_3km : 0, nivelGfs = ph ? ph.nivel_gfs : 0;
    const obs = estado.compartido.obs[p.id] || {};
    const reporte = reporteDe(p.id);
    const conRoya = obs.hoja === "rayas" || obs.hoja === "polvillo" || !!reporte;
    const hf = horasPorParcela[p.id];
    const horasFoco = hf ? hf.horas : 0;
    const peso = PESO_ETAPA[etapa] ?? 1;
    const horasVentana = ph && ph.ventana ? ph.ventana.horas : 0;
    const puntaje = (conRoya && peso > 0 ? 1000 : 0) + (horasFoco && peso > 0 ? 400 : 0) + nivel * 100 * peso + horasVentana / 10
      - (peso === 0 ? 50 : 0);   // en llenado–madurez ya no se interviene: al final de la lista
    return { ...p, etapa, nivel, nivelGfs, revisar: ph ? ph.revisar_campo : false, ventana: ph ? ph.ventana : null,
             obs, reporte, conRoya, horasFoco, focoDesde: hf ? hf.desde : null, puntaje };
  }

  function vista() {
    const { horasPorParcela } = calcularFocos();
    const lista = todasLasParcelas()
      .filter((p) => estado.cultivo === "todos" || p.cultivo === estado.cultivo)
      .map((p) => enriquecer(p, horasPorParcela))
      .sort((a, b) => b.puntaje - a.puntaje);
    lista.forEach((p, k) => { p.orden = k + 1; });
    return { lista, horasPorParcela };
  }

  /* Alerta secundaria (capa 1): descenso brusco de la temperatura a 2 m. Compara la mínima de cada día
     con la del día anterior dentro del horizonte; los días con pocas horas pronosticadas no cuentan.
     Es un aviso de estrés por frío: no mide helada en la hoja ni en el suelo. */
  function descensos(p) {
    if (!p.serie || !p.serie.t_c || !estado.datos.dias.length) return [];
    const cfg = estado.perfil.descenso_brusco || PERFIL_DEFECTO.descenso_brusco;
    const n = Math.min(estado.horizonte, p.serie.t_c.length);
    const minimas = estado.datos.dias.map((d) => {
      const fin = Math.min(d.fin, n - 1);
      if (fin - d.inicio + 1 < cfg.horas_min_dia) return null;
      return Math.min(...p.serie.t_c.slice(d.inicio, fin + 1));
    });
    const out = [];
    for (let k = 1; k < minimas.length; k++) {
      if (minimas[k] !== null && minimas[k - 1] !== null && minimas[k - 1] - minimas[k] >= cfg.caida_min_c)
        out.push({ k, caida: minimas[k - 1] - minimas[k], minima: minimas[k] });
    }
    return out;
  }
  function textoDescenso(d) { return `${fmtSemanaLarga.format(fechaDia(d.k))}: la mínima baja ${d.caida.toFixed(0)} °C (hasta ${d.minima.toFixed(0)} °C)`; }

  /* Primera franja diurna de viento bajo dentro del horizonte (para aplicar sin deriva, si se decide aplicar). */
  function franjaCalma(p) {
    const f = (p.franjas_calmas || []).find(([i]) => i < estado.horizonte);
    return f ? `${fmtDiaHora.format(hora(f[0]))} a ${fmtHora.format(hora(f[1] + 1))}` : null;
  }

  /* Días con riesgo medio o alto según el modelo 3 km. */
  function diasCriticos(p) { return (p.por_dia || []).map((d, k) => ({ ...d, k })).filter((d) => d.nivel_3km >= 2); }

  /* Matriz de recomendación: clima 3 km × etapa × lo observado en la hoja. */
  function recomendacion(p) {
    if (p.temporal) {
      const dc = diasCriticos(p);
      return { texto: dc.length ? `Clima favorable para la roya: ${dc.map((d) => etiquetaDia(d.k)).join(", ")}. Si hay trigo o cebada en esta zona, guárdela como parcela para seguirla.`
                                : "Sin días de riesgo medio o alto en este punto.", clase: dc.length ? "n2" : "" };
    }
    if (p.etapa === "llenado_madurez") {
      return { texto: "No conviene aplicar: el cultivo ya está llenando grano. Priorizar la cosecha.", clase: "" };
    }
    const climaAlto = p.nivel >= 2 || p.horasFoco > 0;
    if (p.conRoya && climaAlto) {
      return { texto: "Prioridad máxima: intervenir en esta parcela según el manejo que indique el técnico y avisar a las parcelas viento abajo.", clase: "max" };
    }
    if (p.conRoya) {
      return { texto: "Avisar al técnico: hay roya en la hoja aunque el clima no la favorezca. Confirmar el diagnóstico.", clase: "max" };
    }
    if (climaAlto) {
      const dc = diasCriticos(p);
      const motivo = p.horasFoco ? `el viento viene desde roya reportada en ${esc(p.focoDesde)} (${p.horasFoco} h en las próximas 48 h)`
        : `clima favorable para la roya${dc.length ? " el " + dc.slice(0, 3).map((d) => fmtSemanaLarga.format(fechaDia(d.k))).join(", ") : ""}`;
      const calma = franjaCalma(p);
      const lluvia = p.obs && p.obs.lluvia === "si";
      const extra = lluvia
        ? ` Como hubo lluvia o neblina, evalúe con su técnico un preventivo${calma ? ` en la franja de menos viento (${calma})` : ""}.`
        : calma ? ` Si se decide aplicar, la franja de menos viento es ${calma}.` : "";
      const frio = p.etapa === "encanado_espigado" && descensos(p).length ? "Ojo: descenso brusco de temperatura durante el espigado." : "";
      return { texto: `Ventana preventiva: revise primero esta parcela, sobre todo las hojas superiores: ${motivo}.${extra}`,
               clase: "n" + Math.max(p.nivel, 2), nota: frio };
    }
    const frio = descensos(p).length ? `Descenso brusco de temperatura: ${textoDescenso(descensos(p)[0])}. Es un aviso de frío, no de roya.` : "";
    return { texto: "Vigilancia de rutina. No hace falta aplicar: ahorre insumos.", clase: "",
             nota: [p.revisar ? "Nivel con incertidumbre por la humedad: conviene revisar en campo." : "", frio].filter(Boolean).join(" ") };
  }

  function textoVentana(v, nivel) {
    if (!v || nivel === 0) return "—";
    const a = hora(v.inicio), b = hora(v.fin + 1);
    return `${fmtDiaHora.format(a)}–${fmtHora.format(b)}<div class="alt">${v.horas} h seguidas</div>`;
  }

  /* ---------- render: barra, días, resumen y tabla ---------- */
  function renderBarra() {
    const d = estado.datos;
    const fuente = estado.modo === "demo" ? "caso histórico (data oficial)" : estado.guardado ? "guardado en el teléfono (sin conexión)" : d.ejemplo ? "ejemplo" : d.fuente === "cache" ? "caché (sin conexión a Open-Meteo)" : d.fuente === "cache_vieja" ? "caché antigua: incluye horas que ya pasaron" : "Open-Meteo en vivo";
    document.getElementById("emision").innerHTML = `Pronóstico desde <b>${fmtCompleto.format(fechaUTC(d.emision_utc))}</b> · fuente: ${fuente}`;
    const enlace = document.getElementById("enlace-caso");
    if (estado.modo === "demo") { enlace.textContent = "Volver al pronóstico de hoy"; enlace.href = location.pathname; }
    document.getElementById("bienvenida-caso").hidden = estado.modo === "demo";
    const aviso = document.getElementById("aviso-ejemplo");
    const provisional = !d.ejemplo && d.modelo && d.modelo.provisional;
    aviso.hidden = !(d.ejemplo || provisional || estado.modo === "demo");
    if (estado.modo === "demo") {
      aviso.classList.add("historico");
      aviso.innerHTML = `<strong>${esc(d.caso.titulo).toUpperCase()}.</strong> Clima real de la data oficial: la capa de 3 km es la ${esc(d.caso.capa_3km)} y la de 27 km, el GFS de esos días. ` +
        `Las parcelas son de demostración. <a href="${location.pathname}">Volver al pronóstico de hoy</a>`;
    } else if (provisional) aviso.innerHTML = "<strong>MODELO PROVISIONAL.</strong> El pronóstico es el real de hoy, pero la capa de 3 km todavía no usa nuestro modelo final: es el pronóstico global interpolado, con la temperatura corregida por altura. Por eso casi no difiere del global.";
    const sel = document.getElementById("horizonte");
    sel.innerHTML = d.horizontes.map((h) => `<option value="${h}" ${h === estado.horizonte ? "selected" : ""}>${h === 120 ? "5 días" : h + " h"}</option>`).join("");
  }

  function textoHorizonte() { return estado.horizonte === 120 ? "5 días" : estado.horizonte + " h"; }

  function renderSelectorDias() {
    const cont = document.getElementById("selector-dias");
    const dias = estado.datos.dias || [];
    cont.parentElement.hidden = !dias.length;
    const rep = document.getElementById("reproducir");
    rep.innerHTML = ic(estado.reproduciendo ? "pausa" : "play");
    rep.setAttribute("aria-label", estado.reproduciendo ? "Detener el recorrido" : "Recorrer los días en el mapa");
    rep.classList.toggle("activo", !!estado.reproduciendo);
    cont.innerHTML = `<button type="button" data-dia="" class="${estado.dia === null ? "activo" : ""}">${textoHorizonte()}</button>` +
      dias.map((d, k) => `<button type="button" data-dia="${k}" class="${estado.dia === k ? "activo" : ""}" title="${d.fin - d.inicio + 1 < 24 ? "Día parcial: " + (d.fin - d.inicio + 1) + " h de pronóstico" : ""}">${etiquetaDia(k)}${d.fin - d.inicio + 1 < 24 ? "*" : ""}</button>`).join("");
    cont.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      detenerRecorrido();
      estado.dia = b.dataset.dia === "" ? null : +b.dataset.dia;
      render();
    }));
  }

  /* ▶ recorre los días en el mapa (solo se repinta el mapa, no el panel). */
  function detenerRecorrido() {
    if (!estado.reproduciendo) return;
    clearInterval(estado.reproduciendo);
    estado.reproduciendo = null;
    renderSelectorDias();
  }
  function alternarRecorrido() {
    if (estado.reproduciendo) { detenerRecorrido(); return; }
    const n = estado.datos.dias.length;
    const paso = () => {
      estado.dia = estado.dia === null || estado.dia >= n - 1 ? 0 : estado.dia + 1;
      renderSelectorDias(); renderMapa(vista().lista);
      document.querySelectorAll(".franja-dias .dia").forEach((d) => d.classList.toggle("activo", +d.dataset.dia === estado.dia));
      if (estado.dia >= n - 1) { clearInterval(estado.reproduciendo); estado.reproduciendo = null; setTimeout(renderSelectorDias, 0); }
    };
    estado.reproduciendo = setInterval(paso, 1300);
    paso();
  }

  /* Primer día con riesgo medio o alto dentro del horizonte elegido. */
  function primerDiaCritico(p) {
    const k = (p.por_dia || []).findIndex((d, i) => d.nivel_3km >= 2 && estado.datos.dias[i] && estado.datos.dias[i].inicio < estado.horizonte);
    return k < 0 ? null : k;
  }

  function botonParcela(p, extra = "") {
    return `<button type="button" class="vinculo" data-ir="${esc(p.id)}">${esc(nombreCorto(p.nombre))}</button>${extra}`;
  }

  function renderQueHacer(lista) {
    const activas = lista.filter((p) => p.etapa !== "llenado_madurez");
    const conRoya = activas.filter((p) => p.conRoya);
    const viento = activas.filter((p) => !p.conRoya && p.horasFoco);
    const revisar = activas.filter((p) => !p.conRoya && !p.horasFoco && p.nivel >= 2);
    const madurez = lista.filter((p) => p.etapa === "llenado_madurez" && (p.nivel >= 2 || p.horasFoco));
    const tranquilas = lista.length - conRoya.length - viento.length - revisar.length - madurez.length;
    const lineas = [];
    if (conRoya.length) lineas.push(`<li class="roya"><span><b>Roya en campo:</b> ${conRoya.map((p) => botonParcela(p)).join(", ")}. Coordinar el manejo con el técnico.</span></li>`);
    if (viento.length) lineas.push(`<li class="revisar"><span><b>Avisar ya, viento abajo de la roya:</b> ${viento.map((p) => botonParcela(p, ` (${p.horasFoco} h desde ${esc(p.focoDesde)})`)).join(", ")}.</span></li>`);
    if (revisar.length) lineas.push(`<li class="revisar"><span><b>Revisar primero:</b> ${revisar.map((p) => {
      const k = primerDiaCritico(p);
      return botonParcela(p, k !== null ? ` (desde el ${fmtSemanaLarga.format(fechaDia(k))})` : "");
    }).join(", ")}.</span></li>`);
    if (madurez.length) lineas.push(`<li><span><b>Clima favorable, pero ya en madurez:</b> ${madurez.map((p) => botonParcela(p)).join(", ")}. No conviene aplicar.</span></li>`);
    if (tranquilas > 0) lineas.push(`<li class="calma"><span><b>Sin alerta:</b> ${tranquilas} parcela${tranquilas > 1 ? "s" : ""}. Vigilancia de rutina.</span></li>`);
    if (!lista.length) lineas.push(`<li><span>No hay parcelas. Toque su chacra en el mapa o use el botón de ubicación para añadirla.</span></li>`);
    return `<div class="que-hacer"><h3>Qué hacer en las próximas ${textoHorizonte()}</h3><ul>${lineas.join("")}</ul></div>`;
  }

  function renderIndicadores(lista) {
    const activas = lista.filter((p) => p.etapa !== "llenado_madurez");
    const revisar = activas.filter((p) => p.conRoya || p.horasFoco || p.nivel >= 2).length;
    const nRep = estado.compartido.reportes.length;
    // día con más parcelas en riesgo medio o alto (dentro del horizonte)
    let mejor = null;
    (estado.datos.dias || []).forEach((d, k) => {
      if (d.inicio >= estado.horizonte) return;
      const n = lista.filter((p) => p.por_dia && p.por_dia[k] && p.por_dia[k].nivel_3km >= 2).length;
      if (n && (!mejor || n > mejor.n)) mejor = { k, n };
    });
    const zona = (m) => { let a = 0, t = 0; m.forEach((f) => f.forEach((n) => { if (n >= 0) { t++; if (n >= 2) a++; } })); return Math.round(100 * a / Math.max(t, 1)); };
    const c = estado.datos.celdas, h = String(estado.horizonte);
    const tile = (icono, clase, valor, etiqueta, sub) =>
      `<div class="indicador ${clase}"><span class="ind-ic">${ic(icono)}</span><div><b>${valor}</b><span>${etiqueta}</span>${sub ? `<small>${sub}</small>` : ""}</div></div>`;
    document.getElementById("indicadores").innerHTML =
      tile("alerta", revisar ? "caliente" : "", revisar, `parcela${revisar === 1 ? "" : "s"} a revisar`, `de ${lista.length} · próximas ${textoHorizonte()}`) +
      tile("rombo", nRep ? "roya" : "", nRep, `roya${nRep === 1 ? "" : "s"} reportada${nRep === 1 ? "" : "s"}`, "últimas 3 semanas") +
      tile("calendario", mejor ? "caliente" : "", mejor ? etiquetaDia(mejor.k) : "—", "día más crítico", mejor ? `${mejor.n} parcela${mejor.n > 1 ? "s" : ""} en riesgo` : "sin días de riesgo medio") +
      tile("mapa", "", `${zona(c.nivel_3km[h])} %`, "de la zona en alerta", `global: ${zona(c.nivel_gfs[h])} %`);
  }

  function renderResumen(lista) {
    const alerta3 = lista.filter((p) => p.nivel >= 2), alertaG = lista.filter((p) => p.nivelGfs >= 2);
    const nuevas = lista.filter((p) => p.nivel >= 2 && p.nivelGfs < 2).length;
    const evitadas = lista.filter((p) => p.nivelGfs >= 2 && p.nivel < 2).length;
    const zona = (m) => { let a = 0, t = 0; m.forEach((f) => f.forEach((n) => { if (n >= 0) { t++; if (n >= 2) a++; } })); return Math.round(100 * a / Math.max(t, 1)); };
    const c = estado.datos.celdas, k = String(estado.horizonte);
    const nRep = estado.compartido.reportes.length;
    document.getElementById("resumen").innerHTML = renderQueHacer(lista) + `<div class="comparacion-gfs">` +
      `Con el pronóstico global (GFS, 27 km) entrarían en alerta <b>${alertaG.length} de ${lista.length}</b> parcelas; ` +
      `a 3 km, <b>${alerta3.length}</b>` +
      (nuevas || evitadas ? ` (${[nuevas ? `${nuevas} que el global no veía` : "", evitadas ? `${evitadas} falsa${evitadas > 1 ? "s" : ""} alarma${evitadas > 1 ? "s" : ""} evitada${evitadas > 1 ? "s" : ""}` : ""].filter(Boolean).join(" y ")})` : "") +
      `.<br><span class="ayuda">En toda la zona evaluada: ${zona(c.nivel_3km[k])} % de la zona en alerta a 3 km frente a ${zona(c.nivel_gfs[k])} % con el global.` +
      (nRep ? ` Roya reportada en campo: <b>${nRep}</b> punto${nRep > 1 ? "s" : ""} (últimas 3 semanas).` : "") + `</span></div>`;
    document.querySelectorAll("#resumen [data-ir]").forEach((b) => b.addEventListener("click", () => seleccionar(b.dataset.ir, true)));
  }

  function miniDias(p) {
    if (!p.por_dia || !p.por_dia.length) return "";
    return `<span class="mini-dias" aria-hidden="true">${p.por_dia.map((d, k) =>
      `<i class="n${d.nivel_3km}" title="${etiquetaDia(k)}: ${NIVEL[d.nivel_3km]}"><em>${etiquetaDia(k).charAt(0)}</em></i>`).join("")}</span>`;
  }

  function textoCuando(p) {
    if (!p.ventana || p.nivel === 0) return "Sin horas de riesgo seguidas";
    return `${fmtDiaHora.format(hora(p.ventana.inicio))}–${fmtHora.format(hora(p.ventana.fin + 1))} · ${p.ventana.horas} h seguidas`;
  }

  function renderLista(lista) {
    const cont = document.getElementById("lista");
    document.getElementById("lista-cuenta").textContent = lista.length ? `· ${lista.length}` : "";
    if (!lista.length) {
      const filtro = estado.cultivo !== "todos";
      cont.innerHTML = `<div class="vacia">${ic("espiga", "grande")}<b>${filtro ? `No hay parcelas de ${estado.cultivo}.` : "Todavía no hay parcelas."}</b>` +
        `<span>${filtro ? "Cambie el filtro de cultivo o añada una." : "Toque su chacra en el mapa y elija «Añadir parcela», o use su ubicación si está en el campo."}</span>` +
        `<button type="button" class="boton secundario" id="vacia-ubicacion">Usar mi ubicación</button></div>`;
      document.getElementById("vacia-ubicacion").addEventListener("click", pedirUbicacion);
      return;
    }
    cont.innerHTML = lista.map((p) => {
      const etiquetas = [
        p.conRoya ? `<span class="etiqueta foco">${ic("rombo")}roya ${p.reporte ? "reportada" : "observada"}</span>` : "",
        p.horasFoco ? `<span class="etiqueta foco">${ic("viento")}viento de foco · ${p.horasFoco} h</span>` : "",
        p.revisar ? `<span class="etiqueta campo" title="${AYUDA.revisar}">revisar campo</span>` : "",
        descensos(p).length ? `<span class="etiqueta frio" title="${esc(textoDescenso(descensos(p)[0]))}. Aviso de frío: no mide helada en la hoja.">${ic("termometro")}descenso de T · ${etiquetaDia(descensos(p)[0].k)}</span>` : "",
      ].join("");
      const sel = p.id === estado.seleccion && !estado.temporal;
      return `<button type="button" class="parcela n${p.nivel} ${sel ? "sel" : ""}" data-id="${esc(p.id)}" aria-pressed="${sel}">
        <span class="p-orden">${p.orden}</span>
        <span class="p-cuerpo">
          <span class="p-nombre">${esc(nombreCorto(p.nombre))}</span>
          <span class="p-meta">${ic("espiga")}<span class="cap">${esc(p.cultivo)}</span> · ${ETAPAS[p.etapa]}${p.altitud ? ` · <span class="nw">${ic("montana")}${p.altitud.toLocaleString("es-PE")} m</span>` : ""}</span>
          <span class="p-cuando">${ic("reloj")}${textoCuando(p)}</span>
          ${etiquetas ? `<span class="etiquetas">${etiquetas}</span>` : ""}
        </span>
        <span class="p-lado">
          ${insignia(p.nivel)}
          <span class="p-global">Global: ${NIVEL[p.nivelGfs]}</span>
          ${miniDias(p)}
        </span>
      </button>`;
    }).join("");
    cont.querySelectorAll(".parcela").forEach((b) => b.addEventListener("click", () => seleccionar(b.dataset.id, true)));
  }

  /* ---------- detalle ---------- */
  const IC_WA = '<svg class="ic-wa" viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12.04 2C6.58 2 2.13 6.45 2.13 11.91c0 1.75.46 3.45 1.32 4.95L2.05 22l5.25-1.38a9.9 9.9 0 0 0 4.74 1.21h.01c5.46 0 9.91-4.45 9.91-9.91 0-2.65-1.03-5.14-2.9-7.01A9.82 9.82 0 0 0 12.04 2zm0 18.15h-.01a8.2 8.2 0 0 1-4.19-1.15l-.3-.18-3.12.82.83-3.04-.2-.31a8.2 8.2 0 0 1-1.26-4.38c0-4.54 3.7-8.24 8.25-8.24 2.2 0 4.27.86 5.83 2.42a8.18 8.18 0 0 1 2.41 5.83c0 4.54-3.7 8.23-8.24 8.23zm4.52-6.16c-.25-.12-1.47-.72-1.69-.81-.23-.08-.39-.12-.56.12-.17.25-.64.81-.78.97-.14.17-.29.19-.54.06-.25-.12-1.05-.39-1.99-1.23-.74-.66-1.23-1.47-1.38-1.72-.14-.25-.02-.38.11-.5.11-.11.25-.29.37-.43.12-.14.17-.25.25-.41.08-.17.04-.31-.02-.43-.06-.12-.56-1.34-.76-1.84-.2-.48-.41-.42-.56-.43h-.48c-.17 0-.43.06-.66.31-.23.25-.87.85-.87 2.07 0 1.22.89 2.4 1.01 2.56.12.17 1.75 2.67 4.23 3.74.59.26 1.05.41 1.41.52.59.19 1.13.16 1.56.1.48-.07 1.47-.6 1.67-1.18.21-.58.21-1.07.14-1.18-.06-.1-.22-.16-.47-.28z"/></svg>';
  const REF_SINTOMA = `<svg viewBox="0 0 200 64" aria-hidden="true"><path d="M6 40 C60 8 140 8 194 26 C140 50 60 58 6 40Z" fill="#6d9a52"/><path d="M6 40 C70 32 130 28 194 26" stroke="#4d7a3a" stroke-width="1.5" fill="none"/>${[0,1,2,3].map((k)=>`<path d="M${40+k*34} ${30-k} l26 -3" stroke="#f2c230" stroke-width="3.5" stroke-linecap="round" stroke-dasharray="2 3"/>`).join("")}</svg>`;
  const REF_SIGNO = `<svg viewBox="0 0 200 64" aria-hidden="true"><path d="M6 40 C60 8 140 8 194 26 C140 50 60 58 6 40Z" fill="#6d9a52"/>${Array.from({length:22},(_,k)=>`<circle cx="${30+k*7}" cy="${33-(k%3)*3}" r="2.6" fill="#e8962b"/>`).join("")}<ellipse cx="170" cy="50" rx="18" ry="9" fill="#f2d6b8" stroke="#c9a27c"/><circle cx="165" cy="49" r="2" fill="#e8962b"/><circle cx="172" cy="51" r="1.6" fill="#e8962b"/><circle cx="176" cy="48" r="1.3" fill="#e8962b"/></svg>`;

  function preguntas(p) {
    const q = [
      ["lluvia", "¿Hubo lluvia o neblina en la chacra?", [["si", "Sí"], ["no", "No"]]],
      ["hoja", "¿Qué se vio en las hojas?", [["nada", "Nada"], ["rayas", "Rayas amarillas"], ["polvillo", "Polvillo amarillo-anaranjado"]]],
      ["accion", "¿Qué se hizo?", [["esperar", "Esperar"], ["aplicar", "Aplicar"], ["visita", "Visita técnica"]]],
    ];
    return q.map(([k, texto, ops]) => `<div class="pregunta">${texto}<div class="opciones">${ops.map(([v, t]) =>
      `<button type="button" class="opcion ${p.obs[k] === v ? "activa" : ""}" data-q="${k}" data-v="${v}">${t}</button>`).join("")}</div></div>`).join("");
  }

  function franjaDias(p) {
    if (!p.por_dia || !p.por_dia.length) return "";
    return `<div class="dias-parcela">
      <h4>Riesgo por día ${info("dias")} <span class="ayuda">· clic en un día para verlo en el mapa</span></h4>
      <div class="franja-dias">${p.por_dia.map((d, k) => `
        <button type="button" class="dia ${estado.dia === k ? "activo" : ""}" data-dia="${k}" aria-label="${etiquetaDia(k)}: riesgo ${NIVEL[d.nivel_3km]} a 3 km, ${NIVEL[d.nivel_gfs]} con el pronóstico global">
          <span class="dia-nombre">${etiquetaDia(k)}</span>
          <span class="dia-nivel n${d.nivel_3km}">${NIVEL[d.nivel_3km]}</span>
          <span class="dia-extra">${d.horas ? d.horas + " h" : "&nbsp;"}${d.revisar_campo ? " · revisar" : ""}</span>
          <span class="dia-gfs">Global: ${d.nivel_gfs ? NIVEL[d.nivel_gfs] : "—"}</span>
        </button>`).join("")}</div>
      ${estado.datos.dias.some((d) => d.fin - d.inicio + 1 < 24) ? `<p class="ayuda">* Día parcial: el pronóstico no cubre las 24 horas.</p>` : ""}
    </div>`;
  }

  function graficosHtml() {
    return `<details class="clima" ${estado.climaAbierto ? "open" : ""}>
      <summary>Ver el clima hora a hora <span class="ayuda">humedad, temperatura y viento</span></summary>
      <div class="grafico"><h4>Humedad relativa a 2 m (%)</h4>
        <div class="leyenda-graf"><span><i></i>Modelo 3 km</span><span><i class="gfs"></i>Global 27 km</span><span><i class="duda"></i>Zona dudosa (90 % ± 8,5)</span><span><i class="caja"></i>Horas favorables</span></div>
        <div class="lienzo"><canvas id="g-rh"></canvas></div></div>
      <div class="grafico"><h4>Temperatura a 2 m (°C)</h4>
        <div class="leyenda-graf"><span><i></i>Modelo 3 km</span><span><i class="gfs"></i>Global 27 km</span><span><i class="caja"></i>Rango favorable 5–15 °C</span></div>
        <div class="lienzo"><canvas id="g-t"></canvas></div></div>
      <div class="grafico"><h4>Viento a 10 m (km/h)</h4>
        <div class="leyenda-graf"><span><i class="calma"></i>Franja calma (06–17 h)</span><span>Línea: 11 km/h, desde ahí la dirección es confiable para el foco</span></div>
        <div class="lienzo"><canvas id="g-v"></canvas></div></div>
      </details>`;
  }

  /* Resumen del clima del período en 4 cifras, antes de los gráficos. */
  function climaResumen(p) {
    if (!p.serie) return "";
    const n = Math.min(estado.horizonte, p.serie.rh.length);
    const rh = p.serie.rh.slice(0, n), t = p.serie.t_c.slice(0, n);
    const vel = p.serie.u_ms.slice(0, n).map((u, i) => Math.hypot(u, p.serie.v_ms[i]) * 3.6);
    const humedas = rh.filter((x) => x >= estado.perfil.rh_min).length;
    const chip = (icono, valor, texto) => `<div class="chip-clima">${ic(icono)}<b>${valor}</b><small>${texto}</small></div>`;
    return `<div class="clima-resumen">
      ${chip("gota", `${Math.round(Math.max(...rh))} %`, `humedad máx. · ${humedas} h ≥ ${estado.perfil.rh_min} %`)}
      ${chip("termometro", `${Math.round(Math.min(...t))}–${Math.round(Math.max(...t))} °C`, "mín. y máx.")}
      ${chip("viento", `${Math.round(Math.max(...vel))} km/h`, "viento máx.")}
      ${chip("reloj", p.ventana && p.nivel ? `${p.ventana.horas} h` : "—", "racha favorable")}
    </div>${descensos(p).length ? `<p class="aviso-frio">${ic("termometro")}<span><b>Descenso brusco de temperatura.</b> ${descensos(p).map(textoDescenso).join(" · ")}. Aviso de estrés por frío: el modelo no mide helada en la hoja ni en el suelo.</span></p>` : ""}`;
  }

  function cabeceraDetalle(p, titulo, meta) {
    return `<div class="det-cab">
      <div class="det-titulo">
        ${p.orden && !p.temporal ? `<span class="p-orden">${p.orden}</span>` : `<span class="p-orden punto">${ic("mapa")}</span>`}
        <div><h3>${titulo}</h3><div class="det-meta">${meta}</div></div>
      </div>
      <div class="det-nivel n${p.nivel}"><span>Riesgo</span><b>${NIVEL[p.nivel]}</b><small>global: ${NIVEL[p.nivelGfs].toLowerCase()}</small></div>
    </div>`;
  }

  function renderDetalle(lista) {
    const cont = document.getElementById("detalle");
    estado.graficos.forEach((g) => g.destroy());
    estado.graficos = [];
    const p = estado.temporal ? enriquecer(estado.temporal, calcularFocos().horasPorParcela)
                              : lista.find((x) => x.id === estado.seleccion);
    // Burbuja de WhatsApp: dice para qué parcela es y solo aparece cuando el botón del detalle no se ve.
    // No se ofrece en el caso histórico (no se avisa a un productor real con clima de 2024).
    const fab = document.getElementById("fab-wa");
    estado.waParcela = p && !p.temporal && estado.modo !== "demo" ? p : null;
    if (estado.waParcela) {
      const nombre = nombreCorto(p.nombre);
      fab.onclick = () => abrirWhatsApp(p);
      fab.querySelector("span").textContent = `Avisar · ${nombre}`;
      fab.title = `Avisar por WhatsApp: ${nombre}`;
      fab.setAttribute("aria-label", fab.title);
    }
    actualizarFab();
    if (!p) { cont.hidden = true; return; }
    cont.hidden = false;
    const r = recomendacion(p);
    const sinSerie = `<p class="ayuda">${estado.servidor ? "No se pudo cargar la serie horaria de esta celda." : "La serie horaria se carga desde el servidor (/api/celda). Con los datos de ejemplo solo se muestran los niveles de la celda."}</p>`;

    if (p.temporal) {
      cont.innerHTML = `
        ${cabeceraDetalle(p, "Punto seleccionado",
          `${p.altitud ? `${ic("montana")}${p.altitud.toLocaleString("es-PE")} m · ` : ""}${p.lat.toFixed(4)}, ${p.lon.toFixed(4)}` +
          `<br>${enZona(p.celda) ? "Toda la celda de 3×3 km comparte el mismo pronóstico." : "Fuera de la zona evaluada (2 800–3 900 m): el nivel es solo orientativo."}`)}
        <div class="recomendacion ${r.clase}">${r.texto}<small>Indica clima favorable para la roya, no confirma la enfermedad.</small></div>
        ${climaResumen(p)}
        ${franjaDias(p)}
        ${p.serie ? graficosHtml() : sinSerie}
        <div class="acciones">
          <button type="button" class="boton" id="btn-guardar">Guardar como parcela</button>
          <button type="button" class="boton secundario" id="btn-reportar">Reportar roya aquí</button>
          <button type="button" class="boton secundario" id="btn-cerrar">Cerrar</button>
        </div>`;
      cont.querySelector("#btn-guardar").addEventListener("click", () => abrirNuevaParcela({ lat: p.lat, lng: p.lon }, p.celda, p.altitud, p));
      cont.querySelector("#btn-reportar").addEventListener("click", () => abrirReporte({ lat: p.lat, lon: p.lon }));
      cont.querySelector("#btn-cerrar").addEventListener("click", () => { estado.temporal = null; Mapa.destacarCelda(null); render(); });
    } else {
      const esExtra = esDelEquipo(p.id);
      cont.innerHTML = `
        ${cabeceraDetalle(p, esc(nombreCorto(p.nombre)),
          `${ic("espiga")}<span class="cap">${esc(p.cultivo)}</span> · <label class="det-etapa">Etapa <select id="det-etapa" aria-label="Etapa del cultivo">${Object.entries(ETAPAS).map(([k, v]) => `<option value="${k}" ${k === p.etapa ? "selected" : ""}>${v}</option>`).join("")}</select></label>` +
          `${p.altitud ? ` · <span class="nw">${ic("montana")}${p.altitud.toLocaleString("es-PE")} m</span>` : ""}`)}
        <div class="recomendacion ${r.clase}">${r.texto}${r.nota ? `<small>${r.nota}</small>` : ""}<small>Indica clima favorable para la roya, no confirma la enfermedad.</small></div>
        <button type="button" class="boton-wa" id="btn-wa">${IC_WA}<span><b>Enviar aviso por WhatsApp</b><small>Mensaje listo para el productor de ${esc(nombreCorto(p.nombre))}</small></span></button>
        ${climaResumen(p)}
        ${p.reporte ? `<div class="aviso-reporte"><b>Roya reportada</b> ${hace(p.reporte.fecha_utc)}: ${TIPO_REPORTE[p.reporte.tipo]}${p.reporte.nota ? ` · “${esc(p.reporte.nota)}”` : ""}. Se usa como foco para las parcelas viento abajo.</div>` : ""}
        ${franjaDias(p)}
        ${p.serie ? graficosHtml() : sinSerie}
        <div class="verificacion">
          <h4>Verificación en campo</h4>
          <div class="referencias">
            <div class="referencia">${REF_SINTOMA}<b>Síntoma</b>Rayas amarillentas a lo largo de la hoja, entre las nervaduras.</div>
            <div class="referencia">${REF_SIGNO}<b>Signo</b>Pústulas en línea con polvillo amarillo-anaranjado que mancha el dedo.</div>
          </div>
          ${preguntas(p)}
          <p class="ayuda">Si marca rayas o polvillo, la parcela queda reportada con roya y se avisa a las que están viento abajo.${estado.servidor ? " Lo ve todo el equipo." : " Sin servidor, solo se guarda en este navegador."}</p>
        </div>
        <div class="acciones">
          ${p.reporte ? `<button type="button" class="boton secundario" id="btn-quitar-reporte">Quitar reporte de roya</button>`
                      : `<button type="button" class="boton secundario" id="btn-reportar">Reportar roya en esta parcela</button>`}
          ${esExtra ? `<button type="button" class="boton secundario" id="btn-borrar">Quitar parcela</button>` : ""}
        </div>`;

      cont.querySelectorAll(".opcion").forEach((b) => b.addEventListener("click", () => {
        const o = { ...(estado.compartido.obs[p.id] || {}) };
        o[b.dataset.q] = o[b.dataset.q] === b.dataset.v ? undefined : b.dataset.v;
        Object.keys(o).forEach((k) => o[k] === undefined && delete o[k]);
        const tareas = [almacen.obs(p.id, o)];
        if (b.dataset.q === "hoja") {
          if (o.hoja === "rayas" || o.hoja === "polvillo") tareas.push(almacen.crearReporte({ lat: p.lat, lon: p.lon, tipo: o.hoja, parcela: p.id }));
          else if (p.reporte) tareas.push(almacen.borrarReporte(p.reporte.id));
        }
        const reporta = b.dataset.q === "hoja" && (o.hoja === "rayas" || o.hoja === "polvillo");
        guardarYRender(Promise.all(tareas)).then((ok) => { if (ok && reporta) avisarReporte(p.lat, p.lon); });
      }));
      cont.querySelector("#btn-wa").addEventListener("click", () => abrirWhatsApp(p));
      observarBotonWa(cont.querySelector("#btn-wa"));
      cont.querySelector("#det-etapa").addEventListener("change", (e) => guardarYRender(almacen.etapa(p.id, e.target.value)));
      const rep = cont.querySelector("#btn-reportar");
      if (rep) rep.addEventListener("click", () => abrirReporte({ lat: p.lat, lon: p.lon, parcela: p.id, nombre: nombreCorto(p.nombre) }));
      const quitar = cont.querySelector("#btn-quitar-reporte");
      if (quitar) quitar.addEventListener("click", () => {
        const o = { ...(estado.compartido.obs[p.id] || {}) };
        const tareas = [almacen.borrarReporte(p.reporte.id)];
        if (o.hoja === "rayas" || o.hoja === "polvillo") { delete o.hoja; tareas.push(almacen.obs(p.id, o)); }
        guardarYRender(Promise.all(tareas));
      });
      const borrar = cont.querySelector("#btn-borrar");
      if (borrar) borrar.addEventListener("click", async () => {
        if (!(await confirmar(`¿Quitar la parcela «${nombreCorto(p.nombre)}»?${estado.servidor ? " Se quita para todo el equipo." : ""}`))) return;
        estado.seleccion = null;
        if (await guardarYRender(almacen.borrarParcela(p.id))) aviso("Parcela quitada.");
      });
    }
    cont.querySelectorAll(".franja-dias .dia").forEach((b) => b.addEventListener("click", () => {
      estado.dia = estado.dia === +b.dataset.dia ? null : +b.dataset.dia;
      render();
    }));
    const plegable = cont.querySelector("details.clima");
    if (plegable) {
      if (plegable.open) dibujarGraficos(p);
      plegable.addEventListener("toggle", () => {
        estado.climaAbierto = plegable.open;
        if (plegable.open && !estado.graficos.length) dibujarGraficos(p);
      });
    }
  }

  /* Fondos en coordenadas de datos: bandas horizontales, líneas y columnas sombreadas. */
  const pluginFondos = {
    id: "fondos",
    beforeDatasetsDraw(chart, _args, opts) {
      const { ctx, chartArea: a, scales: { x, y } } = chart;
      ctx.save();
      const ancho = x.getPixelForValue(1) - x.getPixelForValue(0);
      (opts.columnas || []).forEach((i) => {
        ctx.fillStyle = opts.colorColumnas;
        ctx.fillRect(x.getPixelForValue(i) - ancho / 2, a.top, ancho, a.bottom - a.top);
      });
      if (opts.dia) {   // día elegido en el mapa: contorno suave
        const x0 = Math.max(a.left, x.getPixelForValue(opts.dia[0]) - ancho / 2), x1 = Math.min(a.right, x.getPixelForValue(opts.dia[1]) + ancho / 2);
        ctx.strokeStyle = "rgba(29,94,59,.55)"; ctx.lineWidth = 1.5; ctx.setLineDash([]);
        ctx.strokeRect(x0, a.top + 0.75, x1 - x0, a.bottom - a.top - 1.5);
      }
      (opts.bandas || []).forEach((b) => {
        const y0 = y.getPixelForValue(b.de), y1 = y.getPixelForValue(b.a);
        ctx.fillStyle = b.color;
        ctx.fillRect(a.left, Math.min(y0, y1), a.right - a.left, Math.abs(y1 - y0));
      });
      (opts.lineas || []).forEach((l) => {
        const yy = y.getPixelForValue(l.y);
        ctx.strokeStyle = l.color; ctx.lineWidth = 1; ctx.setLineDash(l.guiones || []);
        ctx.beginPath(); ctx.moveTo(a.left, yy); ctx.lineTo(a.right, yy); ctx.stroke();
      });
      ctx.restore();
    },
  };

  function dibujarGraficos(p) {
    const n = Math.min(estado.horizonte, p.serie.rh.length);
    const etiquetas = Array.from({ length: n }, (_, i) => fmtDiaHora.format(hora(i)));
    const pf = estado.perfil;
    const favorables = [];
    for (let i = 0; i < n; i++) {
      const t = p.serie.t_c[i];
      if (p.serie.rh[i] >= pf.rh_min && t >= pf.t_rango_c[0] && t <= pf.t_rango_c[1]) favorables.push(i);
    }
    const dsel = estado.dia !== null && estado.datos.dias ? estado.datos.dias[estado.dia] : null;
    const dia = dsel && dsel.inicio < n ? [dsel.inicio, Math.min(dsel.fin, n - 1)] : null;
    const calmas = new Set();
    (p.franjas_calmas || []).forEach(([a, b]) => { for (let i = a; i <= b; i++) calmas.add(i); });
    const base = (extra) => ({
      responsive: true, maintainAspectRatio: false, animation: false,
      interaction: { mode: "index", intersect: false },
      elements: { point: { radius: 0, hoverRadius: 4 }, line: { borderWidth: 2, tension: 0.25 } },
      scales: {
        x: { ticks: { maxTicksLimit: 7, maxRotation: 0, color: "#5c6660", font: { size: 10.5 } }, grid: { display: false } },
        y: { ticks: { color: "#5c6660", font: { size: 10.5 }, maxTicksLimit: 5 }, grid: { color: "#eef1ec" }, ...extra.y },
      },
      plugins: { legend: { display: false }, tooltip: { callbacks: extra.tooltip || {} }, fondos: { dia, ...extra.fondos } },
    });
    const css = getComputedStyle(document.documentElement);
    const azul = css.getPropertyValue("--serie").trim(), gris = css.getPropertyValue("--serie-gfs").trim();
    const g = p.serie_gfs || {};

    if (p.serie.rh) estado.graficos.push(new Chart(document.getElementById("g-rh"), {
      type: "line", plugins: [pluginFondos],
      data: { labels: etiquetas, datasets: [
        { label: "Modelo 3 km", data: p.serie.rh.slice(0, n), borderColor: azul },
        ...(g.rh ? [{ label: "Global 27 km", data: g.rh.slice(0, n), borderColor: gris, borderDash: [5, 4] }] : []),
      ] },
      options: base({ y: { min: 0, max: 100 }, tooltip: { label: (c) => `${c.dataset.label}: ${c.parsed.y.toFixed(0)} %` },
        fondos: { columnas: favorables, colorColumnas: "rgba(217,98,43,.16)",
          bandas: [{ de: pf.rh_min - pf.rmse_rh, a: pf.rh_min, color: "rgba(141,151,143,.22)" }],
          lineas: [{ y: pf.rh_min, color: "#a13a17", guiones: [4, 3] }] } }),
    }));
    estado.graficos.push(new Chart(document.getElementById("g-t"), {
      type: "line", plugins: [pluginFondos],
      data: { labels: etiquetas, datasets: [
        { label: "Modelo 3 km", data: p.serie.t_c.slice(0, n), borderColor: azul },
        ...(g.t_c ? [{ label: "Global 27 km", data: g.t_c.slice(0, n), borderColor: gris, borderDash: [5, 4] }] : []),
      ] },
      options: base({ tooltip: { label: (c) => `${c.dataset.label}: ${c.parsed.y.toFixed(1)} °C` },
        fondos: { columnas: favorables, colorColumnas: "rgba(217,98,43,.10)",
          bandas: [{ de: pf.t_rango_c[0], a: pf.t_rango_c[1], color: "rgba(217,98,43,.10)" }] } }),
    }));
    const vel = p.serie.u_ms.slice(0, n).map((u, i) => Math.hypot(u, p.serie.v_ms[i]) * 3.6);
    estado.graficos.push(new Chart(document.getElementById("g-v"), {
      type: "bar", plugins: [pluginFondos],
      data: { labels: etiquetas, datasets: [{ label: "Viento", data: vel, borderRadius: 2,
        backgroundColor: vel.map((_, i) => (calmas.has(i) ? css.getPropertyValue("--calma").trim() : "#b7bfb9")) }] },
      options: base({ y: { min: 0 }, tooltip: { label: (c) => `Viento: ${c.parsed.y.toFixed(0)} km/h${calmas.has(c.dataIndex) ? " · franja calma" : ""}` },
        fondos: { lineas: [{ y: pf.viento_foco.velocidad_min_ms * 3.6, color: "#5c6660", guiones: [4, 3] }] } }),
    }));
  }

  /* ---------- WhatsApp ---------- */
  function textoAviso(p) {
    const ini = hora(0), fin = hora(Math.min(estado.horizonte, estado.datos.horas_utc.length) - 1);
    const lineas = [`Aviso de clima para su ${p.cultivo} · ${nombreCorto(p.nombre)} · ${fmtDia.format(ini)}–${fmtDia.format(fin)}`,
      `Etapa: ${ETAPAS[p.etapa].toLowerCase()} · Riesgo de roya amarilla: ${NIVEL[p.nivel].toUpperCase()}`];
    const dc = diasCriticos(p);
    if (p.ventana) {
      lineas.push(`Por qué: entre el ${fmtDiaHora.format(hora(p.ventana.inicio))} y el ${fmtDiaHora.format(hora(p.ventana.fin + 1))} habrá unas ${p.ventana.horas} horas seguidas de humedad muy alta y clima fresco.`);
    } else {
      lineas.push("Por qué: no se esperan muchas horas seguidas de humedad muy alta y clima fresco.");
    }
    if (dc.length) lineas.push(`Días de más riesgo: ${dc.map((d) => fmtSemanaLarga.format(fechaDia(d.k))).join(", ")}.`);
    if (p.horasFoco) lineas.push(`Además, el viento viene desde roya reportada en ${p.focoDesde}.`);
    const ds = descensos(p);
    if (ds.length) lineas.push(`Además, se espera un descenso brusco de temperatura el ${fmtSemanaLarga.format(fechaDia(ds[0].k))} (mínima de ${ds[0].minima.toFixed(0)} °C).`);
    lineas.push("Revise las hojas: rayas amarillas a lo largo de la hoja, o polvillo amarillo que mancha el dedo. Si encuentra roya, avise a su técnico.");
    if (p.etapa === "llenado_madurez") {
      lineas.push("Su cultivo ya está llenando grano: no conviene aplicar ahora.");
    } else if ((p.nivel >= 2 || p.horasFoco) && p.franjas_calmas && p.franjas_calmas.length) {
      const [a, b] = p.franjas_calmas.find(([i]) => i < estado.horizonte) || p.franjas_calmas[0];
      const lluvia = p.obs && p.obs.lluvia === "si" ? "Como hubo lluvia o neblina, consulte a su técnico si conviene un preventivo. " : "";
      lineas.push(`${lluvia}Si su técnico le indica aplicar, la hora con menos viento es el ${fmtDiaHora.format(hora(a))} a ${fmtHora.format(hora(b + 1))}.`);
    }
    lineas.push("Este aviso es solo por el clima: no confirma la enfermedad.");
    return lineas.join("\n");
  }

  let obsWa = null;
  function actualizarFab() {
    document.getElementById("fab-wa").hidden = !estado.waParcela || !!estado.waVisible;
  }
  function observarBotonWa(boton) {
    if (!("IntersectionObserver" in window)) return;
    if (obsWa) obsWa.disconnect();
    estado.waVisible = false;
    obsWa = new IntersectionObserver(([e]) => { estado.waVisible = e.isIntersecting; actualizarFab(); }, { threshold: 0.6 });
    obsWa.observe(boton);
  }

  function abrirWhatsApp(p) {
    const t = textoAviso(p);
    document.getElementById("wa-texto").textContent = t;
    document.getElementById("wa-tamano").textContent = `${new Blob([t]).size} bytes · texto plano, sin imágenes (pensado para poca señal).`;
    const abrir = document.getElementById("wa-abrir");
    abrir.href = "https://wa.me/?text=" + encodeURIComponent(t);
    abrir.innerHTML = `${IC_WA}<span>Abrir WhatsApp y elegir contacto</span>`;
    document.getElementById("wa-copiar").onclick = async () => {
      try { await navigator.clipboard.writeText(t); document.getElementById("wa-copiar").textContent = "Copiado"; } catch { /* sin permiso */ }
    };
    document.getElementById("wa-copiar").textContent = "Copiar texto";
    document.getElementById("dlg-whatsapp").showModal();
  }

  /* ---------- validación ---------- */
  function renderValidacion() {
    const m = estado.datos.modelo;
    document.getElementById("validacion-cuerpo").innerHTML = `
      <h3>Modelo en uso</h3>
      ${m && m.referencia_wrf ? `<p><b>Caso histórico.</b> ${esc(m.descripcion)}</p>`
          : m && !m.provisional ? `<p>${esc(m.descripcion || "")}</p><p>Pesos: <code>${esc(m.archivo)}</code><br>SHA-256: <code style="font-size:11px">${esc(m.sha256)}</code></p>`
          : m ? `<p><b>Modelo provisional.</b> ${esc(m.descripcion)}</p>`
          : `<p><b>Sin modelo conectado.</b> Esta pantalla usa datos sintéticos de ejemplo.</p>`}
      <h3>¿El GFS cambia la decisión? (data oficial, feb–jun 2024)</h3>
      <p class="ayuda">Zona 2 800–3 900 m. Hora favorable: RH ≥ 90 % y 5–15 °C. Día de riesgo: ≥ 6 h favorables. Referencia: WRF 3 km.</p>
      <table>
        <tr><th>Regla</th><th>WRF 3 km</th><th>GFS 27 km</th><th>Decisión distinta</th></tr>
        <tr><td>Día ≥ 6 h (elegida)</td><td>28,4 %</td><td>20,3 %</td><td>36,0 % (omite 22,1 · falsa alarma 13,9)</td></tr>
        <tr><td>Día ≥ 4 h</td><td>37,9 %</td><td>23,6 %</td><td>41,3 %</td></tr>
        <tr><td>7–15 °C, día ≥ 6 h</td><td>19,5 %</td><td>17,9 %</td><td>31,8 %</td></tr>
      </table>
      <p class="ayuda">Pendiente: medir si el modelo final reproduce estos días de riesgo (validación con corte temporal en feb–mar).</p>
      <h3>Límites</h3>
      <ul>
        <li>Indica <b>clima favorable</b> para la roya; no detecta ni confirma la enfermedad.</li>
        <li>Error de validación del modelo: humedad ~8,5 % (de ahí la zona dudosa y "revisar campo"); viento ~1,5 m/s (por eso el foco solo usa horas con ≥ 3 m/s y un abanico de ±30°).</li>
        <li>El modelo no pronostica lluvia, radiación ni temperatura de la hoja.</li>
        <li>Umbrales tomados de rangos publicados para la roya amarilla; deben confirmarse con INIA.</li>
        <li>Entrenado con la data oficial de feb–jun 2024 (Cordillera Blanca); otros meses son extrapolación.</li>
        <li>Cada parcela recibe el pronóstico de su celda de 3×3 km.</li>
        <li>Para avisos oficiales de heladas, lluvias y friaje: <a href="https://www.senamhi.gob.pe/" target="_blank" rel="noopener">SENAMHI</a> (externo).</li>
        <li>Los reportes de roya no se verifican: los carga el equipo técnico y dejan de contar a las 3 semanas.</li>
      </ul>`;
  }

  /* ---------- mapa: clics, inspección de un punto y ubicación ---------- */
  async function inspeccionar(latlng, celda) {
    Mapa.cerrarPopup();
    Mapa.destacarCelda(celda);
    let p = { id: "tmp", temporal: true, nombre: "Punto seleccionado", lat: +latlng.lat.toFixed(4), lon: +latlng.lng.toFixed(4), celda,
              cultivo: "", etapa: "macollamiento" };
    if (estado.servidor) {
      try { p = { ...p, ...(await api("GET", `/api/celda?lat=${p.lat}&lon=${p.lon}`)) }; } catch { /* solo niveles de la celda */ }
    }
    estado.temporal = completarDesdeCeldas(p);
    render();
    mostrarDetalle();
  }

  /* En móvil el detalle queda debajo del mapa: se baja hasta él. En escritorio solo se desplaza el panel lateral. */
  function mostrarDetalle() {
    const det = document.getElementById("detalle"), panel = document.querySelector(".panel-lateral");
    if (window.matchMedia("(max-width: 1000px)").matches) det.scrollIntoView({ behavior: "smooth", block: "start" });
    else panel.scrollTo({ top: det.offsetTop - panel.offsetTop - 8, behavior: "smooth" });
  }

  function alClicVacio(latlng, celda) {
    const k = String(estado.horizonte);
    const n3 = celdaEnMatriz(estado.datos.celdas.nivel_3km[k], celda), ng = celdaEnMatriz(estado.datos.celdas.nivel_gfs[k], celda);
    const alt = estado.datos.grilla.dem ? estado.datos.grilla.dem[celda[0]][celda[1]] : null;
    Mapa.destacarCelda(celda);
    const div = document.createElement("div");
    div.className = "popup-celda";
    div.innerHTML = `<b>${alt ? alt.toLocaleString("es-PE") + " m de altitud" : "Punto del mapa"}</b><br>` +
      (enZona(celda) ? `Próximas ${textoHorizonte()}: riesgo ${NIVEL[n3]} · global ${NIVEL[ng]}` : `Fuera de la zona evaluada (2 800–3 900 m)`) +
      `<div class="popup-acciones"><button type="button" class="boton" data-a="ver">Ver pronóstico</button>` +
      `<button type="button" class="boton secundario" data-a="parcela">Añadir parcela</button>` +
      `<button type="button" class="boton secundario" data-a="reporte">Reportar roya</button></div>`;
    div.querySelector('[data-a="ver"]').addEventListener("click", () => inspeccionar(latlng, celda));
    div.querySelector('[data-a="parcela"]').addEventListener("click", () => { Mapa.cerrarPopup(); abrirNuevaParcela(latlng, celda, alt); });
    div.querySelector('[data-a="reporte"]').addEventListener("click", () => { Mapa.cerrarPopup(); abrirReporte({ lat: latlng.lat, lon: latlng.lng }); });
    Mapa.popup(latlng, div);
  }

  function alClicReporte(r, latlng) {
    const div = document.createElement("div");
    div.className = "popup-celda";
    const fuente = calcularFocos().fuentes.find((f) => f.foco.id === r.id);
    div.innerHTML = `<b>Roya reportada</b> · ${esc(nombreReporte(r))}<br>${TIPO_REPORTE[r.tipo]} · ${hace(r.fecha_utc)}` +
      (r.nota ? `<br>“${esc(r.nota)}”` : "") +
      (fuente ? `<br>${fuente.cunas.length} h con viento ≥ ${Math.round(estado.perfil.viento_foco.velocidad_min_ms * 3.6)} km/h en 48 h · ${fuente.afectadas} parcela${fuente.afectadas === 1 ? "" : "s"} viento abajo` : "") +
      `<div class="popup-acciones"><button type="button" class="boton secundario" data-a="quitar">Quitar reporte</button></div>`;
    div.querySelector('[data-a="quitar"]').addEventListener("click", async () => {
      if (!(await confirmar("¿Quitar este reporte de roya? Hágalo si fue un error o si ya se controló." + (estado.servidor ? " Se quita para todo el equipo." : "")))) return;
      Mapa.cerrarPopup();
      const tareas = [almacen.borrarReporte(r.id)];
      const o = r.parcela && estado.compartido.obs[r.parcela];
      if (o && (o.hoja === "rayas" || o.hoja === "polvillo")) { const n = { ...o }; delete n.hoja; tareas.push(almacen.obs(r.parcela, n)); }
      guardarYRender(Promise.all(tareas));
    });
    Mapa.popup(latlng, div);
  }

  function pedirUbicacion() {
    if (!navigator.geolocation) { aviso("Este navegador no permite usar la ubicación.", "error"); return; }
    aviso("Buscando su ubicación…", "info");
    navigator.geolocation.getCurrentPosition((pos) => {
      const { latitude: lat, longitude: lon, accuracy } = pos.coords;
      const celda = Mapa.celdaMasCercana(lat, lon);
      if (!celda) { aviso("Su ubicación está fuera de la zona del pronóstico de 3 km (Cordillera Blanca, Áncash).", "error"); return; }
      Mapa.marcarUbicacion(lat, lon, accuracy);
      inspeccionar({ lat, lng: lon }, celda);
    }, (e) => aviso("No se pudo obtener la ubicación: " + (e.code === 1 ? "el navegador no tiene permiso." : e.message), "error"), { enableHighAccuracy: true, timeout: 15000 });
  }

  function abrirNuevaParcela(latlng, celda, alt, desde) {
    document.getElementById("np-celda").textContent = `Celda ${celda[0]},${celda[1]}${alt ? " · " + alt + " m" : ""}. Toda la celda de 3×3 km comparte el mismo pronóstico.` +
      (estado.servidor ? " La parcela la verá todo el equipo." : " Sin servidor, se guarda solo en este navegador.");
    document.getElementById("np-etapa").innerHTML = Object.entries(ETAPAS).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");
    const form = document.getElementById("form-parcela");
    form.onsubmit = async (e) => {
      e.preventDefault();
      const nueva = { nombre: document.getElementById("np-nombre").value.trim() || "Parcela nueva",
        lat: +latlng.lat.toFixed(4), lon: +latlng.lng.toFixed(4),
        cultivo: document.getElementById("np-cultivo").value, etapa: document.getElementById("np-etapa").value };
      if (!estado.servidor) Object.assign(nueva, { celda, altitud: alt });
      try {
        const id = await almacen.crearParcela(nueva);
        document.getElementById("dlg-parcela").close();
        form.reset();
        if (desde) estado.temporal = null;
        seleccionar(id, false);
        aviso("Parcela guardada" + (estado.servidor ? ": la ve todo el equipo." : " en este navegador."));
      } catch (err) { aviso("No se pudo guardar la parcela: " + err.message, "error"); }
    };
    document.getElementById("dlg-parcela").showModal();
  }

  function avisarReporte(lat, lon) {
    const f = calcularFocos().fuentes.find((x) => Math.abs(x.foco.lat - lat) < 1e-4 && Math.abs(x.foco.lon - lon) < 1e-4);
    const n = f ? f.afectadas : 0;
    aviso(`Roya reportada. ${n ? `${n} parcela${n > 1 ? "s quedan" : " queda"} viento abajo: ya aparece${n > 1 ? "n" : ""} en "Qué hacer".` : "Ninguna parcela queda viento abajo en las próximas 48 h."}`);
  }

  function abrirReporte(lugar) {
    document.getElementById("rep-lugar").textContent = lugar.nombre ? `Parcela: ${lugar.nombre}.` : `Punto: ${lugar.lat.toFixed(4)}, ${lugar.lon.toFixed(4)}.`;
    const form = document.getElementById("form-reporte");
    form.reset();
    form.onsubmit = async (e) => {
      e.preventDefault();
      const tipo = form.querySelector('input[name="rep-tipo"]:checked').value;
      const r = { lat: +lugar.lat.toFixed(5), lon: +lugar.lon.toFixed(5), tipo, nota: document.getElementById("rep-nota").value.trim(), parcela: lugar.parcela || null };
      const tareas = [almacen.crearReporte(r)];
      if (lugar.parcela) tareas.push(almacen.obs(lugar.parcela, { ...(estado.compartido.obs[lugar.parcela] || {}), hoja: tipo }));
      document.getElementById("dlg-reporte").close();
      if (await guardarYRender(Promise.all(tareas))) avisarReporte(r.lat, r.lon);
    };
    document.getElementById("dlg-reporte").showModal();
  }

  /* ---------- orquestación ---------- */
  function seleccionar(id, centrar) {
    estado.seleccion = id;
    estado.temporal = null;
    render();
    const p = todasLasParcelas().find((x) => x.id === id);
    if (p && centrar) Mapa.centrar(p.lat, p.lon);
    if (p) Mapa.destacarCelda(p.celda);
  }

  function nivelEnMapa(p) {
    if (estado.dia !== null && p.por_dia && p.por_dia[estado.dia]) return p.por_dia[estado.dia][estado.fuente === "gfs" ? "nivel_gfs" : "nivel_3km"];
    return estado.fuente === "gfs" ? p.nivelGfs : p.nivel;
  }

  function render() {
    const { lista } = vista();
    renderSelectorDias();
    renderIndicadores(lista);
    renderResumen(lista);
    renderLista(lista);
    renderDetalle(lista);
    renderMapa(lista);
    const ec = document.getElementById("estado-compartido");
    ec.textContent = estado.servidor ? "Parcelas y reportes compartidos con el equipo." : "Sin servidor: lo que agregue se guarda solo en este navegador.";
  }

  function renderMapa(lista) {
    const c = estado.datos.celdas;
    const porDia = estado.dia !== null && c.dia_3km;
    const m3 = porDia ? c.dia_3km[estado.dia] : c.nivel_3km[String(estado.horizonte)];
    const mg = porDia ? c.dia_gfs[estado.dia] : c.nivel_gfs[String(estado.horizonte)];
    if (estado.fuente === "comparar") Mapa.pintarCeldas(m3, mg);
    else Mapa.pintarCeldas(estado.fuente === "gfs" ? mg : m3);
    Mapa.pintarParcelas(lista.map((p) => ({ ...p, nivel: nivelEnMapa(p) })), estado.temporal ? null : estado.seleccion, null);
    Mapa.pintarReportes(estado.compartido.reportes, alClicReporte);
    const { fuentes } = calcularFocos();
    Mapa.mostrarFocos(fuentes, estado.perfil.viento_foco);
    const info = document.getElementById("foco-info");
    if (fuentes.length) {
      const afectadas = lista.filter((p) => p.horasFoco).length;
      info.hidden = false;
      info.innerHTML = `<b>Roya reportada en ${fuentes.length} punto${fuentes.length > 1 ? "s" : ""}</b><br>` +
        `Con el viento de las próximas ${estado.perfil.viento_foco.horizonte_h} h, ${afectadas} parcela${afectadas === 1 ? " queda" : "s quedan"} viento abajo (hasta ${estado.perfil.viento_foco.alcance_km} km). ` +
        `Clic en un rombo para ver o quitar el reporte.`;
    } else {
      info.hidden = true;
    }
  }

  function cargarScript(src) {
    return new Promise((ok, mal) => { const s = document.createElement("script"); s.src = src; s.onload = ok; s.onerror = mal; document.head.appendChild(s); });
  }

  async function cargar() {
    if (new URLSearchParams(location.search).get("caso") === "demo") {
      estado.modo = "demo";
      try { await cargarScript("datos_demo.js"); return window.DATOS_DEMO; } catch { /* sigue con el pronóstico */ }
      estado.modo = "vivo";
    }
    try {
      const r = await fetch("/api/pronostico", { cache: "no-store" });
      if (r.status === 503) esperarPronostico();
      if (!r.ok) throw new Error(r.status);
      estado.guardado = r.headers.get("X-Roya-Guardado") === "1";
      return await r.json();
    } catch {
      return window.DATOS_EJEMPLO;
    }
  }

  /* El servidor aún prepara el pronóstico (primera descarga tras un reinicio): se muestra el ejemplo
     y se recarga sola cuando el pronóstico real está listo. */
  function esperarPronostico() {
    const t = setInterval(async () => {
      try {
        const e = await (await fetch("/api/estado", { cache: "no-store" })).json();
        if (e.listo) { clearInterval(t); location.reload(); }
      } catch { /* sin conexión: se reintenta */ }
    }, 30000);
  }

  /* Capa 2 · contexto macro: avisos regionales vigentes de SENAMHI (fuente externa, no modelada a 3 km). */
  async function contextoSenamhi() {
    if (!estado.servidor) return;
    let avisos = [];
    try { avisos = (await api("GET", "/api/contexto")).avisos || []; } catch { return; }
    const el = document.getElementById("aviso-senamhi");
    if (!avisos.length) { el.hidden = true; return; }
    el.innerHTML = `<span class="fuente-ext">Fuente externa SENAMHI · no modelado a 3 km</span>` + avisos.map((a) =>
      `<span class="senamhi-aviso ${esc(a.nivel)}"><b>${esc(a.titulo)}</b>${a.detalle ? ` · ${esc(a.detalle)}` : ""}` +
      ` <small>hasta ${fmtCompleto.format(new Date(a.hasta))}</small>` +
      (a.url && /^https:\/\//.test(a.url) ? ` <a href="${esc(a.url)}" target="_blank" rel="noopener">ver aviso</a>` : "") + `</span>`).join("");
    el.hidden = false;
  }

  /* Cada minuto trae lo que agregó el resto del equipo (solo si cambió y no hay un diálogo abierto). */
  function sincronizar() {
    if (!estado.servidor) return;
    setInterval(async () => {
      if (document.querySelector("dialog[open]") || document.hidden) return;
      const antes = JSON.stringify(estado.compartido);
      try { await almacen.cargar(); } catch { return; }
      // el servidor ya tiene un pronóstico nuevo: las series compartidas vienen con otras horas
      if (estado.compartido.emision_utc && estado.compartido.emision_utc !== estado.datos.emision_utc) { location.reload(); return; }
      if (JSON.stringify(estado.compartido) !== antes) render();
    }, 60000);
  }

  async function iniciar() {
    estado.datos = await cargar();
    const cargando = document.getElementById("cargando");
    if (!estado.datos) { cargando.innerHTML = "<div class='cargando-caja'><p><b>No hay pronóstico disponible.</b></p><p class='ayuda'>Revise la conexión e intente de nuevo.</p></div>"; return; }
    if (estado.modo !== "demo" && estado.datos.ejemplo) estado.modo = "ejemplo";
    estado.servidor = estado.modo === "vivo";
    if (estado.datos.perfil_cfg) estado.perfil = { ...PERFIL_DEFECTO, ...estado.datos.perfil_cfg };
    if (!estado.datos.horizontes.includes(estado.horizonte)) estado.horizonte = estado.datos.horizontes[0];
    estado.datos.dias = estado.datos.dias || [];
    try { await almacen.cargar(); } catch { /* sigue con lo vacío */ }

    Mapa.iniciar(estado.datos, { alClicVacio, alClicParcela: (id) => seleccionar(id, false), alPedirUbicacion: pedirUbicacion });
    renderBarra();
    renderValidacion();
    document.getElementById("horizonte").addEventListener("change", (e) => { estado.horizonte = +e.target.value; render(); });
    document.getElementById("filtro-cultivo").addEventListener("change", (e) => { estado.cultivo = e.target.value; render(); });
    document.getElementById("abrir-validacion").addEventListener("click", () => document.getElementById("dlg-validacion").showModal());
    const bienvenida = document.getElementById("dlg-bienvenida");
    document.getElementById("abrir-bienvenida").addEventListener("click", () => bienvenida.showModal());
    bienvenida.addEventListener("close", () => localStorage.setItem(CLAVE + "bienvenida", "1"));
    if (!localStorage.getItem(CLAVE + "bienvenida") && estado.modo !== "demo") bienvenida.showModal();
    document.getElementById("reproducir").addEventListener("click", alternarRecorrido);
    document.querySelectorAll(".mapa-barra .vista button").forEach((b) => b.addEventListener("click", () => {
      document.querySelectorAll(".mapa-barra .vista button").forEach((x) => { x.classList.toggle("activo", x === b); x.setAttribute("aria-pressed", x === b); });
      estado.fuente = b.dataset.fuente;
      render();
    }));
    estado.seleccion = vista().lista[0]?.id ?? null;
    render();
    sincronizar();
    contextoSenamhi();
    cargando.classList.add("listo");
    setTimeout(() => cargando.remove(), 400);
    // en celular el aviso de arriba se muestra en dos líneas; tocarlo lo despliega
    document.getElementById("aviso-ejemplo").addEventListener("click", (e) => { if (e.target.tagName !== "A") e.currentTarget.classList.toggle("abierto"); });
    if (estado.guardado) aviso("Sin conexión: se muestra el último pronóstico guardado. Lo que agregue no se guardará hasta tener señal.", "info");
    registrarSinConexion();
  }

  /* Con servidor, la app queda guardada en el teléfono: sin señal se abre con el último pronóstico. */
  function registrarSinConexion() {
    if (!("serviceWorker" in navigator) || !location.protocol.startsWith("http")) return;
    navigator.serviceWorker.register("sw.js").catch(() => { /* sin modo sin conexión */ });
  }

  iniciar();
})();
