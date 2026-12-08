/* Roya 3K · lógica de la interfaz. Lee el pronóstico de /api/pronostico; si no hay servidor,
   usa window.DATOS_EJEMPLO (sintético) y lo anuncia en pantalla. */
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
  const PERFIL_DEFECTO = {
    rh_min: 90, t_rango_c: [5, 15], rmse_rh: 8.5,
    viento_foco: { velocidad_min_ms: 3.0, horizonte_h: 48, abanico_grados: 30, alcance_km: 15 },
  };
  const CLAVE = "roya3k:";

  const estado = {
    datos: null, perfil: PERFIL_DEFECTO, horizonte: 72, cultivo: "todos", fuente: "3km",
    seleccion: null, foco: guardado("foco", null),
    etapas: guardado("etapas", {}), obs: guardado("obs", {}), extra: guardado("extra", []),
    graficos: [],
  };

  /* ---------- utilidades ---------- */
  function guardado(k, def) { try { return JSON.parse(localStorage.getItem(CLAVE + k)) ?? def; } catch { return def; } }
  function guardar(k, v) { localStorage.setItem(CLAVE + k, JSON.stringify(v)); }
  function esc(s) { return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
  function fechaUTC(s) { return new Date(Date.UTC(+s.slice(0, 4), +s.slice(4, 6) - 1, +s.slice(6, 8), +s.slice(8, 10))); }
  const fmtDiaHora = new Intl.DateTimeFormat("es-PE", { timeZone: "America/Lima", weekday: "short", hour: "2-digit", minute: "2-digit", hour12: false });
  const fmtHora = new Intl.DateTimeFormat("es-PE", { timeZone: "America/Lima", hour: "2-digit", minute: "2-digit", hour12: false });
  const fmtDia = new Intl.DateTimeFormat("es-PE", { timeZone: "America/Lima", day: "numeric", month: "short" });
  const fmtCompleto = new Intl.DateTimeFormat("es-PE", { timeZone: "America/Lima", weekday: "long", day: "numeric", month: "long", hour: "2-digit", minute: "2-digit", hour12: false });
  function hora(i) { return fechaUTC(estado.datos.horas_utc[i]); }
  function nombreCorto(n) { return n.replace(/^Parcela demo · /, ""); }
  function insignia(n, extra = "") { return `<span class="nivel n${n} ${extra}">${NIVEL[n]}</span>`; }

  /* ---------- modelo de vista de parcelas ---------- */
  function todasLasParcelas() { return estado.datos.parcelas.concat(estado.extra); }

  function nivelCelda(fuente, celda) {
    const m = estado.datos.celdas[fuente === "gfs" ? "nivel_gfs" : "nivel_3km"][String(estado.horizonte)];
    const n = m[celda[0]][celda[1]];
    return n < 0 ? 0 : n;
  }

  function rumboViento(u, v) { return (Math.atan2(u, v) * 180 / Math.PI + 360) % 360; }

  function calcularFoco() {
    const foco = todasLasParcelas().find((p) => p.id === estado.foco);
    if (!foco || !foco.serie) return { foco, cunas: [], horasPorParcela: {} };
    const cfg = estado.perfil.viento_foco;
    const cunas = [];
    const n = Math.min(cfg.horizonte_h, foco.serie.u_ms.length);
    for (let i = 0; i < n; i++) {
      const u = foco.serie.u_ms[i], v = foco.serie.v_ms[i];
      if (Math.hypot(u, v) >= cfg.velocidad_min_ms) cunas.push({ i, rumbo: rumboViento(u, v) });
    }
    const horasPorParcela = {};
    todasLasParcelas().forEach((p) => {
      if (p.id === foco.id) return;
      const { km, rumbo } = Mapa.distanciaYRumbo(foco.lat, foco.lon, p.lat, p.lon);
      if (km > cfg.alcance_km) return;
      const h = cunas.filter((c) => Math.abs(((rumbo - c.rumbo + 540) % 360) - 180) <= cfg.abanico_grados).length;
      if (h > 0) horasPorParcela[p.id] = h;
    });
    return { foco, cunas, horasPorParcela };
  }

  function vista() {
    const h = String(estado.horizonte);
    const { horasPorParcela } = calcularFoco();
    const lista = todasLasParcelas()
      .filter((p) => estado.cultivo === "todos" || p.cultivo === estado.cultivo)
      .map((p) => {
        const etapa = estado.etapas[p.id] || p.etapa;
        const ph = p.por_horizonte ? p.por_horizonte[h] : null;
        const nivel = ph ? ph.nivel_3km : nivelCelda("3km", p.celda);
        const nivelGfs = ph ? ph.nivel_gfs : nivelCelda("gfs", p.celda);
        const obs = estado.obs[p.id] || {};
        const conRoya = obs.hoja === "rayas" || obs.hoja === "polvillo";
        const horasFoco = horasPorParcela[p.id] || 0;
        const peso = PESO_ETAPA[etapa] ?? 1;
        const horasVentana = ph && ph.ventana ? ph.ventana.horas : 0;
        const puntaje = (conRoya && peso > 0 ? 1000 : 0) + (horasFoco && peso > 0 ? 400 : 0) + nivel * 100 * peso + horasVentana / 10
          - (peso === 0 ? 50 : 0);   // en llenado–madurez ya no se interviene: al final de la lista
        return { ...p, etapa, nivel, nivelGfs, revisar: ph ? ph.revisar_campo : false, ventana: ph ? ph.ventana : null,
                 obs, conRoya, horasFoco, puntaje };
      })
      .sort((a, b) => b.puntaje - a.puntaje);
    lista.forEach((p, k) => { p.orden = k + 1; });
    return lista;
  }

  /* Matriz de recomendación: clima 3 km × etapa × lo observado en la hoja. */
  function recomendacion(p) {
    if (p.etapa === "llenado_madurez") {
      return { texto: "No conviene aplicar: el cultivo ya está llenando grano. Priorizar la cosecha.", clase: "" };
    }
    const climaAlto = p.nivel >= 2 || p.horasFoco > 0;
    if (p.conRoya && climaAlto) {
      return { texto: "Prioridad máxima: intervenir en esta parcela según el manejo que indique el técnico, marcarla como foco y avisar a las parcelas viento abajo.", clase: "max" };
    }
    if (p.conRoya) {
      return { texto: "Avisar al técnico y marcar como foco: hay roya en la hoja aunque el clima no la favorezca. Confirmar el diagnóstico.", clase: "max" };
    }
    if (climaAlto) {
      const motivo = p.horasFoco ? `el viento viene desde un foco confirmado (${p.horasFoco} h en las próximas 48 h)` : `clima favorable para la roya`;
      return { texto: `Revisar primero esta parcela en los próximos días, sobre todo las hojas superiores: ${motivo}.`, clase: "n" + Math.max(p.nivel, 2) };
    }
    return { texto: "Vigilancia de rutina. No hace falta aplicar.", clase: "", nota: p.revisar ? "Nivel con incertidumbre por la humedad: conviene revisar en campo." : "" };
  }

  function textoVentana(v, nivel) {
    if (!v || nivel === 0) return "—";
    const a = hora(v.inicio), b = hora(v.fin + 1);
    return `${fmtDiaHora.format(a)}–${fmtHora.format(b)}<div class="alt">${v.horas} h seguidas</div>`;
  }

  /* ---------- render: barra, resumen y tabla ---------- */
  function renderBarra() {
    const d = estado.datos;
    const fuente = d.ejemplo ? "ejemplo" : d.fuente === "cache" ? "caché (sin conexión a Open-Meteo)" : "Open-Meteo en vivo";
    document.getElementById("emision").innerHTML = `Pronóstico GFS desde <b>${fmtCompleto.format(fechaUTC(d.emision_utc))}</b> · fuente: ${fuente}`;
    const aviso = document.getElementById("aviso-ejemplo");
    const provisional = !d.ejemplo && d.modelo && d.modelo.provisional;
    aviso.hidden = !(d.ejemplo || provisional);
    if (provisional) aviso.innerHTML = "<strong>MODELO PROVISIONAL.</strong> El clima es el GFS real de hoy, pero la capa de 3 km todavía no usa el modelo de Kaggle: es el GFS interpolado con corrección de temperatura por altura. Por eso casi no difiere del GFS.";
    const sel = document.getElementById("horizonte");
    sel.innerHTML = d.horizontes.map((h) => `<option value="${h}" ${h === estado.horizonte ? "selected" : ""}>${h === 120 ? "5 días" : h + " h"}</option>`).join("");
  }

  function renderResumen(lista) {
    const alerta3 = lista.filter((p) => p.nivel >= 2), alertaG = lista.filter((p) => p.nivelGfs >= 2);
    const nuevas = lista.filter((p) => p.nivel >= 2 && p.nivelGfs < 2).length;
    const evitadas = lista.filter((p) => p.nivelGfs >= 2 && p.nivel < 2).length;
    const h = estado.horizonte === 120 ? "5 días" : estado.horizonte + " h";
    const zona = (m) => { let a = 0, t = 0; m.forEach((f) => f.forEach((n) => { if (n >= 0) { t++; if (n >= 2) a++; } })); return Math.round(100 * a / Math.max(t, 1)); };
    const c = estado.datos.celdas, k = String(estado.horizonte);
    document.getElementById("resumen").innerHTML =
      `<b>Próximas ${h}.</b> Con GFS (27 km) entrarían en alerta <b>${alertaG.length} de ${lista.length}</b> parcelas; ` +
      `a 3 km, <b>${alerta3.length}</b>` +
      (nuevas || evitadas ? ` (${[nuevas ? `${nuevas} que el GFS no veía` : "", evitadas ? `${evitadas} falsa${evitadas > 1 ? "s" : ""} alarma${evitadas > 1 ? "s" : ""} evitada${evitadas > 1 ? "s" : ""}` : ""].filter(Boolean).join(" y ")})` : "") +
      `.<br><span class="ayuda">En toda la zona evaluada: ${zona(c.nivel_3km[k])} % de celdas en alerta a 3 km frente a ${zona(c.nivel_gfs[k])} % con GFS.</span>`;
  }

  function renderTabla(lista) {
    const tbody = document.querySelector("#tabla tbody");
    tbody.innerHTML = lista.map((p) => {
      const etiquetas = [
        p.conRoya ? `<span class="etiqueta foco">roya observada</span>` : "",
        p.id === estado.foco ? `<span class="etiqueta foco">foco</span>` : "",
        p.horasFoco ? `<span class="etiqueta foco">viento del foco · ${p.horasFoco} h</span>` : "",
        p.revisar ? `<span class="etiqueta campo">revisar campo</span>` : "",
      ].join("");
      const opciones = Object.entries(ETAPAS).map(([k, v]) => `<option value="${k}" ${k === p.etapa ? "selected" : ""}>${v}</option>`).join("");
      return `<tr data-id="${esc(p.id)}" class="${p.id === estado.seleccion ? "seleccionada" : ""}">
        <td class="orden">${p.orden}</td>
        <td><div class="nombre">${esc(nombreCorto(p.nombre))}</div><div class="alt">${p.altitud ? p.altitud.toLocaleString("es-PE") + " m" : ""}</div></td>
        <td><div class="alt" style="text-transform:capitalize">${esc(p.cultivo)}</div><select data-etapa="${esc(p.id)}" aria-label="Etapa del cultivo">${opciones}</select></td>
        <td>${insignia(p.nivel)}<div class="etiquetas">${etiquetas}</div></td>
        <td class="ventana">${textoVentana(p.ventana, p.nivel)}</td>
        <td>${insignia(p.nivelGfs, "gfs")}</td>
      </tr>`;
    }).join("");
    tbody.querySelectorAll("tr").forEach((tr) => tr.addEventListener("click", () => seleccionar(tr.dataset.id, true)));
    tbody.querySelectorAll("select[data-etapa]").forEach((s) => {
      s.addEventListener("click", (e) => e.stopPropagation());
      s.addEventListener("change", () => { estado.etapas[s.dataset.etapa] = s.value; guardar("etapas", estado.etapas); render(); });
    });
  }

  /* ---------- detalle ---------- */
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

  function renderDetalle(lista) {
    const cont = document.getElementById("detalle");
    estado.graficos.forEach((g) => g.destroy());
    estado.graficos = [];
    const p = lista.find((x) => x.id === estado.seleccion);
    if (!p) { cont.hidden = true; return; }
    cont.hidden = false;
    const r = recomendacion(p);
    const esExtra = estado.extra.some((x) => x.id === p.id);
    cont.innerHTML = `
      <div class="detalle-cab">
        <div>
          <h3>${esc(nombreCorto(p.nombre))}</h3>
          <div class="meta"><span style="text-transform:capitalize">${esc(p.cultivo)}</span> · ${ETAPAS[p.etapa]}${p.altitud ? " · " + p.altitud.toLocaleString("es-PE") + " m" : ""} · celda ${p.celda[0]},${p.celda[1]}</div>
          <div class="meta">Toda la celda de 3×3 km comparte el mismo pronóstico.</div>
        </div>
        <div style="text-align:right">${insignia(p.nivel)}<div class="meta" style="margin-top:4px">GFS: ${NIVEL[p.nivelGfs]}</div></div>
      </div>
      <div class="recomendacion ${r.clase}">${r.texto}${r.nota ? `<small>${r.nota}</small>` : ""}<small>Indica clima favorable para la roya, no confirma la enfermedad.</small></div>
      ${p.serie ? `
        <div class="grafico"><h4>Humedad relativa a 2 m (%)</h4>
          <div class="leyenda-graf"><span><i></i>Modelo 3 km</span><span><i class="gfs"></i>GFS 27 km</span><span><i class="duda"></i>Zona dudosa (90 % ± 8,5)</span><span><i class="caja"></i>Horas favorables</span></div>
          <div class="lienzo"><canvas id="g-rh"></canvas></div></div>
        <div class="grafico"><h4>Temperatura a 2 m (°C)</h4>
          <div class="leyenda-graf"><span><i></i>Modelo 3 km</span><span><i class="gfs"></i>GFS 27 km</span><span><i class="caja"></i>Rango favorable 5–15 °C</span></div>
          <div class="lienzo"><canvas id="g-t"></canvas></div></div>
        <div class="grafico"><h4>Viento a 10 m (km/h)</h4>
          <div class="leyenda-graf"><span><i class="calma"></i>Franja calma (06–17 h)</span><span>Línea: 11 km/h, desde ahí la dirección es confiable para el foco</span></div>
          <div class="lienzo"><canvas id="g-v"></canvas></div></div>`
      : `<p class="ayuda">La serie horaria de esta celda se carga desde el servidor (/api/celda). Con los datos de ejemplo solo se muestra el nivel de la celda.</p>`}
      <div class="verificacion">
        <h4>Verificación en campo</h4>
        <div class="referencias">
          <div class="referencia">${REF_SINTOMA}<b>Síntoma</b>Rayas amarillentas a lo largo de la hoja, entre las nervaduras.</div>
          <div class="referencia">${REF_SIGNO}<b>Signo</b>Pústulas en línea con polvillo amarillo-anaranjado que mancha el dedo.</div>
        </div>
        ${preguntas(p)}
      </div>
      <div class="acciones">
        <button type="button" class="boton" id="btn-wa">Aviso por WhatsApp</button>
        <button type="button" class="boton secundario" id="btn-foco">${estado.foco === p.id ? "Quitar foco" : "Marcar como foco de roya"}</button>
        ${esExtra ? `<button type="button" class="boton secundario" id="btn-borrar">Quitar parcela</button>` : ""}
      </div>`;

    cont.querySelectorAll(".opcion").forEach((b) => b.addEventListener("click", () => {
      const o = estado.obs[p.id] || {};
      o[b.dataset.q] = o[b.dataset.q] === b.dataset.v ? undefined : b.dataset.v;
      estado.obs[p.id] = o;
      guardar("obs", estado.obs);
      enviarRegistro(p, o);
      render();
    }));
    cont.querySelector("#btn-wa").addEventListener("click", () => abrirWhatsApp(p));
    cont.querySelector("#btn-foco").addEventListener("click", () => {
      if (!p.serie && estado.foco !== p.id) { alert("Para usar esta parcela como foco hace falta su serie de viento (servidor)."); return; }
      estado.foco = estado.foco === p.id ? null : p.id;
      guardar("foco", estado.foco);
      render();
    });
    const borrar = cont.querySelector("#btn-borrar");
    if (borrar) borrar.addEventListener("click", () => {
      estado.extra = estado.extra.filter((x) => x.id !== p.id);
      guardar("extra", estado.extra);
      estado.seleccion = null;
      render();
    });
    if (p.serie) dibujarGraficos(p);
  }

  /* Fondos en coordenadas de datos: bandas horizontales, líneas y columnas sombreadas. */
  const pluginFondos = {
    id: "fondos",
    beforeDatasetsDraw(chart, _args, opts) {
      const { ctx, chartArea: a, scales: { x, y } } = chart;
      ctx.save();
      (opts.columnas || []).forEach((i) => {
        const x0 = x.getPixelForValue(i) - (x.getPixelForValue(1) - x.getPixelForValue(0)) / 2;
        ctx.fillStyle = opts.colorColumnas;
        ctx.fillRect(x0, a.top, x.getPixelForValue(1) - x.getPixelForValue(0), a.bottom - a.top);
      });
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
      plugins: { legend: { display: false }, tooltip: { callbacks: extra.tooltip || {} }, fondos: extra.fondos },
    });
    const css = getComputedStyle(document.documentElement);
    const azul = css.getPropertyValue("--serie").trim(), gris = css.getPropertyValue("--serie-gfs").trim();
    const g = p.serie_gfs || {};

    estado.graficos.push(new Chart(document.getElementById("g-rh"), {
      type: "line", plugins: [pluginFondos],
      data: { labels: etiquetas, datasets: [
        { label: "Modelo 3 km", data: p.serie.rh.slice(0, n), borderColor: azul },
        ...(g.rh ? [{ label: "GFS 27 km", data: g.rh.slice(0, n), borderColor: gris, borderDash: [5, 4] }] : []),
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
        ...(g.t_c ? [{ label: "GFS 27 km", data: g.t_c.slice(0, n), borderColor: gris, borderDash: [5, 4] }] : []),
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
    if (p.ventana) {
      lineas.push(`Por qué: entre el ${fmtDiaHora.format(hora(p.ventana.inicio))} y el ${fmtDiaHora.format(hora(p.ventana.fin + 1))} habrá unas ${p.ventana.horas} horas seguidas de humedad muy alta y clima fresco.`);
    } else {
      lineas.push("Por qué: no se esperan muchas horas seguidas de humedad muy alta y clima fresco.");
    }
    if (p.horasFoco) lineas.push("Además, el viento viene desde una chacra con roya confirmada.");
    lineas.push("Revise las hojas: rayas amarillas a lo largo de la hoja, o polvillo amarillo que mancha el dedo. Si encuentra roya, avise a su técnico.");
    if (p.etapa === "llenado_madurez") {
      lineas.push("Su cultivo ya está llenando grano: no conviene aplicar ahora.");
    } else if ((p.nivel >= 2 || p.horasFoco) && p.franjas_calmas && p.franjas_calmas.length) {
      const [a, b] = p.franjas_calmas.find(([i]) => i < estado.horizonte) || p.franjas_calmas[0];
      lineas.push(`Si su técnico le indica aplicar, la hora con menos viento es el ${fmtDiaHora.format(hora(a))} a ${fmtHora.format(hora(b + 1))}.`);
    }
    lineas.push("Este aviso es solo por el clima: no confirma la enfermedad.");
    return lineas.join("\n");
  }

  function abrirWhatsApp(p) {
    const t = textoAviso(p);
    document.getElementById("wa-texto").textContent = t;
    document.getElementById("wa-tamano").textContent = `${new Blob([t]).size} bytes · texto plano, sin imágenes (pensado para poca señal).`;
    document.getElementById("wa-abrir").href = "https://wa.me/?text=" + encodeURIComponent(t);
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
      ${m && !m.provisional ? `<p>Pesos: <code>${esc(m.archivo)}</code><br>SHA-256: <code style="font-size:11px">${esc(m.sha256)}</code></p>`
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
      </ul>`;
  }

  /* ---------- registro en servidor (si existe) ---------- */
  function enviarRegistro(p, o) {
    if (estado.datos.ejemplo) return;
    fetch("/api/registro", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ parcela: p.id, celda: p.celda, nivel_3km: p.nivel, emision_utc: estado.datos.emision_utc, ...o }) }).catch(() => {});
  }

  /* ---------- mapa: clics ---------- */
  function alClicVacio(latlng, celda) {
    const n3 = nivelCelda("3km", celda), ng = nivelCelda("gfs", celda);
    const enZona = estado.datos.celdas.nivel_3km[String(estado.horizonte)][celda[0]][celda[1]] >= 0;
    const alt = estado.datos.grilla.dem ? estado.datos.grilla.dem[celda[0]][celda[1]] : null;
    Mapa.destacarCelda(celda);
    const div = document.createElement("div");
    div.innerHTML = `<b>Celda ${celda[0]},${celda[1]}</b>${alt ? ` · ${alt.toLocaleString("es-PE")} m` : ""}<br>` +
      (enZona ? `Riesgo 3 km: ${NIVEL[n3]} · GFS: ${NIVEL[ng]}` : `Fuera de la zona evaluada (2 800–3 900 m)`) +
      `<br><button type="button" class="boton">Añadir parcela aquí</button>`;
    div.querySelector("button").addEventListener("click", () => { Mapa.cerrarPopup(); abrirNuevaParcela(latlng, celda, alt); });
    Mapa.popup(latlng, div);
  }

  function abrirNuevaParcela(latlng, celda, alt) {
    document.getElementById("np-celda").textContent = `Celda ${celda[0]},${celda[1]}${alt ? " · " + alt + " m" : ""}. Toda la celda de 3×3 km comparte el mismo pronóstico.`;
    document.getElementById("np-etapa").innerHTML = Object.entries(ETAPAS).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");
    const form = document.getElementById("form-parcela");
    form.onsubmit = async (e) => {
      e.preventDefault();
      const nueva = { id: "u" + Date.now(), nombre: document.getElementById("np-nombre").value.trim() || "Parcela nueva",
        lat: +latlng.lat.toFixed(4), lon: +latlng.lng.toFixed(4), altitud: alt, celda,
        cultivo: document.getElementById("np-cultivo").value, etapa: document.getElementById("np-etapa").value };
      if (!estado.datos.ejemplo) {
        try {
          const r = await fetch(`/api/celda?lat=${nueva.lat}&lon=${nueva.lon}`);
          if (r.ok) Object.assign(nueva, await r.json());
        } catch { /* se queda solo con el nivel de la celda */ }
      }
      estado.extra.push(nueva);
      guardar("extra", estado.extra);
      document.getElementById("dlg-parcela").close();
      form.reset();
      seleccionar(nueva.id, false);
    };
    document.getElementById("dlg-parcela").showModal();
  }

  /* ---------- orquestación ---------- */
  function seleccionar(id, centrar) {
    estado.seleccion = id;
    render();
    const p = todasLasParcelas().find((x) => x.id === id);
    if (p && centrar) Mapa.centrar(p.lat, p.lon);
    if (p) Mapa.destacarCelda(p.celda);
  }

  function render() {
    const lista = vista();
    renderResumen(lista);
    renderTabla(lista);
    renderDetalle(lista);
    const k = String(estado.horizonte);
    Mapa.pintarCeldas(estado.datos.celdas[estado.fuente === "gfs" ? "nivel_gfs" : "nivel_3km"][k]);
    Mapa.pintarParcelas(lista.map((p) => ({ ...p, nivel: estado.fuente === "gfs" ? p.nivelGfs : p.nivel })), estado.seleccion, estado.foco);
    const { foco, cunas } = calcularFoco();
    Mapa.mostrarFoco(foco && foco.serie ? foco : null, cunas, estado.perfil.viento_foco);
    const info = document.getElementById("foco-info");
    if (foco) {
      const afectadas = lista.filter((p) => p.horasFoco).length;
      info.hidden = false;
      info.innerHTML = `<b>Foco: ${esc(nombreCorto(foco.nombre))}</b><br>` +
        (cunas.length ? `En las próximas ${estado.perfil.viento_foco.horizonte_h} h, ${cunas.length} horas con viento ≥ ${estado.perfil.viento_foco.velocidad_min_ms * 3.6} km/h. ` +
          `${afectadas} parcela${afectadas === 1 ? "" : "s"} viento abajo (hasta ${estado.perfil.viento_foco.alcance_km} km).` : "Sin horas con viento suficiente para estimar la dirección.") +
        `<br><button type="button" class="boton secundario" id="quitar-foco">Quitar foco</button>`;
      info.querySelector("#quitar-foco").onclick = () => { estado.foco = null; guardar("foco", null); render(); };
    } else {
      info.hidden = true;
    }
  }

  async function cargar() {
    try {
      const r = await fetch("/api/pronostico", { cache: "no-store" });
      if (!r.ok) throw new Error(r.status);
      return await r.json();
    } catch {
      return window.DATOS_EJEMPLO;
    }
  }

  async function iniciar() {
    estado.datos = await cargar();
    if (!estado.datos) { document.body.innerHTML = "<p style='padding:20px'>No hay pronóstico disponible.</p>"; return; }
    if (estado.datos.perfil_cfg) estado.perfil = { ...PERFIL_DEFECTO, ...estado.datos.perfil_cfg };
    if (!estado.datos.horizontes.includes(estado.horizonte)) estado.horizonte = estado.datos.horizontes[0];
    const ids = new Set(estado.datos.parcelas.map((p) => p.id).concat(estado.extra.map((p) => p.id)));
    if (estado.foco && !ids.has(estado.foco)) estado.foco = null;

    Mapa.iniciar(estado.datos, { alClicVacio, alClicParcela: (id) => seleccionar(id, false) });
    renderBarra();
    renderValidacion();
    document.getElementById("horizonte").addEventListener("change", (e) => { estado.horizonte = +e.target.value; render(); });
    document.getElementById("filtro-cultivo").addEventListener("change", (e) => { estado.cultivo = e.target.value; render(); });
    document.getElementById("abrir-validacion").addEventListener("click", () => document.getElementById("dlg-validacion").showModal());
    document.querySelectorAll(".segmentado button").forEach((b) => b.addEventListener("click", () => {
      document.querySelectorAll(".segmentado button").forEach((x) => x.classList.toggle("activo", x === b));
      estado.fuente = b.dataset.fuente;
      render();
    }));
    estado.seleccion = vista()[0]?.id ?? null;
    render();
  }

  iniciar();
})();
