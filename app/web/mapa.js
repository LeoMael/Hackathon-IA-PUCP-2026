/* Roya 3K · mapa (Leaflet): celdas de 3 km, comparación con GFS, parcelas y abanico de viento. */
(function () {
  const COLOR = { 1: "#f29d4b", 2: "#d9622b", 3: "#a13a17" };
  const RGBA = { 0: [255, 255, 255, 34], 1: [242, 157, 75, 255], 2: [217, 98, 43, 255], 3: [161, 58, 23, 255] };
  const NOMBRE = ["Sin alerta", "Bajo", "Medio", "Alto"];
  const R_TIERRA = 6371;

  let capaCeldasGfs, capaHover, divisor, posDivisor = 0.5, comparando = false;
  let mapa, capaCeldas, capaParcelas, capaFoco, capaSeleccion, capaReportes, capaUbicacion, grilla, dLat, dLon, alClicVacio, alClicParcela;

  function limitesCelda(i, j) {
    const la = grilla.lats[i], lo = grilla.lons[j];
    return [[la - dLat / 2, lo - dLon / 2], [la + dLat / 2, lo + dLon / 2]];
  }

  function celdaMasCercana(lat, lon) {
    let i = 0, j = 0, best = Infinity;
    grilla.lats.forEach((v, k) => { const d = Math.abs(v - lat); if (d < best) { best = d; i = k; } });
    best = Infinity;
    grilla.lons.forEach((v, k) => { const d = Math.abs(v - lon); if (d < best) { best = d; j = k; } });
    const dentro = lat >= grilla.lats[0] - dLat / 2 && lat <= grilla.lats[grilla.lats.length - 1] + dLat / 2 &&
                   lon >= grilla.lons[0] - dLon / 2 && lon <= grilla.lons[grilla.lons.length - 1] + dLon / 2;
    return dentro ? [i, j] : null;
  }

  /* Punto a `km` kilómetros desde (lat, lon) en dirección `rumbo` (grados desde el norte, horario). */
  function destino(lat, lon, rumbo, km) {
    const d = km / R_TIERRA, b = rumbo * Math.PI / 180, p1 = lat * Math.PI / 180, l1 = lon * Math.PI / 180;
    const p2 = Math.asin(Math.sin(p1) * Math.cos(d) + Math.cos(p1) * Math.sin(d) * Math.cos(b));
    const l2 = l1 + Math.atan2(Math.sin(b) * Math.sin(d) * Math.cos(p1), Math.cos(d) - Math.sin(p1) * Math.sin(p2));
    return [p2 * 180 / Math.PI, l2 * 180 / Math.PI];
  }

  function distanciaYRumbo(la1, lo1, la2, lo2) {
    const p1 = la1 * Math.PI / 180, p2 = la2 * Math.PI / 180, dl = (lo2 - lo1) * Math.PI / 180;
    const a = Math.sin((p2 - p1) / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
    const km = 2 * R_TIERRA * Math.asin(Math.sqrt(a));
    const y = Math.sin(dl) * Math.cos(p2), x = Math.cos(p1) * Math.sin(p2) - Math.sin(p1) * Math.cos(p2) * Math.cos(dl);
    return { km, rumbo: (Math.atan2(y, x) * 180 / Math.PI + 360) % 360 };
  }

  function iniciar(datos, opciones) {
    grilla = datos.grilla;
    dLat = (grilla.lats[grilla.lats.length - 1] - grilla.lats[0]) / (grilla.lats.length - 1);
    dLon = (grilla.lons[grilla.lons.length - 1] - grilla.lons[0]) / (grilla.lons.length - 1);
    alClicVacio = opciones.alClicVacio;
    alClicParcela = opciones.alClicParcela;

    mapa = L.map("mapa", { preferCanvas: true, zoomControl: true, attributionControl: true });
    const sat = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
      maxZoom: 17,
      attribution: "Imágenes © Esri — Esri, Maxar, Earthstar Geographics y la comunidad de usuarios de GIS",
    });
    const etiquetas = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}", {
      maxZoom: 17, opacity: 0.85,
    });
    sat.addTo(mapa);
    etiquetas.addTo(mapa);

    /* Dos paneles de celdas (3 km y GFS) para la comparación lado a lado: cada uno con su lienzo y su recorte. */
    mapa.createPane("celdasGfs").style.zIndex = 390;
    mapa.createPane("celdas3km").style.zIndex = 391;
    capaCeldas = L.layerGroup().addTo(mapa);
    capaCeldasGfs = L.layerGroup().addTo(mapa);
    capaHover = L.layerGroup().addTo(mapa);
    crearDivisor();
    mapa.on("move zoom zoomend resize viewreset", recortar);
    capaFoco = L.layerGroup().addTo(mapa);
    capaSeleccion = L.layerGroup().addTo(mapa);
    capaParcelas = L.layerGroup().addTo(mapa);
    capaReportes = L.layerGroup().addTo(mapa);
    capaUbicacion = L.layerGroup().addTo(mapa);

    /* Botón "mi ubicación": en campo, ver el pronóstico de la celda donde uno está parado. */
    const Ubicacion = L.Control.extend({
      options: { position: "topleft" },
      onAdd() {
        const b = L.DomUtil.create("button", "boton-ubicacion");
        b.type = "button"; b.title = "Mi ubicación"; b.setAttribute("aria-label", "Ir a mi ubicación");
        b.innerHTML = `<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><circle cx="12" cy="12" r="4" fill="currentColor"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><circle cx="12" cy="12" r="7.5" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>`;
        L.DomEvent.disableClickPropagation(b);
        L.DomEvent.on(b, "click", () => opciones.alPedirUbicacion && opciones.alPedirUbicacion());
        return b;
      },
    });
    new Ubicacion().addTo(mapa);

    const sur = grilla.lats[0], norte = grilla.lats[grilla.lats.length - 1];
    const oeste = grilla.lons[0], este = grilla.lons[grilla.lons.length - 1];
    mapa.fitBounds([[sur, oeste], [norte, este]], { padding: [10, 10] });
    L.rectangle([[sur - dLat / 2, oeste - dLon / 2], [norte + dLat / 2, este + dLon / 2]], {
      color: "#ffffff", weight: 1.5, dashArray: "6 6", fill: false, interactive: false,
    }).addTo(mapa);

    mapa.on("click", (e) => {
      const c = celdaMasCercana(e.latlng.lat, e.latlng.lng);
      if (c) alClicVacio(e.latlng, c);
    });
    /* Al pasar el cursor se marca la celda exacta de 3×3 km (la superficie se ve suavizada). */
    let hover = null;
    mapa.on("mousemove", (e) => {
      const c = celdaMasCercana(e.latlng.lat, e.latlng.lng);
      if (!c) { capaHover.clearLayers(); hover = null; return; }
      if (!hover) { hover = L.rectangle(limitesCelda(c[0], c[1]), { color: "#ffffff", weight: 1.5, opacity: 0.9, fill: false, interactive: false }); capaHover.addLayer(hover); }
      else hover.setBounds(limitesCelda(c[0], c[1]));
    });
    mapa.on("mouseout", () => { capaHover.clearLayers(); hover = null; });

    const leyenda = document.getElementById("leyenda");
    leyenda.innerHTML = `<b>Riesgo de roya</b><div class="escala">${[1, 2, 3].map((n) => `<span><i style="background:${COLOR[n]}"></i>${NOMBRE[n]}</span>`).join("")}</div>` +
      `<small>Sin color: sin alerta · zona de 2 800 a 3 900 m</small>`;
  }

  /* Superficie suavizada: la matriz de niveles se dibuja como imagen pequeña (un píxel por celda),
     se agranda con interpolación y un leve desenfoque, y se pone sobre el mapa. Fila 0 = sur. */
  function imagenRiesgo(niveles) {
    const H = niveles.length, W = niveles[0].length, k = 10;
    const chica = document.createElement("canvas"); chica.width = W; chica.height = H;
    const cc = chica.getContext("2d"), img = cc.createImageData(W, H);
    niveles.forEach((fila, i) => fila.forEach((n, j) => {
      if (n < 0) return;
      const o = ((H - 1 - i) * W + j) * 4, c = RGBA[n];
      img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = c[3];
    }));
    cc.putImageData(img, 0, 0);
    const grande = document.createElement("canvas"); grande.width = W * k; grande.height = H * k;
    const g = grande.getContext("2d");
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
    g.filter = `blur(${k * 0.45}px)`;
    g.drawImage(chica, 0, 0, W * k, H * k);
    return grande.toDataURL();
  }

  function limitesGrilla() {
    const n = grilla.lats.length - 1, m = grilla.lons.length - 1;
    return [[grilla.lats[0] - dLat / 2, grilla.lons[0] - dLon / 2], [grilla.lats[n] + dLat / 2, grilla.lons[m] + dLon / 2]];
  }

  /* niveles: matriz [fila][col] con -1 fuera de la zona evaluada.
     Con nivelesGfs, modo comparación: global a la izquierda del divisor y 3 km a la derecha. */
  function pintarCeldas(niveles, nivelesGfs) {
    const poner = (capa, matriz, pane) => {
      capa.clearLayers();
      if (matriz) capa.addLayer(L.imageOverlay(imagenRiesgo(matriz), limitesGrilla(), { pane, opacity: 0.78, interactive: false, className: "superficie" }));
    };
    poner(capaCeldas, niveles, "celdas3km");
    poner(capaCeldasGfs, nivelesGfs, "celdasGfs");
    comparando = !!nivelesGfs;
    divisor.hidden = !comparando;
    recortar();
  }

  function crearDivisor() {
    divisor = L.DomUtil.create("div", "divisor", mapa.getContainer());
    divisor.hidden = true;
    divisor.innerHTML = `<span class="divisor-et izq">← Global 27 km</span><span class="divisor-et der">Modelo 3 km →</span>` +
      `<button type="button" class="divisor-asa" role="slider" aria-label="Mover la comparación entre el pronóstico global y 3 km" aria-valuemin="5" aria-valuemax="95" aria-valuenow="50">` +
      `<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M9 6l-6 6 6 6M15 6l6 6-6 6" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg></button>`;
    const asa = divisor.querySelector(".divisor-asa");
    L.DomEvent.disableClickPropagation(divisor);
    L.DomEvent.disableScrollPropagation(divisor);
    const mover = (clientX) => {
      const r = mapa.getContainer().getBoundingClientRect();
      posDivisor = Math.min(0.95, Math.max(0.05, (clientX - r.left) / r.width));
      recortar();
    };
    asa.addEventListener("pointerdown", (e) => {
      e.preventDefault(); asa.setPointerCapture(e.pointerId); mapa.dragging.disable();
      const mov = (ev) => mover(ev.clientX);
      const fin = () => { asa.removeEventListener("pointermove", mov); mapa.dragging.enable(); };
      asa.addEventListener("pointermove", mov);
      asa.addEventListener("pointerup", fin, { once: true });
      asa.addEventListener("pointercancel", fin, { once: true });
    });
    asa.addEventListener("keydown", (e) => {
      const paso = e.key === "ArrowLeft" ? -0.05 : e.key === "ArrowRight" ? 0.05 : 0;
      if (!paso) return;
      e.preventDefault();
      posDivisor = Math.min(0.95, Math.max(0.05, posDivisor + paso));
      recortar();
    });
  }

  function recortar() {
    const p3 = mapa.getPane("celdas3km"), pg = mapa.getPane("celdasGfs");
    if (!comparando) { p3.style.clip = pg.style.clip = ""; return; }
    const tam = mapa.getSize();
    const nw = mapa.containerPointToLayerPoint([0, 0]), se = mapa.containerPointToLayerPoint(tam);
    const x = nw.x + tam.x * posDivisor;
    pg.style.clip = `rect(${nw.y}px, ${x}px, ${se.y}px, ${nw.x}px)`;
    p3.style.clip = `rect(${nw.y}px, ${se.x}px, ${se.y}px, ${x}px)`;
    divisor.style.left = `${posDivisor * 100}%`;
    divisor.querySelector(".divisor-asa").setAttribute("aria-valuenow", Math.round(posDivisor * 100));
  }

  function pintarParcelas(lista, seleccionId, focoId) {
    capaParcelas.clearLayers();
    lista.forEach((p) => {
      const clases = ["marcador", "n" + p.nivel, p.id === seleccionId ? "sel" : "", p.id === focoId ? "foco" : ""].join(" ");
      const m = L.marker([p.lat, p.lon], {
        icon: L.divIcon({ className: "", html: `<div class="${clases}">${p.orden}</div>`, iconSize: [26, 26], iconAnchor: [13, 13] }),
        title: `${p.nombre} · ${NOMBRE[p.nivel]}`,
        zIndexOffset: p.id === seleccionId ? 1000 : 0,
      });
      m.on("click", (e) => { L.DomEvent.stopPropagation(e); alClicParcela(p.id); });
      capaParcelas.addLayer(m);
    });
  }

  function destacarCelda(celda) {
    capaSeleccion.clearLayers();
    if (!celda) return;
    L.rectangle(limitesCelda(celda[0], celda[1]), { color: "#ffffff", weight: 2.5, fill: false, interactive: false }).addTo(capaSeleccion);
  }

  /* fuentes: lista de {foco: {lat, lon}, cunas: [{rumbo}]}; rumbo = hacia dónde sopla el viento. */
  function mostrarFocos(fuentes, cfg) {
    capaFoco.clearLayers();
    fuentes.forEach(({ foco, cunas, objetivos }) => {
      // línea del reporte a cada parcela viento abajo: lo más legible a cualquier zoom
      (objetivos || []).forEach((o) => {
        L.polyline([[foco.lat, foco.lon], [o.lat, o.lon]], { color: "#ffffff", weight: 3, dashArray: "2 7", lineCap: "round", interactive: false }).addTo(capaFoco);
        L.polyline([[foco.lat, foco.lon], [o.lat, o.lon]], { color: "#5a1f0b", weight: 1.5, dashArray: "2 7", dashOffset: "0", interactive: false }).addTo(capaFoco);
      });
      const op = Math.max(0.05, Math.min(0.22, 1.6 / Math.max(cunas.length, 1)));
      cunas.forEach((c) => {
        const pts = [[foco.lat, foco.lon]];
        for (let a = -cfg.abanico_grados; a <= cfg.abanico_grados; a += 6) pts.push(destino(foco.lat, foco.lon, c.rumbo + a, cfg.alcance_km));
        L.polygon(pts, { stroke: false, fillColor: "#a13a17", fillOpacity: op, interactive: false }).addTo(capaFoco);
      });
      L.circle([foco.lat, foco.lon], { radius: cfg.alcance_km * 1000, color: "#ffffff", weight: 1, dashArray: "4 6", fill: false, interactive: false }).addTo(capaFoco);
      // contorno blanco del sector que alcanza el viento, para que se vea sobre las celdas naranjas
      if (cunas.length) {
        const ref = cunas[0].rumbo;
        const rel = cunas.map((c) => ((c.rumbo - ref + 540) % 360) - 180);
        const a0 = ref + Math.min(...rel) - cfg.abanico_grados, a1 = ref + Math.max(...rel) + cfg.abanico_grados;
        if (a1 - a0 < 300) {
          const pts = [[foco.lat, foco.lon]];
          for (let a = a0; a <= a1 + 0.1; a += 4) pts.push(destino(foco.lat, foco.lon, a, cfg.alcance_km));
          L.polygon(pts, { color: "#ffffff", weight: 2, dashArray: "6 4", fill: false, interactive: false }).addTo(capaFoco);
        }
      }
    });
  }

  /* Reportes de roya vista en campo: rombo oscuro con "!" (distinto de los círculos de parcela). */
  function pintarReportes(reportes, alClic) {
    capaReportes.clearLayers();
    reportes.forEach((r) => {
      const m = L.marker([r.lat, r.lon], {
        // si es el reporte de una parcela, el rombo va arriba a la derecha para no tapar su número
        icon: L.divIcon({ className: "", html: `<div class="reporte"><span>!</span></div>`, iconSize: [24, 24], iconAnchor: r.parcela ? [-2, 26] : [12, 12] }),
        title: "Roya reportada", zIndexOffset: 500,
      });
      m.on("click", (e) => { L.DomEvent.stopPropagation(e); alClic(r, e.latlng); });
      capaReportes.addLayer(m);
    });
  }

  function marcarUbicacion(lat, lon, precisionM) {
    capaUbicacion.clearLayers();
    if (precisionM) L.circle([lat, lon], { radius: precisionM, color: "#2b6cb0", weight: 1, fillOpacity: 0.08, interactive: false }).addTo(capaUbicacion);
    L.circleMarker([lat, lon], { radius: 7, color: "#ffffff", weight: 2.5, fillColor: "#2b6cb0", fillOpacity: 1, interactive: false }).addTo(capaUbicacion);
    mapa.setView([lat, lon], Math.max(mapa.getZoom(), 11));
  }

  function centrar(lat, lon) { mapa.panTo([lat, lon]); }

  function popup(latlng, html) { return L.popup().setLatLng(latlng).setContent(html).openOn(mapa); }
  function cerrarPopup() { mapa.closePopup(); }

  window.Mapa = { iniciar, pintarCeldas, pintarParcelas, pintarReportes, destacarCelda, mostrarFocos, marcarUbicacion,
                  celdaMasCercana: (lat, lon) => celdaMasCercana(lat, lon), centrar, popup, cerrarPopup, distanciaYRumbo, NOMBRE };
})();
