/* Roya 3K · mapa (Leaflet): celdas de 3 km, comparación con GFS, parcelas y abanico de viento. */
(function () {
  const COLOR = { 1: "#f29d4b", 2: "#d9622b", 3: "#a13a17" };
  const NOMBRE = ["Sin alerta", "Bajo", "Medio", "Alto"];
  const R_TIERRA = 6371;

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

    capaCeldas = L.layerGroup().addTo(mapa);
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

    const leyenda = document.getElementById("leyenda");
    leyenda.innerHTML = [1, 2, 3].map((n) => `<span class="item"><span class="muestra" style="background:${COLOR[n]}"></span>${NOMBRE[n]}</span>`).join("") +
      `<span class="item"><span class="muestra" style="border:1.5px solid #fff;background:rgba(255,255,255,.15)"></span>Sin alerta</span>` +
      `<span class="item" style="color:#5c6660">Celdas de 3×3 km, 2 800–3 900 m</span>`;
  }

  /* niveles: matriz [fila][col] con -1 fuera de la zona evaluada. */
  function pintarCeldas(niveles) {
    capaCeldas.clearLayers();
    niveles.forEach((fila, i) => fila.forEach((n, j) => {
      if (n < 0) return;
      const r = L.rectangle(limitesCelda(i, j), n === 0
        ? { color: "#ffffff", weight: 0.4, opacity: 0.55, fillOpacity: 0.04, fillColor: "#ffffff" }
        : { color: COLOR[n], weight: 0.4, opacity: 0.9, fillColor: COLOR[n], fillOpacity: 0.55 });
      r.on("click", (e) => { L.DomEvent.stopPropagation(e); alClicVacio(e.latlng, [i, j]); });
      capaCeldas.addLayer(r);
    }));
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
    fuentes.forEach(({ foco, cunas }) => {
      const op = Math.max(0.05, Math.min(0.22, 1.6 / Math.max(cunas.length, 1)));
      cunas.forEach((c) => {
        const pts = [[foco.lat, foco.lon]];
        for (let a = -cfg.abanico_grados; a <= cfg.abanico_grados; a += 6) pts.push(destino(foco.lat, foco.lon, c.rumbo + a, cfg.alcance_km));
        L.polygon(pts, { stroke: false, fillColor: "#a13a17", fillOpacity: op, interactive: false }).addTo(capaFoco);
      });
      L.circle([foco.lat, foco.lon], { radius: cfg.alcance_km * 1000, color: "#ffffff", weight: 1, dashArray: "4 6", fill: false, interactive: false }).addTo(capaFoco);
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
