/* Roya 3K · página del proyecto: dibuja la comparación 27 km vs 3 km con la data real del caso de marzo de 2024
   (relieve del DEM de fondo y celdas de riesgo encima) y avisa si esta copia usa todavía el modelo provisional. */
(function () {
  const COLOR = { 0: "rgba(255,255,255,0.13)", 1: "#f29d4b", 2: "#d9622b", 3: "#a13a17" };

  function relieve(g, dem, K) {
    const H = dem.length, W = dem[0].length;
    let min = Infinity, max = -Infinity;
    dem.forEach((f) => f.forEach((v) => { if (v < min) min = v; if (v > max) max = v; }));
    for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
      // Sombreado simple: altura + pendiente hacia el noroeste, en verdes oscuros.
      const v = (dem[i][j] - min) / (max - min);
      const vec = dem[Math.min(H - 1, i + 1)][Math.max(0, j - 1)];
      const s = Math.max(-1, Math.min(1, (dem[i][j] - vec) / 400));
      const l = 12 + v * 22 + s * 7;
      g.fillStyle = `hsl(150, 12%, ${l}%)`;
      g.fillRect(j * K, (H - 1 - i) * K, K, K);
    }
  }

  function dibujar(id, niveles, dem, separar) {
    const c = document.getElementById(id);
    const H = niveles.length, W = niveles[0].length, K = 5;
    c.width = W * K; c.height = H * K;
    const g = c.getContext("2d");
    relieve(g, dem, K);
    let alerta = 0, total = 0;
    niveles.forEach((fila, i) => fila.forEach((n, j) => {
      if (n < 0) return;
      total++; if (n >= 1) alerta++;
      g.fillStyle = COLOR[n];
      const lado = separar ? K - 1 : K;
      g.fillRect(j * K, (H - 1 - i) * K, lado, lado);
    }));
    return total ? Math.round((100 * alerta) / total) : 0;
  }

  const d = window.DATOS_DEMO;
  if (d) {
    const dem = d.grilla.dem;
    const pg = dibujar("fig-gfs", d.celdas.nivel_gfs["72"], dem, false);
    const p3 = dibujar("fig-3km", d.celdas.nivel_3km["72"], dem, true);
    document.getElementById("fig-gfs-dato").textContent = `${pg} % de la zona con riesgo`;
    document.getElementById("fig-3km-dato").textContent = `${p3} % de la zona con riesgo`;
  } else {
    document.querySelector(".comparacion").hidden = true;
  }

  /* Con servidor: si el modelo final aún no está conectado, decirlo aquí también. */
  if (location.protocol.startsWith("http")) {
    fetch("/api/estado", { cache: "no-store" }).then((r) => r.json()).then((e) => {
      if (!e.modelo_provisional) return;
      const n = document.getElementById("nota-modelo");
      n.textContent = "Esta copia todavía usa el modelo provisional (GFS interpolado y corregido por altura). El caso real de marzo de 2024 usa la referencia WRF.";
      n.hidden = false;
    }).catch(() => {});
  }
})();
