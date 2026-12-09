/* Roya 3K · trabajador de servicio: la app se abre sin señal en el campo.
   - Archivos de la app: primero la red; sin red, la copia guardada al instalar o en la última visita.
   - Pronóstico y datos compartidos (GET /api/...): primero la red; sin red, la última respuesta guardada,
     marcada con la cabecera X-Roya-Guardado para que la app avise que es un pronóstico guardado.
   - Lo que se envía (POST, PUT, DELETE) y el mapa base no se guardan. */
const VERSION = "roya3k-v2";
const APP = [
  "./", "index.html", "alerta.html", "estilos.css", "app.js", "mapa.js", "datos_ejemplo.js", "manifest.webmanifest",
  "acerca.css", "acerca.js",
  "vendor/leaflet.js", "vendor/leaflet.css", "vendor/chart.umd.min.js", "datos_demo.js",
  "vendor/fuentes/inter-latin.woff2", "icono.svg", "img/app-escritorio.jpg", "img/app-movil.jpg", "img/fondo-satelital.jpg",
];
const API_GUARDADA = ["/api/pronostico", "/api/compartido", "/api/estado"];

self.addEventListener("install", (e) => {
  // Cada archivo por separado: si falta uno (por ejemplo, otro nombre de librería), no se cae todo.
  e.waitUntil(caches.open(VERSION).then((c) => Promise.all(APP.map((u) => c.add(u).catch(() => null)))).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== VERSION).map((k) => caches.delete(k)))).then(() => self.clients.claim()));
});

/* Siempre primero la red (así nunca se ve una versión vieja con conexión); sin red, la copia guardada.
   En el pronóstico y los datos compartidos, la copia se marca para que la app avise. */
async function redPrimero(req, marcar) {
  const cache = await caches.open(VERSION);
  const clave = req.url.split("?")[0];
  try {
    const r = await fetch(req);
    if (r.ok) { cache.put(clave, r.clone()); return r; }
    if (marcar && r.status >= 500 && await cache.match(clave)) throw new Error(r.status);   // servidor caído: usar la copia
    return r;
  } catch (err) {
    const g = await cache.match(clave);
    if (!g) throw err;
    if (!marcar) return g;
    const h = new Headers(g.headers); h.set("X-Roya-Guardado", "1");
    return new Response(await g.blob(), { status: 200, headers: h });
  }
}

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== location.origin) return;            // mapa base y otros sitios: sin guardar
  if (API_GUARDADA.includes(url.pathname)) { e.respondWith(redPrimero(req, true)); return; }
  if (url.pathname.startsWith("/api/")) return;          // /api/celda y otros: solo con red
  e.respondWith(redPrimero(req, false));
});
