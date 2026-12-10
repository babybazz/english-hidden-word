/**
 * Service Worker for offline classroom resilience (caches v3.0 3-axis embeddings, WordNet graph, and app shell).
 */

const CACHE_NAME = "english-hidden-word-v4.0.0";
const CORE_ASSETS = [
  "./",
  "./index.html",
  "./css/styles.css",
  "./manifest.json",
  "./js/app.js",
  "./js/multiplayer.js",
  "./js/online-ui.js",
  "./js/similarity-engine.js",
  "./js/game-rules.js",
  "./js/ai-opponent.js",
  "./js/studio.js",
  "./js/sound-fx.js",
  "./js/speech-tts.js",
  "./js/qr-svg.js",
  "./js/radar-map.js",
  "./data/packs.json",
  "./data/vocab.json",
  "./data/vec_semantic.bin",
  "./data/vec_context.bin",
  "./data/pos.bin",
  "./data/wordnet.json",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(CORE_ASSETS)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) return;

  // Cache-first for large immutable binary/data assets; network-first with cache fallback for HTML/JS/CSS
  const isDataAsset = url.pathname.includes("/data/");
  if (isDataAsset) {
    event.respondWith(
      caches.match(event.request).then(
        (cached) =>
          cached ||
          fetch(event.request).then((resp) => {
            if (resp.ok) {
              const copy = resp.clone();
              caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy));
            }
            return resp;
          })
      )
    );
    return;
  }

  event.respondWith(
    fetch(event.request)
      .then((resp) => {
        if (resp.ok) {
          const copy = resp.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy));
        }
        return resp;
      })
      .catch(() => caches.match(event.request))
  );
});
