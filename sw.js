/**
 * Service Worker for offline classroom resilience (caches embeddings, WordNet, and app shell).
 */

const CACHE_NAME = "english-hidden-word-v2.0.0";
const CORE_ASSETS = [
  "./",
  "./index.html",
  "./css/styles.css",
  "./manifest.json",
  "./js/app.js",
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
  "./data/vectors.bin",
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

  // Cache-first for heavy binary data assets, network-first for HTML/JS/CSS updates
  const isHeavyData = url.pathname.includes("/data/");
  if (isHeavyData) {
    event.respondWith(
      caches.match(event.request).then(
        (cached) =>
          cached ||
          fetch(event.request).then((res) => {
            if (res.ok) {
              const copy = res.clone();
              caches.open(CACHE_NAME).then((c) => c.put(event.request, copy));
            }
            return res;
          })
      )
    );
    return;
  }

  event.respondWith(
    fetch(event.request)
      .then((res) => {
        if (res.ok) {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(event.request, copy));
        }
        return res;
      })
      .catch(() => caches.match(event.request))
  );
});
