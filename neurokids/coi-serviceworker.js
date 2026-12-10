// The tool moved to https://freemanwd.github.io/NeuroKids/. This replaces the old service worker
// so browsers that visited the old address stop using it.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.registration.unregister()));
