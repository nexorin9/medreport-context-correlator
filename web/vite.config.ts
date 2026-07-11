import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// T14 SPA configuration. The dev server proxies API calls to the local
// FastAPI instance (uvicorn on :8000 by default). Production builds can
// override VITE_API_BASE via a runtime env file or the hosting layer.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    host: "0.0.0.0",
    strictPort: false,
    proxy: {
      // Forward all /api/* and root-level FastAPI endpoints to the
      // Python backend. Health, ready, metrics, search, diff, bundle,
      // audit, evidence endpoints are all hit through this proxy.
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
      "/health": "http://127.0.0.1:8000",
      "/ready": "http://127.0.0.1:8000",
      "/metrics": "http://127.0.0.1:8000",
      "/search": "http://127.0.0.1:8000",
      "/diff": "http://127.0.0.1:8000",
      "/bundle": "http://127.0.0.1:8000",
      "/audit": "http://127.0.0.1:8000",
      "/evidence": "http://127.0.0.1:8000",
      "/docs": "http://127.0.0.1:8000",
      "/openapi.json": "http://127.0.0.1:8000",
    },
  },
  build: {
    outDir: "dist",
    sourcemap: true,
    target: "es2020",
  },
});