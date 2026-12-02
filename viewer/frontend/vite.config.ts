import { defineConfig } from "vitest/config";

export default defineConfig({
  server: {
    port: 5173,
    // Lets the ONNX backend work without cross-origin isolation headers;
    // we pin numThreads = 1 so multi-threaded WASM is never requested.
    //
    // The frontend asks for /api/... on its own origin and this forwards it to the
    // FastAPI backend. The backend's port therefore appears exactly once, here, and
    // same-origin requests mean no CORS. Ports 8000 and 8001 are commonly taken by
    // editor SSH forwards, hence 8002.
    proxy: {
      "/api": {
        target: process.env.VITE_BACKEND_PORT
          ? `http://127.0.0.1:${process.env.VITE_BACKEND_PORT}`
          : "http://127.0.0.1:8002",
        changeOrigin: true,
      },
    },
  },
  test: {
    globals: true,
    environment: "node",
    include: ["test/**/*.test.ts"],
  },
});
