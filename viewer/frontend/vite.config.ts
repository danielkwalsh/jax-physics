import { defineConfig } from "vitest/config";

export default defineConfig({
  server: {
    port: 5173,
    // Lets the ONNX backend work without cross-origin isolation headers;
    // we pin numThreads = 1 so multi-threaded WASM is never requested.
  },
  test: {
    globals: true,
    environment: "node",
    include: ["test/**/*.test.ts"],
  },
});
