/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath } from "node:url";
// @ts-expect-error a plain script without types
import { licences } from "./licences.mjs";

const repoRoot = fileURLToPath(new URL("..", import.meta.url));
// Keep in sync with DEFAULT_PORT in crates/model/src/protocol.rs. Override with
// TOBOR_BACKEND (e.g. the mock server: TOBOR_BACKEND=http://127.0.0.1:7727).
const backend = process.env.TOBOR_BACKEND ?? "http://127.0.0.1:7717";

export default defineConfig({
  plugins: [react(), licences()],
  server: {
    port: 7718,
    strictPort: true,
    // Presets live in ../presets and are bundled with import.meta.glob.
    fs: { allow: [repoRoot] },
    proxy: {
      "/api": { target: backend, changeOrigin: true },
      "/ws": { target: backend, ws: true, changeOrigin: true },
    },
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
