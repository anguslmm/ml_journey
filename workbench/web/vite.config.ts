import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the Python server runs on 8765; `workbench serve` serves the built app itself.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8765" } },
});
