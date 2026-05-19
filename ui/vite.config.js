import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const API_PROXY = process.env.VITE_API_PROXY || "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/search":   { target: API_PROXY, changeOrigin: true },
      "/model":    { target: API_PROXY, changeOrigin: true },
      "/features": { target: API_PROXY, changeOrigin: true },
      "/align":    { target: API_PROXY, changeOrigin: true },
      "/feedback": { target: API_PROXY, changeOrigin: true },
      "/health":   { target: API_PROXY, changeOrigin: true },
    },
  },
});