import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Proxy API/model/feature endpoints to the FastAPI dev server so the UI
// can use plain relative URLs and CORS stays simple. Override the
// backend URL with VITE_API_PROXY=http://...:8000 npm run dev.
const API_PROXY = process.env.VITE_API_PROXY || "http://localhost:8000";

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
