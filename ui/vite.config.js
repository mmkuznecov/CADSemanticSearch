import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    allowedHosts: ["mikhail.deployka.ru", "potatohd.tplinkdns.com"],
    proxy: {
      "/search": "http://localhost:8000",
      "/model": "http://localhost:8000",
      "/health": "http://localhost:8000",
    },
  },
});