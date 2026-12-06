import { svelte } from "@sveltejs/vite-plugin-svelte";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

export default defineConfig({
  // GitHub Pages serves the site from /<repo>/; the deploy workflow sets BASE_PATH.
  base: process.env.BASE_PATH ?? "/",
  plugins: [tailwindcss(), svelte()],
  worker: { format: "es" },
  // Cytoscape is most of the bundle (~180 kB gzipped), small next to the Python runtime.
  build: { chunkSizeWarningLimit: 800 },
});
