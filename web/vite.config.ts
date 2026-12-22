import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { fileURLToPath } from 'node:url'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  // demo data imports the golden fixture from ../golden; /api goes to `wrangler dev` in api/ (screens fall back to demo data if it is not running)
  server: { fs: { allow: ['..'] }, proxy: { '/api': 'http://localhost:8787' } },
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
})
