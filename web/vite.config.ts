import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { fileURLToPath } from 'node:url'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { fs: { allow: ['..'] } }, // demo data imports the golden fixture from ../golden
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
})
