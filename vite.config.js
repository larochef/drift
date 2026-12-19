import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'
import { compression } from 'vite-plugin-compression2'

// The linked Scala.js: mill names its folder, the dev server reads the fast one.
const scalajsDir = process.env.SCALAJS_DIR
  || fileURLToPath(new URL('./out/frontend/fastLinkJS.dest', import.meta.url))

export default defineConfig({
  root: 'frontend',
  publicDir: process.env.VITE_PUBLIC_DIR || 'public',
  build: {
    outDir: process.env.VITE_OUT_DIR || 'dist',
    emptyOutDir: true,
  },
  plugins: [
    // The only encoding the backend serves.
    compression({ algorithms: ['gzip'] }),
  ],
  server: {
    port: 5173,
    // `ws: true` is not optional: without it Vite registers no upgrade
    // handler for this proxy, the status socket never connects behind the dev
    // server, and every live update in the app is silently dead — a runtime
    // install sits at the state its POST answered with until the page is
    // reloaded.
    proxy: { '/api': { target: 'http://localhost:4321', ws: true } },
  },
  resolve: {
    alias: [
      {
        find: /^scalajs:(.*)$/,
        replacement: `${scalajsDir}/$1`
      }
    ]
  }
})
