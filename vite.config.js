import { defineConfig } from 'vite'
import { compression } from 'vite-plugin-compression2'

// Launched by mill (`frontend.fastBundle`, `frontend.fullBundle`), which names
// the output folder and that of the linked Scala.js.
export default defineConfig({
  root: 'frontend',
  build: {
    emptyOutDir: true,
  },
  plugins: [
    // The only encoding the backend serves.
    compression({ algorithms: ['gzip'] }),
  ],
  resolve: {
    alias: [
      {
        find: /^scalajs:(.*)$/,
        replacement: `${process.env.SCALAJS_DIR}/$1`
      }
    ]
  }
})
