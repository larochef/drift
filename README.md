# drift

drift runs image and video diffusion models on your own machine and keeps the
work organised: projects with prompt versions, a gallery with every recipe,
tiled post-processing, and a local prompt assistant. It wraps
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) and
[llama.cpp](https://github.com/ggml-org/llama.cpp), installs them for your GPU
(ROCm, Vulkan or CPU), fetches the weights, and serves a browser UI.

The user guide is in [`docs/`](docs/README.md); start with
[getting started](docs/getting-started.md). The features are described one per
file in [`specs/`](specs/README.md).

## Prerequisites

- A JDK, 25 or later (Ox runs on virtual threads)
- [Mill](https://mill-build.org) — the version is pinned in `.mill-version`; the
  `./mill` wrapper fetches it
- Node.js (20.19 or later, or 22.12 or later) and npm, for the frontend build
- [FFmpeg](https://ffmpeg.org), on the `PATH`, for videos: it makes the still
  drift shows for a video, whichever engine made it, and encodes the frames of
  the drift runner's video models (MiniMax H3, Wan 2.2, LTX 2.5) into the webm
  drift saves. Images don't need it. Without it a video has no thumbnail, a
  video job on the runner fails with a message saying so, and the Machine box
  says it is not installed

## Quick start

```sh
./mill backend.run
```

This compiles the backend, builds the frontend and serves everything on
`http://localhost:4321`. The port is fixed, so only one drift runs at a time.

The page is bundled by Vite in a cached mill task, again only when the frontend,
its styles, `package.json` or `vite.config.js` changed. mill installs the npm
packages in its own folder, under `out/`.

## Frontend development

For a faster loop, install the npm packages once with `npm install` (again when
`package.json` changes), run the backend as above and, in two other terminals:

```sh
./mill -w frontend.fastLinkJS   # recompile Scala.js on change
npm run dev                     # Vite dev server with live reload
```

Vite serves the frontend on `http://localhost:5173` and proxies `/api` to the
backend on 4321, the status WebSocket included (`ws: true` — without it the app
loads but nothing updates by itself). The Scala.js output is resolved through the `scalajs:` alias in
`vite.config.js`.

## Building a distribution

```sh
./mill backend.universalStage
```

Runs the full Scala.js linker and produces a self-contained distribution under
`out/backend/universalStage.dest/`.

## Releases

Every push to `main` that compiles and passes the tests is published as a
[release](https://github.com/larochef/drift/releases), numbered
`v<major.minor of backend.packageVersion in build.mill>.<number of commits>`
(e.g. `v0.1.48`). Raise `packageVersion` to mark a bigger step.

Each release has `drift-<version>-x86_64-linux.tar.gz`, that distribution with
the runner's kernels built for gfx1151 on ROCm 10.1.0, and `SHA256SUMS`. To run
it, unpack it and start `bin/backend`; it needs Java 25 or later on the `PATH`
or in `JAVA_HOME`, and FFmpeg for videos.

## Project structure

```
backend/     JVM server: tapir routes, sd-server/llama-server supervision,
             downloads, post-processing, conversion; reference seed data
             under backend/resources/reference/
frontend/    Scala.js SPA (Laminar): pages, components, services
shared/      Entities, JSON codecs and tapir endpoint definitions, cross-
             compiled for JVM and JS
docs/        User guide
specs/       One file per feature, describing it as built
bugs/        Bug tracker
build.mill   Mill build definition
```

## Stack

- **Scala 3**, built with **Mill**
- **Tapir** — HTTP API definitions shared between frontend and backend
- **jsoniter-scala** — JSON codecs, on the wire and on disk
- **Netty** (tapir's synchronous server) with **Ox** for structured concurrency
- **Laminar** and **frontroute** — the Scala.js frontend
- **Vite** — frontend dev server and bundler
- **commonmark** and **jsoup** — rendering model cards from the browsers

## Models and your responsibility

drift doesn't own, make or distribute any model. It downloads weights on your
behalf from the places you point it to (HuggingFace, ModelScope, Civitai) or
reads the files you already have. Each model comes with its own licence and
terms of use, set by its authors. Before downloading or using a model, make sure
you comply with its licence and use it only in the ways its terms allow; that
responsibility is yours, and so is what you generate with it.

## Licence

Copyright 2026 François Laroche. drift's own code is licensed under the
[Apache License, Version 2.0](LICENSE). That licence covers drift only, not the
models it runs or the tools it installs (stable-diffusion.cpp, llama.cpp,
FFmpeg), which keep their own.
