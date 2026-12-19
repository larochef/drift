# Files and folders

Your images, videos and models are plain files. Everything else drift knows is
in one database file.

## Database — `~/.local/share/drift/drift.db`

A SQLite file: projects and their prompt versions, conversations, what each
generation was made with, run configurations, models, runtimes, LoRAs,
upscalers, prompt templates, settings, and your HuggingFace and Civitai tokens.
Only your user can read it.

**Back it up with your images.** The images alone do not say which project they
belong to or how they were made. Stop drift and copy
`~/.local/share/drift/`, or copy the database while drift runs with
`sqlite3 drift.db "VACUUM INTO 'copy.db'"`. A plain copy of `drift.db` while
drift runs can miss the latest changes.

When a new drift changes how it stores things, it first copies the database into
`~/.local/share/drift/backups/`. Those copies are never deleted on your behalf.

### Coming from a drift without a database

Older versions kept one JSON file per entity in `~/.config/drift/` and one
beside each image. The first start imports them all. The files are only read:
they stay where they are, and drift no longer uses them.

To see beforehand what would be imported, without starting or changing anything:

```
./mill backend.run --check-import
```

It prints numbers only, nothing of what your files hold. A file that cannot be
imported is kept whole in the table `unimported_file` of the database, with the
reason, and counted in the log.

Going back to an older drift works, but it only sees what existed at the import.

## Configuration — `~/.config/drift/`

Only what you write by hand: `settings/sessions.json`, the launch limits (see
[models](models.md)). Anything else there was left by an older drift.

## Cache — `~/.cache/drift/`

Large, re-downloadable things:

| Folder | Holds |
|--------|-------|
| `models/<family>/` | Model weights by architecture family; `converted/` under it for models drift converted. |
| `modelscope/<owner>/<name>/` | Files downloaded from ModelScope, by repository. |
| `loras/<architecture>/<sfw|nsfw>/<id>/` | LoRA files, one folder per LoRA. |
| `upscale/` | RealESRGAN weights. |
| `runtimes/` | sd-cpp and llama.cpp releases, and the ROCm (TheRock) builds they pair with. |
| `logs/` | One log per session and per post-processing or conversion job. |
| `previews/` | Screen-sized copies of your images, so the gallery does not decode a 150 MB file to show you a thumbnail. Deleting them costs nothing; they are made again on demand. |
| `assistant-uploads/` | Images you sent to the assistant from your disk. |

Models downloaded from HuggingFace also use the standard
`~/.cache/huggingface/hub/` layout, so other tools can share them.

## Outputs — `~/.local/share/drift/outputs/`

- `<date>/` — every image or video generated that day, and the images it was
  given. Derived results (upscales, redraws) sit beside their source.
- `scratch/` — free-play results, cleared on restart unless kept.

Delete a generation from the gallery rather than from this folder: a file
removed by hand leaves its entry behind.

## Moving things

Every root is resolved once at startup and logged, from the first variable set:

| Root | drift's variable | Convention | Default |
|------|------------------|------------|---------|
| configuration | `DRIFT_CONFIG_DIR` | `$XDG_CONFIG_HOME/drift` | `~/.config/drift` |
| cache (models, loras, upscalers, logs, uploads) | `DRIFT_CACHE_ROOT` | `$XDG_CACHE_HOME/drift` | `~/.cache/drift` |
| runtimes | `DRIFT_RUNTIMES_ROOT` | under the cache root | `~/.cache/drift/runtimes` |
| outputs | `DRIFT_OUTPUTS_ROOT` | `$XDG_DATA_HOME/drift/outputs` | `~/.local/share/drift/outputs` |
| database | `DRIFT_DATABASE` | `$XDG_DATA_HOME/drift/drift.db` | `~/.local/share/drift/drift.db` |
| HuggingFace hub | | `HF_HUB_CACHE`, else `$HF_HOME/hub` | `~/.cache/huggingface/hub` |

`DRIFT_APP_NAME` (default `drift`) is the folder name under each convention
root: `DRIFT_APP_NAME=drift-test` gives a second instance its own
configuration, cache, outputs and database with one variable. So a systemd user unit, a
container run with your user id, or a test on scratch copies all relocate
drift with the variables they already set; the other `DRIFT_*` variables pin
one root at a time.

The database follows the outputs: with `DRIFT_OUTPUTS_ROOT=/data/images` and no
`DRIFT_DATABASE`, it is `/data/images.db`. With only `DRIFT_CONFIG_DIR` set, it
is `drift.db` in that folder. So a trial on a copy never writes to your real
database. In a container, keep the folder of the database on a volume: it is
beside the outputs, not in them.

`GITHUB_TOKEN`, if set, raises the rate limit when drift lists runtime releases.
