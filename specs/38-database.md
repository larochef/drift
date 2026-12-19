# 38 — The database

**Status:** done
**Depends on:** 00 (the storage layer and its standing constraints)

Everything drift stores is in one SQLite file, `~/.local/share/drift/drift.db`,
but the media and the weights, which stay files. Until 2026-12-19 an entity was
a JSON file and a generation a JSON sidecar beside its outputs: opening a
project read every generation ever made to find its own.

## What it does

- One file, opened at start, its schema brought up to date by **Flyway**. No
  server, nothing to install. Only its owner can read it (mode 600, what SQLite
  writes beside it included): the sites' tokens are in it.
- What is asked often is a query on an index: the days of the gallery, a
  project's generations, the newest of them for its cover, what was made from an
  entry, the entry a file belongs to, the days a filter keeps (12).
- **Before its schema changes** the database is copied to
  `backups/drift-<time>-v<version>.db` beside it, with `VACUUM INTO`. Never
  pruned.
- **The files of before are imported once**, by the second version of the
  schema, on the first start: the entities of the configuration folder and the
  sidecars of the outputs. They are read and left as they are.
  - The import does not fail on a file. One that is not JSON, not UTF-8, has no
    id, or has an id already taken is kept in the table `unimported_file`, its
    content and the reason, and counted in the log.
  - A record that is JSON but that this build cannot decode is imported as it
    is, and left out of the lists with a warning, as ever.
  - A folder that cannot be listed does stop the start: an empty gallery must
    not pass for an import. Nothing is kept then, and the next start tries
    again.
- `--check-import` (`./mill backend.run --check-import`, or the same argument to
  the packaged launcher) imports into a temporary database, deletes it, and says
  how many records of each kind it took, how many files it set aside and how
  many records it cannot read: numbers and field names, so that the answer can
  be shown to anyone.
- `settings/sessions.json` (07) stays a file of the configuration folder: it is
  written by hand, drift only reads it.

## Shape

- `backend/resources/db/migration/V<n>__<name>.sql`, applied in order. **V1** is
  the schema, **V2** the import (`storage/LegacyFiles`, a migration in Scala).
- `storage/Database`: one connection behind a lock, `transaction(work)`; a
  transaction inside another is part of it. `Session.query` / `update` take SQL
  and `?` parameters; `Row` reads by column name. The SQL function `fold` is
  Scala's lower case, which SQLite has for ASCII only.
- A table holds an `id` and a `record`, the JSON of the entity's codec. What is
  searched or sorted by is a **generated column** read from the record, so the
  two cannot disagree. One table a type: `architecture`, `model`,
  `run_configuration`, `runtime`, `lora`, `upscaler`, `prompt_template`,
  `auth_token`, `paused_job`, `conversation`, and `setting`, a row a document.
- `project` and `prompt_version`: a project's record has no versions, they are
  rows of their own, so one more version writes one row. `StorageService` reads
  and writes a `Project` whole all the same (`ProjectCollection`).
- `generation`: the record, and the `day` it is filed under — the folder its
  files are in, which for a derived entry is its source's. Its project, version
  and parent are no foreign keys: each can be deleted and leave it. `output` has
  a row per file made, kept by triggers.
- `storage/StorageService` is the entities' (`Collections`), and
  `outputs/GenerationRecords` the gallery's.
- **A stored record says every field** (`storedRecord`, the codec setting of
  every stored type): an empty list and an absent value are written, and a
  record lacking a field does not decode — it is skipped with a warning. The
  entity types carry no default values, so a field added to one does not compile
  until every place that builds a record says it, and does not load until a
  migration adds it to the stored ones. Two limits: an optional field may still
  be left out (the JSON library reads it as absent), and the requests a record
  embeds — a prompt version's generation parameters, a paused job's request —
  keep their defaults, an absent field there meaning "whatever runs it decides".
- A record that may not exist yet starts from a named value, not from a
  constructor without arguments: `LoraSampling.none`,
  `AssistantAppends.standard`, `Conversation.empty`, `RuntimeSelection.none`,
  `AuthTokenSelection.none`.

## Changing a stored field

A new `V<n>__<name>.sql`, never a codec that reads two shapes, and never an edit
of a migration that was shipped: Flyway refuses a database whose migrations
changed. SQLite's JSON functions do most of it:

```sql
UPDATE lora SET record = json_set(record, '$.favourite', json('false'));
UPDATE generation SET record = json_remove(record, '$.old_field');
```

A built-in entity needs none: seeding rewrites those from the reference data.
What SQL cannot say is a migration in Scala, as V2 is.

## Tested

`backend.test`, on databases and files made for the tests: who can read the
file, the copy before a change, nested transactions, versions in order and
written one by one (`DatabaseTests`); the import, what it sets aside, that no
file changes, and that the check says nothing of what the files hold
(`LegacyFilesTests`); the gallery's filters and lookups
(`GenerationRecordsTests`).

## Notes

- Flyway migrates, then the built-ins are seeded, then records are decoded.
  Seeding reads `builtIn` from the JSON, not through the codec (01).
- V2 names the tables and JSON fields itself rather than through the code of
  today: the code changes, what it reads does not.
- A database written by a **newer** drift opens in an older one: Flyway ignores
  versions it does not know. Records it cannot decode are skipped.
- An older drift, from before the database, started again reads its files, which
  are as they were at the import: what was made since is not in them, and what
  it then makes is not imported later.
