-- Everything drift stores but the media and the weights, which stay files
-- (specs/38). A record is the JSON its codec reads and writes; the generated
-- columns beside it are what is searched and sorted by, read from it, so that
-- the two cannot disagree.

CREATE TABLE architecture (id TEXT NOT NULL PRIMARY KEY, record TEXT NOT NULL);
CREATE TABLE model (id TEXT NOT NULL PRIMARY KEY, record TEXT NOT NULL);
CREATE TABLE run_configuration (id TEXT NOT NULL PRIMARY KEY, record TEXT NOT NULL);
CREATE TABLE runtime (id TEXT NOT NULL PRIMARY KEY, record TEXT NOT NULL);
CREATE TABLE lora (id TEXT NOT NULL PRIMARY KEY, record TEXT NOT NULL);
CREATE TABLE upscaler (id TEXT NOT NULL PRIMARY KEY, record TEXT NOT NULL);
CREATE TABLE prompt_template (id TEXT NOT NULL PRIMARY KEY, record TEXT NOT NULL);
CREATE TABLE auth_token (id TEXT NOT NULL PRIMARY KEY, record TEXT NOT NULL);
CREATE TABLE paused_job (id TEXT NOT NULL PRIMARY KEY, record TEXT NOT NULL);

-- One settings document a row, by its name.
CREATE TABLE setting (id TEXT NOT NULL PRIMARY KEY, record TEXT NOT NULL);

-- A project, its record's `versions` left empty: they are the rows below.
CREATE TABLE project (
  id TEXT NOT NULL PRIMARY KEY,
  record TEXT NOT NULL,
  nsfw INTEGER GENERATED ALWAYS AS (coalesce(json_extract(record, '$.nsfw'), 0)) STORED
);

CREATE TABLE prompt_version (
  project_id TEXT NOT NULL REFERENCES project (id) ON DELETE CASCADE,
  id TEXT NOT NULL,
  record TEXT NOT NULL,
  number INTEGER GENERATED ALWAYS AS (json_extract(record, '$.number')) STORED,
  PRIMARY KEY (project_id, id)
);

-- A project's conversation with the assistant, by the project's id.
CREATE TABLE conversation (id TEXT NOT NULL PRIMARY KEY, record TEXT NOT NULL);

-- What the gallery holds. `day` is the folder its files are in: an entry made
-- from another sits with its source, not under the day it was made. The
-- project, the version and the parent may be gone: none is a reference.
CREATE TABLE generation (
  id TEXT NOT NULL PRIMARY KEY,
  day TEXT NOT NULL,
  record TEXT NOT NULL,
  submitted_at INTEGER GENERATED ALWAYS AS (json_extract(record, '$.submitted_at')) STORED,
  kind TEXT GENERATED ALWAYS AS (json_extract(record, '$.kind')) STORED,
  run_configuration_id TEXT GENERATED ALWAYS AS (json_extract(record, '$.run_configuration_id')) STORED,
  project_id TEXT GENERATED ALWAYS AS (json_extract(record, '$.project_id')) STORED,
  parent_id TEXT GENERATED ALWAYS AS (json_extract(record, '$.derivation.parent_id')) STORED,
  prompt TEXT GENERATED ALWAYS AS (coalesce(
    json_extract(record, '$.image_parameters.prompt'),
    json_extract(record, '$.video_parameters.prompt'),
    ''
  )) STORED
);

CREATE INDEX generation_by_day ON generation (day, submitted_at);
CREATE INDEX generation_by_project ON generation (project_id, submitted_at);
CREATE INDEX generation_by_parent ON generation (parent_id);
CREATE INDEX generation_by_configuration ON generation (run_configuration_id);

-- The files a generation made, read from its record by the triggers below.
CREATE TABLE output (
  generation_id TEXT NOT NULL REFERENCES generation (id) ON DELETE CASCADE,
  position INTEGER NOT NULL,
  file_name TEXT,
  mime_type TEXT,
  PRIMARY KEY (generation_id, position)
);

CREATE INDEX output_by_file ON output (file_name);

CREATE TRIGGER generation_added AFTER INSERT ON generation
BEGIN
  INSERT INTO output (generation_id, position, file_name, mime_type)
  SELECT new.id, key, json_extract(value, '$.file_name'),
    json_extract(value, '$.mime_type')
  FROM json_each(new.record, '$.outputs');
END;

CREATE TRIGGER generation_changed AFTER UPDATE OF record ON generation
BEGIN
  DELETE FROM output WHERE generation_id = new.id;
  INSERT INTO output (generation_id, position, file_name, mime_type)
  SELECT new.id, key, json_extract(value, '$.file_name'),
    json_extract(value, '$.mime_type')
  FROM json_each(new.record, '$.outputs');
END;

-- The files the import of V2 could not take, as they were, and why.
CREATE TABLE unimported_file (
  path TEXT NOT NULL PRIMARY KEY,
  reason TEXT NOT NULL,
  content BLOB
);
