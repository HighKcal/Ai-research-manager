CREATE TABLE papers(
 paper_id TEXT PRIMARY KEY, owner TEXT NOT NULL DEFAULT 'local' REFERENCES control(owner),
 title TEXT NOT NULL, authors TEXT NOT NULL, identifier TEXT NOT NULL,
 created_at INTEGER NOT NULL, version INTEGER NOT NULL DEFAULT 1
) STRICT;
CREATE TABLE editions(
 edition_id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers,
 label TEXT NOT NULL, stage TEXT NOT NULL, source TEXT NOT NULL, scope TEXT NOT NULL DEFAULT '',
 original TEXT, sha256 TEXT, file_stat_json TEXT, checked_on TEXT,
 state TEXT NOT NULL DEFAULT 'draft' CHECK(state IN ('draft','verified','needs_check')),
 created_at INTEGER NOT NULL, version INTEGER NOT NULL DEFAULT 1,
 CHECK((original IS NULL)=(sha256 IS NULL))
) STRICT;
CREATE INDEX paper_editions ON editions(paper_id);
CREATE TABLE verifications(
 verification_id TEXT PRIMARY KEY, edition_id TEXT NOT NULL REFERENCES editions,
 edition_version INTEGER NOT NULL, device_id TEXT REFERENCES devices,
 recorded_at INTEGER NOT NULL, evidence_json TEXT NOT NULL,
 state TEXT NOT NULL, reason TEXT, UNIQUE(edition_id,edition_version)
) STRICT;
CREATE TABLE citations(
 citation_id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects,
 edition_id TEXT NOT NULL REFERENCES editions, previous_id TEXT,
 location_json TEXT NOT NULL, content TEXT NOT NULL, reason TEXT NOT NULL,
 created_at INTEGER NOT NULL, version INTEGER NOT NULL DEFAULT 1,
 state TEXT NOT NULL DEFAULT 'draft' CHECK(state IN ('draft','confirmed')),
 confirmed_at INTEGER, confirmed_by TEXT REFERENCES devices, verified_version INTEGER,
 detached_at INTEGER,
 UNIQUE(project_id,citation_id),
 FOREIGN KEY(project_id, previous_id) REFERENCES citations(project_id,citation_id),
 FOREIGN KEY(edition_id, verified_version) REFERENCES verifications(edition_id,edition_version)
) STRICT;
CREATE INDEX edition_citations ON citations(edition_id);
CREATE TABLE notes(
 note_id TEXT PRIMARY KEY, citation_id TEXT REFERENCES citations,
 edition_id TEXT REFERENCES editions, device_id TEXT NOT NULL REFERENCES devices,
 kind TEXT NOT NULL CHECK(kind IN ('author','personal','ai_summary','ai_translation','reproduction')),
 body TEXT NOT NULL, created_at INTEGER NOT NULL,
 CHECK((citation_id IS NULL)!=(edition_id IS NULL))
) STRICT;
CREATE INDEX citation_notes ON notes(citation_id);
CREATE INDEX edition_notes ON notes(edition_id);
CREATE TABLE applications(
 application_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, citation_id TEXT NOT NULL,
 revision_id TEXT NOT NULL, path TEXT NOT NULL, symbol TEXT NOT NULL,
 created_at INTEGER NOT NULL, version INTEGER NOT NULL DEFAULT 1,
 UNIQUE(project_id,application_id,revision_id), UNIQUE(citation_id,revision_id,path,symbol),
 FOREIGN KEY(project_id,citation_id) REFERENCES citations(project_id,citation_id),
 FOREIGN KEY(project_id,revision_id) REFERENCES revisions(project_id,revision_id)
) STRICT;
CREATE INDEX applied_paths ON applications(project_id,revision_id,path);
CREATE UNIQUE INDEX actual_code ON runs(project_id,run_id,actual_revision_id);
CREATE TABLE application_runs(
 result_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, application_id TEXT NOT NULL,
 revision_id TEXT NOT NULL, run_id TEXT NOT NULL,
 observation TEXT NOT NULL, limitations TEXT NOT NULL, created_at INTEGER NOT NULL,
 UNIQUE(application_id,run_id),
 FOREIGN KEY(project_id,application_id,revision_id)
   REFERENCES applications(project_id,application_id,revision_id),
 FOREIGN KEY(project_id,run_id,revision_id) REFERENCES runs(project_id,run_id,actual_revision_id)
) STRICT;
CREATE INDEX run_evidence ON application_runs(run_id);
