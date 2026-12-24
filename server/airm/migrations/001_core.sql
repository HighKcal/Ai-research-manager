CREATE TABLE control(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    owner TEXT NOT NULL UNIQUE CHECK(owner='local'),
    generation TEXT NOT NULL, boot TEXT NOT NULL, host TEXT NOT NULL,
    queue_version INTEGER NOT NULL DEFAULT 0, paused INTEGER NOT NULL DEFAULT 0,
    projects_version INTEGER NOT NULL DEFAULT 0, papers_version INTEGER NOT NULL DEFAULT 0,
    devices_version INTEGER NOT NULL DEFAULT 0, last_wall INTEGER NOT NULL DEFAULT 0
) STRICT;
CREATE TABLE devices(
    device_id TEXT PRIMARY KEY, owner TEXT NOT NULL DEFAULT 'local' REFERENCES control(owner),
    name TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('admin','mobile')),
    secret_hash TEXT UNIQUE, created_at INTEGER NOT NULL, revoked_at INTEGER,
    version INTEGER NOT NULL DEFAULT 1, UNIQUE(owner, device_id)
) STRICT;
CREATE TABLE sessions(
    session_id TEXT PRIMARY KEY, device_id TEXT NOT NULL REFERENCES devices,
    token_hash TEXT UNIQUE, audience TEXT NOT NULL, boot TEXT NOT NULL,
    created_at INTEGER NOT NULL, last_active INTEGER NOT NULL, expires_at INTEGER NOT NULL,
    revoked_at INTEGER, version INTEGER NOT NULL DEFAULT 1
) STRICT;
CREATE INDEX device_sessions ON sessions(device_id);
CREATE TABLE login_limits(
    audience TEXT PRIMARY KEY, first_at INTEGER NOT NULL, failures INTEGER NOT NULL
) STRICT;
CREATE TABLE roots(
    root_id TEXT PRIMARY KEY, name TEXT NOT NULL, spec_json TEXT NOT NULL,
    proof_json TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1, created_at INTEGER NOT NULL
) STRICT;
CREATE TABLE projects(
    project_id TEXT PRIMARY KEY, owner TEXT NOT NULL DEFAULT 'local' REFERENCES control(owner),
    root_id TEXT NOT NULL REFERENCES roots, name TEXT NOT NULL, scope_hash TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'active' CHECK(state IN ('active','archived')),
    version INTEGER NOT NULL DEFAULT 1, created_at INTEGER NOT NULL, archived_at INTEGER,
    UNIQUE(owner,project_id)
) STRICT;
CREATE UNIQUE INDEX registered ON projects(root_id) WHERE state='active';
CREATE TABLE revisions(
    revision_id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects,
    manifest_json TEXT NOT NULL, content_hash TEXT NOT NULL, created_at INTEGER NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    UNIQUE(project_id,content_hash), UNIQUE(project_id,revision_id)
) STRICT;
CREATE TABLE operations(
    op_id TEXT PRIMARY KEY, owner TEXT NOT NULL DEFAULT 'local',
    device_id TEXT NOT NULL, project_id TEXT, digest TEXT, result_json TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('recorded','closed')), created_at INTEGER NOT NULL,
    FOREIGN KEY(owner,device_id) REFERENCES devices(owner,device_id),
    FOREIGN KEY(owner,project_id) REFERENCES projects(owner,project_id)
) STRICT;
CREATE TABLE changes(
    seq INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL,
    project_id TEXT REFERENCES projects, entity_id TEXT NOT NULL,
    version INTEGER NOT NULL, occurred_at INTEGER NOT NULL
) STRICT;
CREATE INDEX project_changes ON changes(project_id,seq);
