-- V1 001..010, GPU 011..015, then this single owner PC's outbound connection.
CREATE TABLE remote_control(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    enabled INTEGER NOT NULL CHECK(enabled IN (0,1)),
    instance TEXT NOT NULL, boot TEXT NOT NULL, origin TEXT NOT NULL, pin TEXT NOT NULL,
    release TEXT NOT NULL, route_hash TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL CHECK(state IN ('starting','offline','online','joined','blocked','quota','disabled')),
    heartbeat INTEGER NOT NULL, send_push INTEGER NOT NULL DEFAULT 0 CHECK(send_push IN (0,1))
) STRICT;

-- Only one live invitation. A completed, cancelled or expired row is erased.
CREATE TABLE remote_pairs(
    pair_id TEXT PRIMARY KEY, singleton INTEGER UNIQUE NOT NULL CHECK(singleton=1),
    issuer TEXT NOT NULL REFERENCES devices, instance TEXT NOT NULL, boot TEXT NOT NULL,
    alias TEXT NOT NULL UNIQUE, alias_hash TEXT NOT NULL, created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL CHECK(state IN ('open','claimed','pending_pc')),
    grants_json TEXT NOT NULL, candidate TEXT UNIQUE,
    install_json TEXT, channel TEXT, digits TEXT,
    user_handle TEXT, passkey_json TEXT, next_alias TEXT, ready_at INTEGER,
    CHECK((state='open')=(candidate IS NULL)),
    CHECK((state='pending_pc')=(ready_at IS NOT NULL)),
    CHECK(state!='pending_pc' OR (passkey_json IS NOT NULL AND next_alias IS NOT NULL))
) STRICT;

CREATE TABLE remote_installations(
    device_id TEXT PRIMARY KEY REFERENCES devices,
    singleton INTEGER UNIQUE NOT NULL CHECK(singleton=1),
    install_json TEXT NOT NULL, credential_id TEXT NOT NULL UNIQUE,
    public_key BLOB NOT NULL, sign_count INTEGER NOT NULL CHECK(sign_count>=0),
    user_handle TEXT NOT NULL UNIQUE, origin TEXT NOT NULL, pin TEXT NOT NULL,
    policy TEXT NOT NULL, alias TEXT NOT NULL UNIQUE, created_at INTEGER NOT NULL,
    last_login INTEGER, expires_at INTEGER NOT NULL
) STRICT;

-- root_id, scope_hash and the root version identify the registration. The project
-- version also changes for ordinary tasks, runs and citations, even without a scope change.
CREATE TABLE remote_grants(
    device_id TEXT NOT NULL REFERENCES remote_installations ON DELETE CASCADE,
    project_id TEXT NOT NULL REFERENCES projects, root_id TEXT NOT NULL REFERENCES roots,
    scope_hash TEXT NOT NULL, root_version INTEGER NOT NULL,
    notes INTEGER NOT NULL CHECK(notes IN (0,1)), codex INTEGER NOT NULL CHECK(codex IN (0,1)),
    experiments INTEGER NOT NULL CHECK(experiments IN (0,1)), logs INTEGER NOT NULL CHECK(logs IN (0,1)),
    PRIMARY KEY(device_id,project_id)
) STRICT;

CREATE TABLE remote_sessions(
    session_id TEXT PRIMARY KEY REFERENCES sessions,
    device_id TEXT NOT NULL UNIQUE REFERENCES remote_installations ON DELETE CASCADE,
    instance TEXT NOT NULL, channel TEXT NOT NULL, policy TEXT NOT NULL, generation TEXT NOT NULL
) STRICT;

CREATE TABLE remote_challenges(
    challenge TEXT PRIMARY KEY, purpose TEXT NOT NULL
      CHECK(purpose IN ('claim','prove','register','login','confirm')),
    subject TEXT NOT NULL, instance TEXT NOT NULL, boot TEXT NOT NULL, channel TEXT NOT NULL,
    policy TEXT NOT NULL, session_id TEXT REFERENCES sessions,
    op_id TEXT, action TEXT, project_id TEXT REFERENCES projects, binding TEXT,
    created_at INTEGER NOT NULL, expires_at INTEGER NOT NULL, consumed_at INTEGER
) STRICT;

CREATE TABLE remote_confirmations(
    token_hash TEXT PRIMARY KEY, challenge TEXT NOT NULL UNIQUE
      REFERENCES remote_challenges ON DELETE CASCADE,
    expires_at INTEGER NOT NULL, consumed_at INTEGER
) STRICT;

-- Retain only the access category, so a receipt stays restricted after a grant change.
CREATE TABLE remote_receipts(
    op_id TEXT PRIMARY KEY REFERENCES operations, action TEXT NOT NULL, scope TEXT NOT NULL
) STRICT;
