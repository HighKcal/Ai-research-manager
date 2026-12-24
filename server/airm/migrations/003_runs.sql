CREATE TABLE batches(
 batch_id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects, title TEXT NOT NULL,
 device_id TEXT NOT NULL REFERENCES devices, created_at INTEGER NOT NULL,
 version INTEGER NOT NULL DEFAULT 1, UNIQUE(project_id,batch_id)
) STRICT;
CREATE TABLE runs(
 run_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, batch_id TEXT NOT NULL, position INTEGER NOT NULL,
 device_id TEXT NOT NULL REFERENCES devices, name TEXT NOT NULL, device TEXT NOT NULL,
 revision_id TEXT NOT NULL, actual_revision_id TEXT, baseline_id TEXT, dependency_id TEXT, retry_of TEXT,
 plan_json TEXT NOT NULL, plan_hash TEXT NOT NULL, actual_json TEXT,
 state TEXT NOT NULL DEFAULT 'queued' CHECK(state IN ('queued','held','starting','running','unknown',
    'finalizing','succeeded','failed','cancelled','skipped','interrupted')),
 version INTEGER NOT NULL DEFAULT 1, reason TEXT, created_at INTEGER NOT NULL, reconcile_at INTEGER,
 token TEXT UNIQUE, unit TEXT UNIQUE, boot TEXT, reserved_at INTEGER, invocation TEXT, cgroup TEXT,
 consumed_at INTEGER, blocked_at INTEGER, blocked_reason TEXT,
 pid INTEGER, pid_ticks INTEGER, ns_pid INTEGER, started_at INTEGER, started_ns INTEGER,
 ended_at INTEGER, ended_ns INTEGER, exit_code INTEGER, signal INTEGER, provisional_json TEXT,
 collected_at INTEGER, collection TEXT, collection_reason TEXT, metrics_json TEXT,
 observations_json TEXT, unit_result_json TEXT, released_at INTEGER, cleaned_at INTEGER,
 CHECK(consumed_at IS NULL OR blocked_at IS NULL),
 CHECK((blocked_at IS NULL) = (blocked_reason IS NULL)),
 CHECK(consumed_at IS NULL OR token IS NOT NULL),
 CHECK(started_at IS NULL OR consumed_at IS NOT NULL),
 UNIQUE(batch_id,position), UNIQUE(project_id,run_id), UNIQUE(run_id,token),
 FOREIGN KEY(project_id,batch_id) REFERENCES batches(project_id,batch_id),
 FOREIGN KEY(project_id,revision_id) REFERENCES revisions(project_id,revision_id),
 FOREIGN KEY(project_id,actual_revision_id) REFERENCES revisions(project_id,revision_id),
 FOREIGN KEY(project_id,baseline_id) REFERENCES runs(project_id,run_id) DEFERRABLE INITIALLY DEFERRED,
 FOREIGN KEY(project_id,dependency_id) REFERENCES runs(project_id,run_id),
 FOREIGN KEY(project_id,retry_of) REFERENCES runs(project_id,run_id)
) STRICT;
CREATE UNIQUE INDEX one_active_run ON runs((1))
 WHERE state IN ('starting','running','finalizing','unknown');
CREATE INDEX run_order ON runs(state,created_at);
CREATE TABLE slot(
 singleton INTEGER PRIMARY KEY CHECK(singleton=1), run_id TEXT, token TEXT,
 CHECK((run_id IS NULL)=(token IS NULL)),
 FOREIGN KEY(run_id,token) REFERENCES runs(run_id,token)
) STRICT;
INSERT INTO slot(singleton) VALUES(1);
CREATE TABLE run_history(
 transition INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs, version INTEGER NOT NULL,
 state TEXT NOT NULL, reason TEXT, occurred_at INTEGER NOT NULL, boot TEXT NOT NULL,
 mono_ns INTEGER NOT NULL, UNIQUE(run_id,version)
) STRICT;
CREATE TABLE artifacts(
 artifact_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs, name TEXT NOT NULL,
 size INTEGER NOT NULL, sha256 TEXT NOT NULL, UNIQUE(run_id,name)
) STRICT;
