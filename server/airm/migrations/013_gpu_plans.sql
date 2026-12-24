CREATE TABLE gpu_control(
 singleton INTEGER PRIMARY KEY CHECK(singleton=1), enabled INTEGER NOT NULL DEFAULT 0 CHECK(enabled IN (0,1)),
 version INTEGER NOT NULL DEFAULT 1 CHECK(version>=1)
) STRICT;
INSERT INTO gpu_control(singleton) VALUES(1);

CREATE TABLE gpu_plans(
 gpu_plan_id TEXT PRIMARY KEY CHECK(length(gpu_plan_id)=32 AND gpu_plan_id NOT GLOB '*[^0-9a-f]*'),
 project_id TEXT NOT NULL, revision_id TEXT NOT NULL, profile_id TEXT NOT NULL, prior_plan_id TEXT,
 created_by TEXT NOT NULL REFERENCES devices, created_at INTEGER NOT NULL, created_boot TEXT NOT NULL,
 created_mono_ns INTEGER NOT NULL, expires_at INTEGER NOT NULL CHECK(expires_at>created_at),
 accepted_by TEXT REFERENCES devices, accepted_at INTEGER, accepted_boot TEXT, accepted_mono_ns INTEGER,
 state TEXT NOT NULL CHECK(state IN ('draft','pending','waiting','active','stopped','review','completed')),
 version INTEGER NOT NULL DEFAULT 1 CHECK(version>=1), reason TEXT, next_check_at INTEGER,
 requested_json TEXT NOT NULL, policy_json TEXT NOT NULL, grant_json TEXT NOT NULL,
 scope_hash TEXT NOT NULL CHECK(length(scope_hash)=64 AND scope_hash NOT GLOB '*[^0-9a-f]*'),
 consent_hash TEXT NOT NULL CHECK(length(consent_hash)=64 AND consent_hash NOT GLOB '*[^0-9a-f]*'),
 CHECK((accepted_at IS NULL)=(accepted_by IS NULL) AND (accepted_at IS NULL)=(accepted_boot IS NULL)
   AND (accepted_at IS NULL)=(accepted_mono_ns IS NULL)),
 CHECK(state='stopped' OR (state='draft')=(accepted_at IS NULL)),
 CHECK(accepted_at IS NULL OR (accepted_at>=created_at AND accepted_at<expires_at
   AND created_boot=accepted_boot AND accepted_mono_ns>=created_mono_ns)),
 CHECK((state='waiting')=(next_check_at IS NOT NULL)),
 UNIQUE(project_id,gpu_plan_id),
 FOREIGN KEY(project_id,revision_id) REFERENCES revisions(project_id,revision_id),
 FOREIGN KEY(project_id,profile_id) REFERENCES gpu_profiles(project_id,profile_id),
 FOREIGN KEY(project_id,prior_plan_id) REFERENCES gpu_plans(project_id,gpu_plan_id)
) STRICT;
CREATE INDEX gpu_plans_due ON gpu_plans(state,next_check_at);
CREATE INDEX gpu_plans_project ON gpu_plans(project_id,created_at DESC,gpu_plan_id DESC);

CREATE TABLE gpu_attempts(
 gpu_plan_id TEXT NOT NULL, ordinal INTEGER NOT NULL CHECK(ordinal>=1), project_id TEXT NOT NULL,
 run_id TEXT NOT NULL UNIQUE, purpose TEXT NOT NULL CHECK(purpose IN ('probe','train','retry','resume')),
 candidate_hash TEXT NOT NULL CHECK(length(candidate_hash)=64 AND candidate_hash NOT GLOB '*[^0-9a-f]*'),
 prediction_hash TEXT NOT NULL CHECK(length(prediction_hash)=64 AND prediction_hash NOT GLOB '*[^0-9a-f]*'),
 selection_json TEXT NOT NULL, issued_at INTEGER NOT NULL, issued_mono_ns INTEGER NOT NULL,
 processed_at INTEGER, verdict TEXT, resume_from_run_id TEXT, manifest_hash TEXT,
 PRIMARY KEY(gpu_plan_id,ordinal),
 CHECK((processed_at IS NULL)=(verdict IS NULL)),
 CHECK((purpose='resume')=(resume_from_run_id IS NOT NULL) AND (purpose='resume')=(manifest_hash IS NOT NULL)),
 FOREIGN KEY(project_id,gpu_plan_id) REFERENCES gpu_plans(project_id,gpu_plan_id),
 FOREIGN KEY(project_id,run_id) REFERENCES runs(project_id,run_id),
 FOREIGN KEY(project_id,resume_from_run_id) REFERENCES runs(project_id,run_id)
) STRICT;
CREATE UNIQUE INDEX gpu_open_attempt ON gpu_attempts(gpu_plan_id) WHERE processed_at IS NULL;
CREATE UNIQUE INDEX gpu_one_train ON gpu_attempts(gpu_plan_id) WHERE purpose='train';
CREATE UNIQUE INDEX gpu_probe_once ON gpu_attempts(gpu_plan_id,candidate_hash) WHERE purpose='probe';

CREATE TABLE gpu_plan_history(
 gpu_plan_id TEXT NOT NULL REFERENCES gpu_plans, version INTEGER NOT NULL, time INTEGER NOT NULL,
 state TEXT NOT NULL, reason TEXT, actor_kind TEXT NOT NULL CHECK(actor_kind IN ('user','worker','system')),
 device_id TEXT REFERENCES devices, op_id TEXT, detail_json TEXT NOT NULL,
 PRIMARY KEY(gpu_plan_id,version)
) STRICT;
