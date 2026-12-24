CREATE TABLE gpu_profiles(
 profile_id TEXT PRIMARY KEY CHECK(length(profile_id)=32 AND profile_id NOT GLOB '*[^0-9a-f]*'),
 project_id TEXT NOT NULL, revision_id TEXT NOT NULL,
 scope_hash TEXT NOT NULL CHECK(length(scope_hash)=64 AND scope_hash NOT GLOB '*[^0-9a-f]*'),
 profile_hash TEXT NOT NULL CHECK(length(profile_hash)=64 AND profile_hash NOT GLOB '*[^0-9a-f]*'),
 spec_json TEXT NOT NULL, created_by TEXT NOT NULL REFERENCES devices(device_id),
 created_at INTEGER NOT NULL, retired_at INTEGER, version INTEGER NOT NULL DEFAULT 1 CHECK(version>=1),
 UNIQUE(project_id,profile_id), UNIQUE(project_id,revision_id,profile_hash),
 FOREIGN KEY(project_id,revision_id) REFERENCES revisions(project_id,revision_id)
) STRICT;

CREATE TABLE gpu_choices(
 run_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, profile_id TEXT NOT NULL,
 requested_json TEXT NOT NULL,
 selected_hash TEXT NOT NULL CHECK(length(selected_hash)=64 AND selected_hash NOT GLOB '*[^0-9a-f]*'),
 preview_hash TEXT NOT NULL CHECK(length(preview_hash)=64 AND preview_hash NOT GLOB '*[^0-9a-f]*'),
 basis_json TEXT NOT NULL, created_at INTEGER NOT NULL,
 FOREIGN KEY(project_id,run_id) REFERENCES runs(project_id,run_id),
 FOREIGN KEY(project_id,profile_id) REFERENCES gpu_profiles(project_id,profile_id)
) STRICT;
CREATE INDEX gpu_choice_history ON gpu_choices(project_id,profile_id,created_at DESC);
