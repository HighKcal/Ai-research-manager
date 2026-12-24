ALTER TABLE runs ADD COLUMN training_json TEXT;
-- Created only by the PC worker's explicit --cuda-batch mode.
CREATE TABLE training_permits(
  run_id TEXT PRIMARY KEY REFERENCES runs, batch_id TEXT NOT NULL REFERENCES batches,
  plan_hash TEXT NOT NULL, gpu_uuid TEXT NOT NULL, boot TEXT NOT NULL,
  granted_at INTEGER NOT NULL, expires_at INTEGER NOT NULL
) STRICT;
