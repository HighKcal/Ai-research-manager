-- Dedicated, non-executable conversation state. The worker reads only normal intents.
CREATE TABLE gpu_advice(
 conversation_id TEXT PRIMARY KEY CHECK(length(conversation_id)=32 AND conversation_id NOT GLOB '*[^0-9a-f]*'),
 project_id TEXT NOT NULL, revision_id TEXT NOT NULL, profile_id TEXT,
 project_version INTEGER NOT NULL CHECK(project_version>0),
 scope_hash TEXT NOT NULL CHECK(length(scope_hash)=64 AND scope_hash NOT GLOB '*[^0-9a-f]*'),
 device_id TEXT NOT NULL REFERENCES devices, session_id TEXT NOT NULL REFERENCES sessions,
 epoch TEXT NOT NULL UNIQUE CHECK(length(epoch)=32 AND epoch NOT GLOB '*[^0-9a-f]*'),
 thread_id TEXT NOT NULL UNIQUE CHECK(length(thread_id)=32 AND thread_id NOT GLOB '*[^0-9a-f]*'),
 task_id TEXT UNIQUE CHECK(length(task_id)=32 AND task_id NOT GLOB '*[^0-9a-f]*'),
 turn_id TEXT UNIQUE CHECK(length(turn_id)=32 AND turn_id NOT GLOB '*[^0-9a-f]*'),
 item_id TEXT UNIQUE CHECK(length(item_id)=32 AND item_id NOT GLOB '*[^0-9a-f]*'),
 open_op TEXT NOT NULL UNIQUE REFERENCES operations DEFERRABLE INITIALLY DEFERRED,
 task_op TEXT UNIQUE REFERENCES operations DEFERRABLE INITIALLY DEFERRED,
 boot TEXT NOT NULL, created_at INTEGER NOT NULL, created_ns INTEGER NOT NULL CHECK(created_ns>=0),
 expires_at INTEGER NOT NULL CHECK(expires_at=created_at+300000),
 input_hash TEXT NOT NULL CHECK(length(input_hash)=64 AND input_hash NOT GLOB '*[^0-9a-f]*'),
 summary_json TEXT NOT NULL CHECK(length(CAST(summary_json AS BLOB)) BETWEEN 1 AND 16384),
 consent_hash TEXT NOT NULL CHECK(length(consent_hash)=64 AND consent_hash NOT GLOB '*[^0-9a-f]*'),
 source_run_id TEXT, requested_at INTEGER, attempted_at INTEGER, ended_at INTEGER,
 state TEXT NOT NULL CHECK(state IN ('ready','expired','requested','verified','unknown','stale','invalid','limited')),
 version INTEGER NOT NULL DEFAULT 1 CHECK(version>=1),
 result_json TEXT CHECK(length(CAST(result_json AS BLOB)) BETWEEN 1 AND 16384),
 result_hash TEXT CHECK(length(result_hash)=64 AND result_hash NOT GLOB '*[^0-9a-f]*'),
 CHECK((task_id IS NULL)=(state IN ('ready','expired'))),
 CHECK((task_id IS NULL)=(turn_id IS NULL) AND (task_id IS NULL)=(item_id IS NULL)
   AND (task_id IS NULL)=(task_op IS NULL) AND (task_id IS NULL)=(requested_at IS NULL)),
 CHECK(attempted_at IS NULL OR task_id IS NOT NULL),
 CHECK((state IN ('ready','requested'))=(ended_at IS NULL)),
 CHECK((state='verified')=(result_json IS NOT NULL) AND (result_json IS NULL)=(result_hash IS NULL)),
 CHECK(state!='verified' OR attempted_at IS NOT NULL),
 FOREIGN KEY(project_id,revision_id) REFERENCES revisions(project_id,revision_id),
 FOREIGN KEY(project_id,profile_id) REFERENCES gpu_profiles(project_id,profile_id),
 FOREIGN KEY(project_id,source_run_id) REFERENCES runs(project_id,run_id)
) STRICT;

-- Competing devices can review the same summary. At most one can spend the task.
CREATE UNIQUE INDEX gpu_advice_one_task ON gpu_advice(project_id,input_hash) WHERE task_id IS NOT NULL;
CREATE INDEX gpu_advice_input ON gpu_advice(project_id,input_hash,session_id);

CREATE INDEX gpu_advice_receipts ON operations(project_id,json_extract(result_json,'$.input_hash'))
 WHERE json_extract(result_json,'$.kind')='gpu_advice';

CREATE INDEX gpu_advice_changes ON changes(project_id,entity_id,seq)
 WHERE kind IN ('gpu_advice.changed','gpu_advice_dispatch.changed');
