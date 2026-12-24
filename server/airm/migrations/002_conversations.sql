CREATE TABLE conversations(
 conversation_id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects,
 revision_id TEXT NOT NULL, title TEXT NOT NULL, state TEXT NOT NULL
 CHECK(state IN ('opening','idle','active','closing','closed','blocked')),
 version INTEGER NOT NULL DEFAULT 1, epoch TEXT UNIQUE, thread_id TEXT, account TEXT NOT NULL,
 cwd TEXT NOT NULL, scope_hash TEXT NOT NULL, created_at INTEGER NOT NULL, sealed_at INTEGER,
 child_pid INTEGER, child_boot TEXT, child_ticks INTEGER, exited_at INTEGER, exit_code INTEGER,
 reason TEXT, sealed_files_json TEXT, last_files_json TEXT,
 UNIQUE(project_id,conversation_id),
 FOREIGN KEY(project_id,revision_id) REFERENCES revisions(project_id,revision_id)
) STRICT;
CREATE UNIQUE INDEX one_open_conversation ON conversations((1)) WHERE state!='closed';
CREATE TABLE tasks(
 task_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
 turn_id TEXT, state TEXT NOT NULL CHECK(state IN ('queued','starting','running','interrupting',
   'completed','failed','interrupted','unknown')),
 version INTEGER NOT NULL DEFAULT 1, control_version INTEGER NOT NULL DEFAULT 1,
 instruction TEXT NOT NULL, diff TEXT NOT NULL DEFAULT '', result TEXT, reason TEXT,
 created_at INTEGER NOT NULL, ended_at INTEGER, before_json TEXT, after_json TEXT,
 UNIQUE(project_id,task_id), UNIQUE(conversation_id,turn_id),
 FOREIGN KEY(project_id,conversation_id) REFERENCES conversations(project_id,conversation_id)
) STRICT;
CREATE UNIQUE INDEX one_active_turn ON tasks(conversation_id)
 WHERE state IN ('queued','starting','running','interrupting');
CREATE TABLE intents(
 intent_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, conversation_id TEXT NOT NULL, task_id TEXT,
 device_id TEXT REFERENCES devices, session_id TEXT REFERENCES sessions,
 action TEXT NOT NULL CHECK(action IN ('open','begin','steer','interrupt','close')),
 text TEXT, epoch TEXT, turn_id TEXT,
 state TEXT NOT NULL DEFAULT 'queued' CHECK(state IN ('queued','attempted','written','suppressed','unknown')),
 version INTEGER NOT NULL DEFAULT 1, created_at INTEGER NOT NULL, attempted_at INTEGER,
 written_at INTEGER, reason TEXT,
 FOREIGN KEY(project_id,conversation_id) REFERENCES conversations(project_id,conversation_id),
 FOREIGN KEY(project_id,task_id) REFERENCES tasks(project_id,task_id)
) STRICT;
CREATE TABLE items(
 item_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, task_id TEXT NOT NULL, remote_id TEXT NOT NULL,
 item_type TEXT NOT NULL, state TEXT NOT NULL, body_json TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1,
 output TEXT NOT NULL DEFAULT '', created_at INTEGER NOT NULL, completed_at INTEGER,
 UNIQUE(task_id,remote_id), UNIQUE(task_id,item_id),
 FOREIGN KEY(project_id,task_id) REFERENCES tasks(project_id,task_id)
) STRICT;
CREATE TABLE requests(
 request_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, task_id TEXT NOT NULL, item_id TEXT NOT NULL,
 epoch TEXT NOT NULL, rpc_key_json TEXT NOT NULL, method TEXT NOT NULL,
 callback_hash TEXT NOT NULL, target_json TEXT NOT NULL, target_hash TEXT NOT NULL,
 kind TEXT NOT NULL CHECK(kind IN ('question','command','file','permissions','network')),
 can_accept INTEGER NOT NULL, state TEXT NOT NULL DEFAULT 'pending'
 CHECK(state IN ('pending','accepted','declined','answered','cancelled','expired','invalidated')),
 version INTEGER NOT NULL DEFAULT 1, created_at INTEGER NOT NULL, expires_at INTEGER NOT NULL,
 deadline_ns INTEGER NOT NULL, decision_by TEXT REFERENCES devices, session_id TEXT REFERENCES sessions,
 decided_at INTEGER, response_json TEXT, delivery TEXT NOT NULL DEFAULT 'none'
 CHECK(delivery IN ('none','attempted','written','unknown','suppressed')),
 reason TEXT, attempted_at INTEGER, written_at INTEGER, closed_at INTEGER,
 item_state TEXT, exit_code INTEGER, effect TEXT NOT NULL DEFAULT 'unverified',
 observed_json TEXT, UNIQUE(epoch,rpc_key_json), UNIQUE(project_id,request_id),
 FOREIGN KEY(project_id,task_id) REFERENCES tasks(project_id,task_id),
 FOREIGN KEY(task_id,item_id) REFERENCES items(task_id,item_id)
) STRICT;
CREATE INDEX request_tasks ON requests(task_id);
