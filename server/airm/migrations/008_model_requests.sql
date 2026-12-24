-- A process crash after reserving an outbound request consumes that budget.
-- Authorization values, headers and raw model payloads never belong here.
CREATE TABLE model_requests(
 conversation_id TEXT NOT NULL REFERENCES conversations,
 task_id TEXT NOT NULL REFERENCES tasks,
 epoch TEXT NOT NULL, body_hash TEXT NOT NULL, attempted_at INTEGER NOT NULL,
 PRIMARY KEY(epoch,body_hash)
) STRICT;
