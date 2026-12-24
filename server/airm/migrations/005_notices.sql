ALTER TABLE devices ADD COLUMN subscriptions_version INTEGER NOT NULL DEFAULT 0;
CREATE TABLE subscriptions(
 subscription_id TEXT PRIMARY KEY, device_id TEXT NOT NULL REFERENCES devices,
 origin TEXT NOT NULL, key_hash TEXT NOT NULL, endpoint_hash TEXT, secret BLOB,
 version INTEGER NOT NULL DEFAULT 1, created_at INTEGER NOT NULL, revoked_at INTEGER, reason TEXT,
 state TEXT NOT NULL DEFAULT 'active' CHECK(state IN ('active','revoked')),
 CHECK((state='active')=(revoked_at IS NULL AND secret IS NOT NULL AND endpoint_hash IS NOT NULL)),
 UNIQUE(device_id,subscription_id)
) STRICT;
CREATE UNIQUE INDEX push_device ON subscriptions(device_id) WHERE state='active';
CREATE UNIQUE INDEX push_destination ON subscriptions(endpoint_hash) WHERE state='active';
CREATE TABLE notices(
 notice_id TEXT PRIMARY KEY, device_id TEXT NOT NULL, subscription_id TEXT NOT NULL,
 request_id TEXT NOT NULL REFERENCES requests, created_at INTEGER NOT NULL, attempted_at INTEGER, finished_at INTEGER,
 state TEXT NOT NULL DEFAULT 'reserved' CHECK(state IN ('reserved','attempted','accepted','failed','discarded')),
 UNIQUE(device_id,request_id),
 FOREIGN KEY(device_id,subscription_id) REFERENCES subscriptions(device_id,subscription_id)
) STRICT;
CREATE INDEX notice_queue ON notices(state,created_at);
