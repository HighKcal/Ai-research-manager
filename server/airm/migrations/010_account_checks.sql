-- One authenticated route discovery per connection generation. Count the
-- attempt even on an uncertain network failure. Never persist the response.
CREATE TABLE account_checks(
 epoch TEXT PRIMARY KEY,
 conversation_id TEXT NOT NULL REFERENCES conversations,
 attempted_at INTEGER NOT NULL
) STRICT;
