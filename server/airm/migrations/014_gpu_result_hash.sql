-- A nullable field preserves already completed pre-upgrade runs. A new
-- delegation binds its requirement in the consent digest.
ALTER TABLE gpu_attempts ADD COLUMN result_hash TEXT
 CHECK(result_hash IS NULL OR (length(result_hash)=64 AND result_hash NOT GLOB '*[^0-9a-f]*'));
