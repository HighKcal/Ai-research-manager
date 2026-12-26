CREATE TABLE gpu_observations(
 run_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, schema_version INTEGER NOT NULL CHECK(schema_version>0),
 source TEXT NOT NULL CHECK(source IN ('measured','simulated','unknown')),
 quality TEXT NOT NULL CHECK(quality IN ('complete','partial','invalid','missing')),
 trace_hash TEXT CHECK(length(trace_hash)=64 AND trace_hash NOT GLOB '*[^0-9a-f]*'),
 sample_count INTEGER NOT NULL CHECK(sample_count>=0),
 missing_count INTEGER NOT NULL CHECK(missing_count BETWEEN 0 AND sample_count),
 max_gap_ns INTEGER CHECK(max_gap_ns>=0), run_peak_b INTEGER CHECK(run_peak_b>=0),
 free_min_b INTEGER CHECK(free_min_b>=0), ram_peak_b INTEGER CHECK(ram_peak_b>=0),
 details_json TEXT NOT NULL, collected_at INTEGER NOT NULL,
 FOREIGN KEY(project_id,run_id) REFERENCES runs(project_id,run_id)
) STRICT;
