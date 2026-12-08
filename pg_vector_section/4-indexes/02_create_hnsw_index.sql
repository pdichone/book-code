CREATE EXTENSION IF NOT EXISTS vector;

-- The graph for 10,000 x 1536 vectors needs more than the 64 MB default
SET maintenance_work_mem = '256MB';

-- Repeat-safe: remove an earlier build
DROP INDEX IF EXISTS sample_vectors_hnsw_idx;

-- m = 16 and ef_construction = 64 are pgvector's defaults
CREATE INDEX sample_vectors_hnsw_idx ON sample_vectors
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- Query-time setting: candidates kept during a search (default 40)
SET hnsw.ef_search = 40;

-- Check that the planner uses the index
EXPLAIN (COSTS OFF)
SELECT id
FROM sample_vectors
ORDER BY embedding <=> (SELECT embedding FROM sample_vectors WHERE id = 1)
LIMIT 10;
