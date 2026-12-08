CREATE EXTENSION IF NOT EXISTS vector;

SELECT COUNT(*) FROM sample_vectors;

-- The build needs more than the 64 MB default for 10,000 x 1536 vectors
SET maintenance_work_mem = '256MB';

-- Repeat-safe: remove an earlier build
DROP INDEX IF EXISTS sample_vectors_ivfflat_idx;

-- pgvector guidance: lists = rows / 1000 up to 1M rows, sqrt(rows) beyond.
-- 100 lists (100 vectors per list) keeps the probes comparison visible.
CREATE INDEX sample_vectors_ivfflat_idx ON sample_vectors
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- Refresh planner statistics
ANALYZE sample_vectors;

-- Index sizes
SELECT
    indexname,
    pg_size_pretty(pg_relation_size(indexname::regclass)) AS size
FROM pg_indexes
WHERE tablename = 'sample_vectors';

-- Query-time setting: lists searched per query (default 1; start near sqrt(lists))
SET ivfflat.probes = 10;

EXPLAIN (COSTS OFF)
SELECT id
FROM sample_vectors
ORDER BY embedding <=> (SELECT embedding FROM sample_vectors WHERE id = 1)
LIMIT 10;
