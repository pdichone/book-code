import os
import time

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from sample_data import query_vectors

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/postgres",
)

K = 10
HNSW = "sample_vectors_hnsw_idx"
IVFFLAT = "sample_vectors_ivfflat_idx"


def nearest(conn, query) -> list[int]:
    rows = conn.execute(
        "SELECT id FROM sample_vectors ORDER BY embedding <=> %s LIMIT %s",
        (query, K),
    ).fetchall()
    return [row[0] for row in rows]


def measure(conn, queries, exact):
    """Average milliseconds per query and recall@K against exact search"""
    start = time.perf_counter()
    results = [nearest(conn, q) for q in queries]
    ms = (time.perf_counter() - start) * 1000 / len(queries)
    recall = sum(len(set(r) & set(e)) / K for r, e in zip(results, exact)) / len(exact)
    return ms, recall


def plan_uses(conn, query) -> str:
    plan = conn.execute(
        "EXPLAIN (COSTS OFF) SELECT id FROM sample_vectors ORDER BY embedding <=> %s LIMIT %s",
        (query, K),
    ).fetchall()
    for (line,) in plan:
        if "Scan" in line:
            return line.strip().removeprefix("->").strip()
    return "unknown"


def ensure_indexes(conn):
    conn.execute("SET maintenance_work_mem = '256MB';")
    for name, ddl in [
        (HNSW, "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"),
        (IVFFLAT, "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"),
    ]:
        exists = conn.execute("SELECT to_regclass(%s) IS NOT NULL", (name,)).fetchone()[0]
        if not exists:
            start = time.perf_counter()
            conn.execute(f"CREATE INDEX {name} ON sample_vectors {ddl};")
            print(f"Built {name} in {time.perf_counter() - start:.1f} s")
        size = conn.execute(
            "SELECT pg_size_pretty(pg_relation_size(%s::regclass))", (name,)
        ).fetchone()[0]
        print(f"{name}: {size}")
    conn.execute("ANALYZE sample_vectors;")


def main():
    queries = query_vectors()

    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        register_vector(conn)
        ensure_indexes(conn)

        # Ground truth: exact search, with index scans switched off
        conn.execute("SET enable_indexscan = off;")
        exact = [nearest(conn, q) for q in queries]
        ms, _ = measure(conn, queries, exact)
        conn.execute("RESET enable_indexscan;")
        print(f"\n{'Exact search (no index)':32s} {ms:6.2f} ms/query  recall@{K} 1.000")

        # Measure one index at a time: drop the other inside a transaction,
        # then roll back so both indexes remain afterward
        for keep, drop, setting, values in [
            ("HNSW", IVFFLAT, "hnsw.ef_search", [10, 40, 100, 200]),
            ("IVFFlat", HNSW, "ivfflat.probes", [1, 5, 10, 20]),
        ]:
            with conn.transaction(force_rollback=True):
                conn.execute(f"DROP INDEX {drop};")
                print(f"\n{keep} plan: {plan_uses(conn, queries[0])}")
                for value in values:
                    conn.execute(f"SET LOCAL {setting} = {value};")
                    ms, recall = measure(conn, queries, exact)
                    print(f"{setting} = {value:<3}{'':13s} {ms:6.2f} ms/query  recall@{K} {recall:.3f}")


if __name__ == "__main__":
    main()
