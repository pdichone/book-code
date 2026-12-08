"""Move the vectors of one Pinecone namespace into a pgvector table.

Exports with index.list() and index.fetch(), creates a table whose vector
dimension and index operator class match the Pinecone index, loads the
records with COPY, then repeats the Chapter 7 query on both sides.

Usage:
    python pg_vector_section/7-migration/pinecone_to_pgvector.py
    python pg_vector_section/7-migration/pinecone_to_pgvector.py --index quickstart --namespace namespace1
"""

import argparse
import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from pinecone import Pinecone
from psycopg.types.json import Jsonb

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/postgres",
)

# Pinecone metric -> (pgvector distance operator, HNSW operator class)
METRICS = {
    "euclidean": ("<->", "vector_l2_ops"),
    "cosine": ("<=>", "vector_cosine_ops"),
    "dotproduct": ("<#>", "vector_ip_ops"),
}


def export_namespace(index, namespace: str) -> dict:
    """List every record ID in the namespace, then fetch the records by ID"""
    records = {}
    for page in index.list(namespace=namespace):
        ids = [item.id for item in page.vectors]
        records.update(index.fetch(ids=ids, namespace=namespace).vectors)
    return records


def load_records(conn, table: str, dimension: int, opclass: str, records: dict):
    # WARNING: this deletes any existing table with the same name
    conn.execute(f"DROP TABLE IF EXISTS {table};")
    conn.execute(
        f"""
        CREATE TABLE {table} (
            id TEXT PRIMARY KEY,
            embedding vector({dimension}) NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{{}}'
        );
        """
    )
    with conn.cursor() as cur:
        with cur.copy(
            f"COPY {table} (id, embedding, metadata) FROM STDIN WITH (FORMAT BINARY)"
        ) as copy:
            copy.set_types(["text", "vector", "jsonb"])
            for record_id, record in records.items():
                copy.write_row([record_id, record.values, Jsonb(record.metadata or {})])

    conn.execute(f"CREATE INDEX ON {table} USING hnsw (embedding {opclass});")
    conn.execute(f"ANALYZE {table};")


def compare_query(index, namespace, conn, table, operator, vector, top_k, genre=None):
    """Run the same query in Pinecone and in PostgreSQL and print both"""
    label = f"genre = {genre}" if genre else "no filter"
    print(f"\n🔍 Query {vector[:2]}..., top {top_k}, {label}")

    res = index.query(
        namespace=namespace,
        vector=vector,
        top_k=top_k,
        include_metadata=True,
        filter={"genre": {"$eq": genre}} if genre else None,
    )
    print("   Pinecone:", [(m.id, round(m.score, 4)) for m in res.matches])

    where = "WHERE metadata->>'genre' = %(genre)s" if genre else ""
    rows = conn.execute(
        f"""
        SELECT id, embedding {operator} %(v)s::vector AS distance
        FROM {table} {where}
        ORDER BY embedding {operator} %(v)s::vector
        LIMIT %(k)s;
        """,
        {"v": vector, "k": top_k, "genre": genre},
    ).fetchall()
    print("   pgvector:", [(r[0], round(r[1], 4)) for r in rows])

    # Pinecone's euclidean score is the squared distance; pgvector's <-> is the distance
    same = [m.id for m in res.matches] == [r[0] for r in rows]
    print("   ✅ Same records in the same order" if same else "   ❌ Results differ")
    return same


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", default="quickstart")
    parser.add_argument("--namespace", default="namespace1")
    parser.add_argument("--table", default="pinecone_migration")
    args = parser.parse_args()

    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    description = pc.describe_index(args.index)
    operator, opclass = METRICS[description.metric]
    index = pc.Index(args.index)

    print(f"📤 Exporting {args.index}/{args.namespace} "
          f"({description.dimension} dimensions, {description.metric})...")
    records = export_namespace(index, args.namespace)
    if not records:
        raise SystemExit("❌ The namespace is empty. Run pinecone_intro.py first.")
    print(f"✅ Exported {len(records)} records")

    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        register_vector(conn)

        load_records(conn, args.table, description.dimension, opclass, records)
        count = conn.execute(f"SELECT COUNT(*) FROM {args.table};").fetchone()[0]
        print(f"📥 Loaded {count} rows into {args.table} "
              f"(vector({description.dimension}), HNSW {opclass})")

        # Follow one familiar record from the export into PostgreSQL
        record_id = sorted(records)[0]
        row = conn.execute(
            f"SELECT embedding, metadata FROM {args.table} WHERE id = %s;", (record_id,)
        ).fetchone()
        print(f"\n🔎 {record_id} in PostgreSQL: {[round(x, 4) for x in row[0].tolist()[:3]]}... {row[1]}")
        print(f"   {record_id} in Pinecone:   {records[record_id].values[:3]}... "
              f"{records[record_id].metadata}")

        # The Chapter 7 query, with and without its genre filter
        query = [0.3] * description.dimension
        ok = compare_query(index, args.namespace, conn, args.table, operator, query, 3)
        ok &= compare_query(
            index, args.namespace, conn, args.table, operator, query, 2, genre="action"
        )

    print("\n✅ Migration verified" if ok else "\n❌ Check the differences above")


if __name__ == "__main__":
    main()
