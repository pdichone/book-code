import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from sample_data import DIMENSIONS, sample_vectors

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/postgres",
)


def main():
    vectors = sample_vectors()

    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        register_vector(conn)

        # WARNING: this deletes any existing sample_vectors table
        conn.execute("DROP TABLE IF EXISTS sample_vectors;")
        conn.execute(
            f"""
            CREATE TABLE sample_vectors (
                id INTEGER PRIMARY KEY,
                embedding vector({DIMENSIONS})
            );
            """
        )

        print(f"Loading {len(vectors):,} vectors...")
        with conn.cursor() as cur:
            with cur.copy(
                "COPY sample_vectors (id, embedding) FROM STDIN WITH (FORMAT BINARY)"
            ) as copy:
                copy.set_types(["int4", "vector"])
                for i, vector in enumerate(vectors, start=1):
                    copy.write_row([i, vector])

        conn.execute("ANALYZE sample_vectors;")
        count = conn.execute("SELECT COUNT(*) FROM sample_vectors;").fetchone()[0]
        size = conn.execute(
            "SELECT pg_size_pretty(pg_total_relation_size('sample_vectors'));"
        ).fetchone()[0]
        print(f"✅ sample_vectors holds {count:,} rows ({size})")


if __name__ == "__main__":
    main()
