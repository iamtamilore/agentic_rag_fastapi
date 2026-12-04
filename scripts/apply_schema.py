"""Apply the schema and any pending migrations to a database.

The Docker Compose setup mounts db/ into the Postgres init directory, which
only runs on a fresh volume. This script applies the same schema to a database
that is already up, then applies the migrations in db/migrations/ in order.

Migrations are tracked in a schema_migrations table, so running this script
twice does not apply the same migration twice.

    python scripts/apply_schema.py
"""

from __future__ import annotations

import os
import sys

import psycopg2


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def main() -> int:
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "5432")
    user = os.getenv("DB_USER", "rag_user")
    password = os.getenv("DB_PASSWORD")
    dbname = os.getenv("DB_NAME", "rag_db")

    if not password:
        print("DB_PASSWORD must be set in the environment", file=sys.stderr)
        return 1

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    conn = psycopg2.connect(
        host=host, port=port, user=user, password=password, dbname=dbname
    )
    try:
        with conn.cursor() as cur:
            cur.execute(_read(os.path.join(root, "db", "init.sql")))
        conn.commit()
        print("Schema applied.")

        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version VARCHAR(255) PRIMARY KEY, "
                "applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
            )
        conn.commit()

        migrations_dir = os.path.join(root, "db", "migrations")
        applied = []
        if os.path.isdir(migrations_dir):
            for filename in sorted(os.listdir(migrations_dir)):
                if not filename.endswith(".sql"):
                    continue
                version = filename[:-4]
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT 1 FROM schema_migrations WHERE version = %s",
                        (version,),
                    )
                    if cur.fetchone():
                        continue
                    cur.execute(_read(os.path.join(migrations_dir, filename)))
                    cur.execute(
                        "INSERT INTO schema_migrations (version) VALUES (%s)",
                        (version,),
                    )
                conn.commit()
                applied.append(version)

        if applied:
            print(f"Migrations applied: {', '.join(applied)}")
        else:
            print("No pending migrations.")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
