"""Install or upgrade the quipu schema in a Postgres database.

Only needs the `vector` extension, which every major managed Postgres ships.
Everything else is plain SQL and plpgsql, so the same files run on RDS, Aurora,
Cloud SQL, AlloyDB, Azure Flexible Server, Supabase, Neon, Crunchy Bridge, etc.
"""

from __future__ import annotations

from importlib import resources

import psycopg

SQL_FILES = ("001_core.sql", "002_graph.sql", "003_retrieval.sql", "004_revisions.sql")


def sql_script() -> str:
    """The whole install script as one string (for migration tools or psql)."""
    parts = ["CREATE EXTENSION IF NOT EXISTS vector;"]
    for name in SQL_FILES:
        parts.append(resources.files("quipu.sql").joinpath(name).read_text())
    return "\n\n".join(parts)


def install(dsn_or_conn, app_role: str | None = None) -> str:
    """Create/upgrade the schema. Idempotent. Returns the installed version.

    `app_role`, when given, is granted the privileges an application needs.
    """
    own = isinstance(dsn_or_conn, str)
    conn = psycopg.connect(dsn_or_conn) if own else dsn_or_conn
    try:
        with conn.transaction():
            conn.execute("SET LOCAL client_min_messages = warning")
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            for name in SQL_FILES:
                conn.execute(resources.files("quipu.sql").joinpath(name).read_text())
            if app_role:
                conn.execute("SELECT quipu.grant_app(%s)", (app_role,))
            row = conn.execute("SELECT value FROM quipu.meta WHERE key = 'version'").fetchone()
            version = row["value"] if isinstance(row, dict) else row[0]   # any row factory
        return version
    finally:
        if own:
            conn.close()
