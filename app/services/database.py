import os
import sqlite3
from pathlib import Path
from app.config import DATABASE_URL

DB_PATH = Path(os.getenv("DATABASE_PATH", "data/app.db"))


def connect():
    if DATABASE_URL.startswith(("postgres://", "postgresql://")):
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError("DATABASE_URL requires psycopg[binary]") from exc
        connection = psycopg.connect(DATABASE_URL, row_factory=dict_row)
        connection.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password_hash TEXT NOT NULL, created_at TIMESTAMPTZ DEFAULT NOW())")
        connection.execute("CREATE TABLE IF NOT EXISTS documents (document_id TEXT PRIMARY KEY, username TEXT NOT NULL, filename TEXT NOT NULL, created_at TIMESTAMPTZ DEFAULT NOW())")
        connection.execute("CREATE TABLE IF NOT EXISTS conversations (id BIGSERIAL PRIMARY KEY, username TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL, created_at TIMESTAMPTZ DEFAULT NOW())")
        connection.commit()
        return _PostgresConnection(connection)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password_hash TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
    connection.execute("CREATE TABLE IF NOT EXISTS documents (document_id TEXT PRIMARY KEY, username TEXT NOT NULL, filename TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
    connection.execute("CREATE TABLE IF NOT EXISTS conversations (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
    connection.commit()
    return connection


class _PostgresConnection:
    def __init__(self, connection):
        self._connection = connection

    def execute(self, query, parameters=()):
        return self._connection.execute(query.replace("?", "%s"), parameters)

    def commit(self):
        self._connection.commit()

    def __enter__(self):
        self._connection.__enter__()
        return self

    def __exit__(self, *args):
        return self._connection.__exit__(*args)
