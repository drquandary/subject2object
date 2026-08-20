"""SQLite store for pipeline state.

The schema is intentionally identical to the one produced by the original study
(`semantic_networks.db`), so an existing database from that run can be opened by
this framework and carried forward from any stage. Two provenance tables are
added; they are additive and do not disturb the original three.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    response_id   INTEGER PRIMARY KEY,
    response_text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    response_id         INTEGER NOT NULL,
    bootstrap_run       INTEGER NOT NULL,
    network_type        TEXT NOT NULL
        CHECK(network_type IN ('emotional', 'sensory', 'conceptual')),
    status              TEXT,
    node_jaccard        REAL,
    edge_jaccard        REAL,
    label_agreement     REAL,
    overall_consistency REAL,
    FOREIGN KEY (response_id) REFERENCES responses(response_id),
    UNIQUE(response_id, bootstrap_run, network_type)
);

CREATE TABLE IF NOT EXISTS relationships (
    relationship_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL,
    node_1          TEXT NOT NULL,
    node_2          TEXT NOT NULL,
    edge_label      TEXT,
    edge_context    TEXT,
    edge_full       TEXT,
    context_text    TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

-- provenance (additive)
CREATE TABLE IF NOT EXISTS stage_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT NOT NULL,
    stage        TEXT NOT NULL,
    status       TEXT NOT NULL,
    started_at   TEXT,
    finished_at  TEXT,
    config_hash  TEXT,
    detail       TEXT
);

CREATE TABLE IF NOT EXISTS call_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        INTEGER,
    provider      TEXT,
    model         TEXT,
    temperature   REAL,
    max_tokens    INTEGER,
    base_url      TEXT,
    attempt       INTEGER,
    latency_ms    INTEGER,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    error         TEXT
);

CREATE INDEX IF NOT EXISTS ix_runs_lookup
    ON runs(response_id, network_type, bootstrap_run);
CREATE INDEX IF NOT EXISTS ix_rel_run ON relationships(run_id);
"""


class Store:
    """Thin, explicit wrapper. No ORM: the schema is part of the published record."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # SQLite connections cannot cross threads, and the extraction stage runs
        # a thread pool, so each thread gets its own connection. A single write
        # lock serializes commits, which is correct for SQLite anyway.
        self._local = threading.local()
        self._write_lock = threading.Lock()
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    @property
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=30000")
            self._local.conn = conn
        return conn

    # ----------------------------------------------------------------- misc
    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._conn
        with self._write_lock:
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return self._conn.execute(sql, tuple(params)).fetchall()

    # ------------------------------------------------------------ responses
    def add_responses(self, rows: Iterable[tuple[int, str]]) -> int:
        with self.tx() as c:
            c.executemany(
                "INSERT OR REPLACE INTO responses(response_id, response_text) VALUES (?, ?)",
                list(rows),
            )
        return self.count("responses")

    def responses(self) -> list[sqlite3.Row]:
        return self.query("SELECT response_id, response_text FROM responses ORDER BY response_id")

    # ----------------------------------------------------------------- runs
    def completed_runs(self) -> set[tuple[int, int, str]]:
        """Keys already extracted successfully — the basis for resuming."""
        rows = self.query(
            "SELECT response_id, bootstrap_run, network_type FROM runs WHERE status = 'success'"
        )
        return {(r["response_id"], r["bootstrap_run"], r["network_type"]) for r in rows}

    def record_run(
        self,
        response_id: int,
        bootstrap_run: int,
        network_type: str,
        status: str,
        relationships: list[dict[str, Any]],
    ) -> int:
        with self.tx() as c:
            cur = c.execute(
                """INSERT INTO runs(response_id, bootstrap_run, network_type, status)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(response_id, bootstrap_run, network_type)
                   DO UPDATE SET status = excluded.status""",
                (response_id, bootstrap_run, network_type, status),
            )
            run_id = cur.lastrowid
            if not run_id:
                run_id = c.execute(
                    """SELECT run_id FROM runs
                       WHERE response_id=? AND bootstrap_run=? AND network_type=?""",
                    (response_id, bootstrap_run, network_type),
                ).fetchone()["run_id"]
            c.execute("DELETE FROM relationships WHERE run_id = ?", (run_id,))
            c.executemany(
                """INSERT INTO relationships
                   (run_id, node_1, node_2, edge_label, edge_context, edge_full, context_text)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        run_id,
                        r["node_1"],
                        r["node_2"],
                        r.get("edge_label"),
                        r.get("edge_context"),
                        r.get("edge_full"),
                        r.get("context_text"),
                    )
                    for r in relationships
                ],
            )
        return run_id

    def log_call(self, **kw: Any) -> None:
        cols = ", ".join(kw)
        marks = ", ".join("?" for _ in kw)
        with self.tx() as c:
            c.execute(f"INSERT INTO call_log({cols}) VALUES ({marks})", tuple(kw.values()))

    def log_stage(self, **kw: Any) -> None:
        if isinstance(kw.get("detail"), (dict, list)):
            kw["detail"] = json.dumps(kw["detail"], default=str)
        cols = ", ".join(kw)
        marks = ", ".join("?" for _ in kw)
        with self.tx() as c:
            c.execute(f"INSERT INTO stage_log({cols}) VALUES ({marks})", tuple(kw.values()))

    def count(self, table: str) -> int:
        if table not in {"responses", "runs", "relationships", "stage_log", "call_log"}:
            raise ValueError(f"unknown table {table!r}")
        return self.query(f"SELECT COUNT(*) AS n FROM {table}")[0]["n"]
