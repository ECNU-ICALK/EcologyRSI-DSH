"""Append-only SQLite ledger with a hash chain and a sealed-exposure registry.

Each event stores its run, kind, UTC time and JSON body. ``hash`` chains the
event to its predecessor (``sha256(prev + canonical event)``), so ``verify``
detects any edited, removed or reordered row. The ``exposures`` table is the
one place that records which method has seen which sealed partition; its
primary key makes "evaluate once" atomic across processes.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .canonical import canonical_json, jsonable

SCHEMA_VERSION = "ecogym.ledger/1"
_GENESIS = "0" * 64
_INIT_LOCK = threading.Lock()
_INITIALIZED: set[tuple[str, int, int]] = set()
_SQLITE_CHUNK = 400

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    at TEXT NOT NULL,
    body TEXT NOT NULL,
    prev TEXT NOT NULL,
    hash TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS events_by_run ON events (run_id, seq);
CREATE INDEX IF NOT EXISTS events_by_kind ON events (kind, seq);
CREATE INDEX IF NOT EXISTS episodes_by_evolution ON events (
    json_extract(body, '$.context.evolution'), json_extract(body, '$.context.generation'), seq
) WHERE kind = 'episode_started';
CREATE TABLE IF NOT EXISTS exposures (
    key TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    stage TEXT NOT NULL,
    method TEXT NOT NULL,
    run_id TEXT NOT NULL,
    at TEXT NOT NULL
);
"""


class LedgerError(RuntimeError):
    """The ledger is corrupt or an append was refused."""


class LedgerConflict(LedgerError):
    """A conditional append (``after``) found events of the run newer than the caller had read."""


@dataclass(frozen=True, slots=True)
class Event:
    seq: int
    run_id: str
    kind: str
    at: str
    body: dict[str, Any]
    hash: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _event_hash(prev: str, run_id: str, kind: str, at: str, body: str) -> str:
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError) as error:
        raise LedgerError(f"corrupt event JSON body: {error}") from None
    material = prev + "\n" + canonical_json({"run_id": run_id, "kind": kind, "at": at, "body": parsed})
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _harden_sqlite_files(path: Path) -> None:
    """Enforce owner-only 0o600 permissions on SQLite DB and WAL/SHM/journal sidecars owned by current euid."""

    euid = os.geteuid() if hasattr(os, "geteuid") else None
    for candidate in (
        path,
        Path(f"{path}-wal"),
        Path(f"{path}-shm"),
        Path(f"{path}-journal"),
    ):
        try:
            info = os.lstat(candidate)
        except OSError:
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        if euid is not None and info.st_uid != euid:
            continue
        if stat.S_IMODE(info.st_mode) != 0o600:
            with suppress(OSError):
                os.chmod(candidate, 0o600)


class Ledger:
    """One SQLite file holding any number of runs."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._is_memory = str(path) == ":memory:"
        if not self._is_memory:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            create_flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            try:
                fd = os.open(self.path, create_flags, 0o600)
            except OSError:
                pass
            else:
                os.close(fd)
            self._harden_files()
        self._db = sqlite3.connect(self.path, isolation_level=None, timeout=30.0)
        self._db.execute("PRAGMA busy_timeout=30000")
        self._db.execute("PRAGMA synchronous=NORMAL")
        key = self._file_key()
        with _INIT_LOCK:
            ready = key is not None and key in _INITIALIZED
            if not ready:
                try:
                    self._db.execute("PRAGMA journal_mode=WAL")
                    self._db.executescript(_SCHEMA)
                    with self._transaction() as db:
                        db.execute("INSERT OR IGNORE INTO meta (key, value) VALUES ('schema', ?)", (SCHEMA_VERSION,))
                        row = db.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()
                    if row is None or row[0] != SCHEMA_VERSION:
                        raise LedgerError(
                            f"{self.path} uses ledger schema {row[0] if row else None}, expected {SCHEMA_VERSION}"
                        )
                except BaseException:
                    self._db.close()
                    self._harden_files()
                    raise
                new_key = self._file_key()
                if new_key is not None:
                    _INITIALIZED.add(new_key)
        self._harden_files()

    def _harden_files(self) -> None:
        if not self._is_memory:
            _harden_sqlite_files(self.path)

    def _file_key(self) -> tuple[str, int, int] | None:
        if self._is_memory:
            return None
        try:
            info = os.stat(self.path)
            return (str(self.path.resolve()), info.st_dev, info.st_ino)
        except OSError:
            return None

    def checkpoint(self, mode: str = "PASSIVE") -> tuple[int, int, int]:
        """Run a SQLite WAL checkpoint and keep DB/WAL/SHM permissions locked to 0o600."""

        mode_norm = str(mode).upper()
        if mode_norm not in ("PASSIVE", "FULL", "RESTART", "TRUNCATE"):
            raise ValueError(f"unsupported WAL checkpoint mode {mode!r}")
        try:
            row = self._db.execute(f"PRAGMA wal_checkpoint({mode_norm})").fetchone()
        finally:
            self._harden_files()
        if row is None:
            return (0, 0, 0)
        return (int(row[0]), int(row[1]), int(row[2]))

    def close(self) -> None:
        try:
            self._harden_files()
        finally:
            try:
                self._db.close()
            finally:
                self._harden_files()

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield self._db
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        else:
            self._db.execute("COMMIT")
        finally:
            self._harden_files()

    def append(self, run_id: str, kind: str, body: Any, *, after: int | None = None) -> Event:
        """Append one event. ``after``: only if the run's newest event still has that sequence number
        (``LedgerConflict`` otherwise), so a decision taken on what one process read cannot interleave with
        another process's append; checked and written in one transaction."""

        text = canonical_json(jsonable(body))
        at = _now()
        with self._transaction() as db:
            if after is not None:
                newest = int(db.execute("SELECT COALESCE(MAX(seq), 0) FROM events WHERE run_id = ?",
                                        (run_id,)).fetchone()[0])
                if newest != after:
                    raise LedgerConflict(f"{run_id} changed meanwhile (newest event {newest}, expected {after})")
            row = db.execute("SELECT hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
            prev = row[0] if row else _GENESIS
            event_hash = _event_hash(prev, run_id, kind, at, text)
            cursor = db.execute(
                "INSERT INTO events (run_id, kind, at, body, prev, hash) VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, kind, at, text, prev, event_hash),
            )
            seq = int(cursor.lastrowid)
        return Event(seq, run_id, kind, at, json.loads(text), event_hash)

    def events(self, run_id: str | None = None, kind: str | None = None) -> list[Event]:
        query = "SELECT seq, run_id, kind, at, body, hash FROM events"
        clauses, values = [], []
        if run_id is not None:
            clauses.append("run_id = ?")
            values.append(run_id)
        if kind is not None:
            clauses.append("kind = ?")
            values.append(kind)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY seq"
        return [
            Event(seq, run, event_kind, at, json.loads(body), event_hash)
            for seq, run, event_kind, at, body, event_hash in self._db.execute(query, values)
        ]

    def first(self, run_id: str) -> Event | None:
        """The run's first event, without reading the rest."""

        row = self._db.execute("SELECT seq, run_id, kind, at, body, hash FROM events WHERE run_id = ? ORDER BY seq "
                               "LIMIT 1", (run_id,)).fetchone()
        return None if row is None else Event(row[0], row[1], row[2], row[3], json.loads(row[4]), row[5])

    def evolution_episode_events(self, runs: Sequence[str], *, kinds: Sequence[str],
                                 generation: int | None = None) -> list[Event]:
        """Read the requested events of episodes belonging to the selected evolution runs."""

        unique_runs = list(dict.fromkeys(runs))
        unique_kinds = list(dict.fromkeys(kinds))
        if not unique_runs or not unique_kinds:
            return []
        kind_args = ", ".join("?" for _ in unique_kinds)
        filters = "" if generation is None else " AND json_extract(start.body, '$.context.generation') = ?"
        chunk_size = max(1, _SQLITE_CHUNK - len(unique_kinds) - (1 if generation is not None else 0))
        events: list[Event] = []
        for offset in range(0, len(unique_runs), chunk_size):
            chunk = unique_runs[offset : offset + chunk_size]
            run_args = ", ".join("?" for _ in chunk)
            args = (*chunk, *unique_kinds) if generation is None else (*chunk, *unique_kinds, generation)
            rows = self._db.execute(
                "SELECT event.seq, event.run_id, event.kind, event.at, event.body, event.hash "
                "FROM events AS start JOIN events AS event ON event.run_id = start.run_id "
                "WHERE start.kind = 'episode_started' "
                f"AND json_extract(start.body, '$.context.evolution') IN ({run_args}) "
                f"AND event.kind IN ({kind_args}){filters} ORDER BY event.seq", args)
            events.extend(Event(seq, run_id, kind, at, json.loads(body), event_hash)
                          for seq, run_id, kind, at, body, event_hash in rows)
        if len(unique_runs) > chunk_size:
            events.sort(key=lambda item: item.seq)
        return events

    def events_by_runs(self, run_ids: Sequence[str], *, kinds: Sequence[str] | None = None) -> dict[str, list[Event]]:
        """Batch-read events for many runs in chunked queries (avoids N+1 queries)."""

        unique = list(dict.fromkeys(run_ids))
        grouped: dict[str, list[Event]] = {run_id: [] for run_id in unique}
        if not unique or (kinds is not None and not kinds):
            return grouped
        kind_clause = ""
        kind_args: tuple[str, ...] = ()
        if kinds is not None:
            unique_kinds = list(dict.fromkeys(kinds))
            kind_clause = f" AND kind IN ({', '.join('?' for _ in unique_kinds)})"
            kind_args = tuple(unique_kinds)
        chunk_size = max(1, _SQLITE_CHUNK - len(kind_args))
        for offset in range(0, len(unique), chunk_size):
            chunk = unique[offset : offset + chunk_size]
            placeholders = ", ".join("?" for _ in chunk)
            rows = self._db.execute(
                f"SELECT seq, run_id, kind, at, body, hash FROM events "
                f"WHERE run_id IN ({placeholders}){kind_clause} ORDER BY seq",
                (*chunk, *kind_args),
            )
            for seq, run_id, kind, at, body, event_hash in rows:
                grouped[run_id].append(Event(seq, run_id, kind, at, json.loads(body), event_hash))
        return grouped

    def events_since(self, seq: int) -> list[Event]:
        """All events with sequence number strictly greater than ``seq``, in order."""

        rows = self._db.execute(
            "SELECT seq, run_id, kind, at, body, hash FROM events WHERE seq > ? ORDER BY seq",
            (int(seq),),
        )
        return [Event(s, run_id, kind, at, json.loads(body), event_hash)
                for s, run_id, kind, at, body, event_hash in rows]

    def last_seq(self) -> int:
        """The sequence number of the newest event (0 for an empty ledger)."""

        return int(self._db.execute("SELECT COALESCE(MAX(seq), 0) FROM events").fetchone()[0])

    def tip(self) -> tuple[int, str]:
        """``(seq, hash)`` of the newest event, or ``(0, '')`` for an empty ledger."""

        row = self._db.execute("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        return (0, "") if row is None else (int(row[0]), str(row[1]))

    def hash_at(self, seq: int) -> str | None:
        """The stored hash of event ``seq``, or ``None`` when no row has that sequence number."""

        row = self._db.execute("SELECT hash FROM events WHERE seq = ?", (int(seq),)).fetchone()
        return None if row is None else str(row[0])

    def runs(self, first: str | None = None) -> list[str]:
        """Run ids in order of their first event; ``first`` keeps runs whose first event has that kind."""

        rows = self._db.execute(
            "SELECT e.run_id, e.kind FROM events e JOIN (SELECT run_id, MIN(seq) AS seq FROM events GROUP BY run_id) f "
            "ON e.seq = f.seq ORDER BY e.seq"
        )
        return [run_id for run_id, kind in rows if first is None or kind == first]

    def verify(self) -> int:
        """Re-derive the hash chain and check that no row was removed; return the number of events checked.

        A chain recomputed after rows were deleted is consistent again, so the hashes alone miss it. Sequence
        numbers do not: ``AUTOINCREMENT`` never reuses one, and an append that rolls back leaves no gap, so a
        missing number is a removed row (the newest ones too: ``sqlite_sequence`` keeps the highest ever used).
        On 2026-11-30 the live ledger had lost 4,065 of 33,381 events that way and its chain still verified."""

        prev = _GENESIS
        count = 0
        expected = 1
        missing: list[tuple[int, int]] = []  # first and last sequence number of each run of removed rows
        self._db.execute("BEGIN")
        try:
            for seq, run_id, kind, at, body, stored_prev, stored_hash in self._db.execute(
                "SELECT seq, run_id, kind, at, body, prev, hash FROM events ORDER BY seq"
            ):
                if stored_prev != prev or _event_hash(prev, run_id, kind, at, body) != stored_hash:
                    raise LedgerError(f"ledger hash chain is broken at event {seq}")
                if seq < expected:
                    raise LedgerError(f"ledger has non-monotonic sequence number {seq} (expected >= {expected})")
                if seq != expected:
                    missing.append((expected, seq - 1))
                prev = stored_hash
                count += 1
                expected = seq + 1
            row = self._db.execute("SELECT seq FROM sqlite_sequence WHERE name = 'events'").fetchone()
        finally:
            self._db.execute("COMMIT")
            self._harden_files()
        if row is not None and int(row[0]) >= expected:
            missing.append((expected, int(row[0])))
        if missing:
            removed = sum(last - first + 1 for first, last in missing)
            shown = ", ".join(f"{first}" if first == last else f"{first}-{last}" for first, last in missing[:5])
            raise LedgerError(f"{removed} events were removed from the ledger (sequence numbers {shown}"
                              f"{', …' if len(missing) > 5 else ''}; {len(missing)} gaps); the {count} left chain "
                              "correctly, so the chain was recomputed after the removal")
        return count

    def claim_exposure(self, key: str, *, task: str, stage: str, method: str, run_id: str) -> bool:
        """Record a sealed exposure; False if this key was already claimed."""

        try:
            with self._transaction() as db:
                db.execute(
                    "INSERT INTO exposures (key, task, stage, method, run_id, at) VALUES (?, ?, ?, ?, ?, ?)",
                    (key, task, stage, method, run_id, _now()),
                )
        except sqlite3.IntegrityError:
            return False
        return True

    def exposures(self, *, task: str | None = None, method: str | None = None) -> list[dict[str, str]]:
        rows = self._db.execute("SELECT key, task, stage, method, run_id, at FROM exposures ORDER BY at")
        result = [
            dict(zip(("key", "task", "stage", "method", "run_id", "at"), row, strict=True)) for row in rows
        ]
        return [
            item
            for item in result
            if (task is None or item["task"] == task) and (method is None or item["method"] == method)
        ]


__all__ = ["SCHEMA_VERSION", "Event", "Ledger", "LedgerConflict", "LedgerError"]
