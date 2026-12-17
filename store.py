"""SQLite binary-tree store for Aura.

Uses Hermes's official ``plugins.plugin_storage.plugin_db("aura")`` (WAL mode,
profile-scoped under ``<HERMES_HOME>/plugin-data/aura/data.db``) with a clean
direct-path fallback for standalone tests/CLI. Zero files outside SQLite.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .config import AuraConfig, PLUGIN_NAME, parse_editable_overrides, resolve_config
from .extract import (
    RoleSegment,
    TurnProjection,
    clean_text,
    extract_anchors,
    format_date,
    merge_nodes,
    one_line,
    project_turn,
    render_preview_rows,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 4
_HIDDEN_SESSION_SOURCES = frozenset({"subagent", "kanban", "tool"})
_NON_HUMAN_USER_DISPLAY_KINDS = frozenset({"hidden", "failed_turn", "content_refused", "async_delegation_complete"})

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_cursors (
    session_id TEXT PRIMARY KEY,
    last_row_id INTEGER NOT NULL DEFAULT 0,
    last_timestamp REAL NOT NULL DEFAULT 0.0,
    updated_at REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS session_states (
    session_id TEXT PRIMARY KEY,
    start_leaf INTEGER NOT NULL,
    snapshot TEXT,
    updated_at REAL NOT NULL,
    seq INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_session_states_seq ON session_states (seq DESC);

CREATE TABLE IF NOT EXISTS nodes (
    level INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    lo_leaf INTEGER NOT NULL,
    hi_leaf INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    lo_msg_id INTEGER NOT NULL,
    hi_msg_id INTEGER NOT NULL,
    ts_start REAL NOT NULL DEFAULT 0.0,
    ts_end REAL NOT NULL DEFAULT 0.0,
    digest TEXT NOT NULL,
    anchor_index_json TEXT NOT NULL,
    reduced_summary TEXT,
    reduced_source TEXT,
    reduce_due INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL DEFAULT 0.0,
    anchor_uid TEXT,
    PRIMARY KEY (level, idx)
);

CREATE INDEX IF NOT EXISTS idx_nodes_leaves ON nodes (lo_leaf, hi_leaf);
CREATE INDEX IF NOT EXISTS idx_nodes_reduce_due ON nodes (reduce_due, level, idx);

CREATE TABLE IF NOT EXISTS segments (
    seg_id INTEGER PRIMARY KEY AUTOINCREMENT,
    leaf_idx INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    msg_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    timestamp REAL NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_segments_leaf ON segments (leaf_idx);
CREATE INDEX IF NOT EXISTS idx_segments_session_msg ON segments (session_id, msg_id);

CREATE TABLE IF NOT EXISTS ingested_uids (
    msg_uid TEXT PRIMARY KEY,
    leaf_idx INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    msg_id INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ingested_uids_leaf ON ingested_uids (leaf_idx);
"""


_UNREDUCED_FRONTIER_SUBTREE_CTE = """
WITH RECURSIVE subtree(level, idx) AS (
    SELECT CAST(json_extract(fp.value, '$[0]') AS INTEGER),
           CAST(json_extract(fp.value, '$[1]') AS INTEGER)
    FROM meta, json_each(meta.value) AS fp
    WHERE meta.key = 'frontier_parts'
      AND CAST(json_extract(fp.value, '$[0]') AS INTEGER) >= 1
    UNION
    SELECT s.level - 1, 2 * s.idx
    FROM subtree s
    JOIN nodes p ON p.level = s.level AND p.idx = s.idx
    WHERE s.level > 1 AND p.reduced_summary IS NULL
    UNION
    SELECT s.level - 1, 2 * s.idx + 1
    FROM subtree s
    JOIN nodes p ON p.level = s.level AND p.idx = s.idx
    WHERE s.level > 1 AND p.reduced_summary IS NULL
)
"""


def _sql_regexp(pattern: Optional[str], text: Optional[str]) -> int:
    if not pattern or text is None:
        return 0
    try:
        # Python's stdlib re.compile() already maintains an internal 512-entry cache.
        return 1 if re.compile(str(pattern), re.IGNORECASE).search(str(text)) else 0
    except re.error:
        return 0


def _configure_sqlite_conn(conn: sqlite3.Connection, *, db_label: str = "aura/data.db") -> sqlite3.Connection:
    """Apply Hermes's public SQLite PRAGMA/WAL stack (WAL-reset gate, macOS fullfsync barriers, busy_timeout)
    and register SQLite helper functions (deterministic ``regexp``).
    """
    conn.execute("PRAGMA busy_timeout = 5000")
    try:
        from sqlite_support import apply_database_pragmas, apply_wal_with_fallback

        apply_wal_with_fallback(conn, db_label=db_label)
        apply_database_pragmas(conn, db_label=db_label)
    except Exception:
        try:
            conn.execute("PRAGMA journal_mode = WAL")
        except sqlite3.DatabaseError:
            pass
    conn.execute("PRAGMA foreign_keys = ON")
    conn.create_function("regexp", 2, _sql_regexp, deterministic=True)
    return conn


def _open_sqlite(db_path: Optional[Path] = None, *, hermes_home: Optional[str | Path] = None) -> tuple[sqlite3.Connection, Path]:
    """Open Aura's profile-scoped SQLite database via Hermes's ``plugin_db`` / ``sqlite_support``."""
    if db_path is not None:
        target = Path(db_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target), timeout=5.0, check_same_thread=False)
        return _configure_sqlite_conn(conn, db_label=target.name), target

    if hermes_home is not None:
        target = Path(hermes_home) / "plugin-data" / PLUGIN_NAME / "data.db"
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target), timeout=5.0, check_same_thread=False)
        return _configure_sqlite_conn(conn, db_label=f"plugin-data/{PLUGIN_NAME}/data.db"), target

    try:
        from plugins.plugin_storage import plugin_data_dir, plugin_db

        conn = plugin_db(PLUGIN_NAME)
        conn.create_function("regexp", 2, _sql_regexp, deterministic=True)
        return conn, plugin_data_dir(PLUGIN_NAME) / "data.db"
    except Exception:
        from pathlib import Path as _Path
        import os as _os

        home = _Path(_os.environ.get("HERMES_HOME") or (_Path.home() / ".hermes"))
        target = home / "plugin-data" / PLUGIN_NAME / "data.db"
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target), timeout=5.0, check_same_thread=False)
        return _configure_sqlite_conn(conn, db_label=f"plugin-data/{PLUGIN_NAME}/data.db"), target


def _fts_query_safe(query: str) -> str:
    """Turn arbitrary user/agent query prose into a safe SQLite FTS5 MATCH expression."""
    raw = (query or "").strip()
    if not raw:
        return ""
    tokens = re.findall(r"[A-Za-z0-9_./:#-]+", raw)
    cleaned: list[str] = []
    for tok in tokens:
        if tok.upper() in {"AND", "OR", "NOT", "NEAR"}:
            continue
        escaped = tok.replace('"', '""')
        cleaned.append(f'"{escaped}"')
    if not cleaned:
        return ""
    return " ".join(cleaned)


def _fts_or_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_./:#-]+", (query or "").strip())
    cleaned = [
        f'"{t.replace(chr(34), chr(34) * 2)}"'
        for t in tokens
        if t.upper() not in {"AND", "OR", "NOT", "NEAR"}
    ]
    return " OR ".join(cleaned)


@dataclass(frozen=True)
class TreeNode:
    """In-memory snapshot of one binary-tree node ``(level, idx)``."""

    level: int
    idx: int
    lo_leaf: int
    hi_leaf: int
    session_id: str
    lo_msg_id: int
    hi_msg_id: int
    ts_start: float
    ts_end: float
    digest: str
    anchor_index: dict[str, Any]
    reduced_summary: Optional[str]
    reduced_source: Optional[str]
    reduce_due: bool

    @property
    def span(self) -> int:
        return self.hi_leaf - self.lo_leaf + 1

    @property
    def display_text(self) -> str:
        return self.reduced_summary if self.reduced_summary else self.digest

    def render_line(self) -> str:
        """Render one frontier line with programmatic ID, date, summary, and exact anchors."""
        d1 = format_date(self.ts_start)
        d2 = format_date(self.ts_end)
        date_tag = d1 if d1 == d2 or d2 == "unknown" else f"{d1}..{d2}"
        anchors = list(self.anchor_index.get("anchors") or [])
        files = list(self.anchor_index.get("files") or [])
        tag_items: list[str] = []
        for item in anchors[:4]:
            if item not in self.display_text:
                tag_items.append(item)
        for f in files[:2]:
            if f not in self.display_text and f not in tag_items:
                tag_items.append(f)
        suffix = f" [anchors: {', '.join(tag_items)}]" if tag_items else ""
        src_mark = ""
        if self.reduced_source == "main":
            src_mark = "*"
        elif self.reduced_source == "aux":
            src_mark = "~"
        return f"L{self.level}:{self.idx} ({self.lo_leaf}+{self.span}{src_mark} {date_tag}) | {self.display_text}{suffix}"

    def line_bytes(self) -> int:
        return len(self.render_line().encode("utf-8")) + 1


def _row_field(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def _is_compaction_summary_row(row: Any) -> bool:
    """True for Hermes compaction handoffs (structured flag or defensive legacy banner prefix)."""
    if bool(_row_field(row, "compressed_summary", False)) or bool(_row_field(row, "_compressed_summary", False)):
        return True
    raw = _row_field(row, "content", "")
    if isinstance(raw, str) and raw.lstrip().startswith(("[CONTEXT COMPACTION", "[CONTEXT SUMMARY]:")):
        return True
    return False


def _is_model_only_or_hidden(row: Any) -> bool:
    dk = str(_row_field(row, "display_kind", "") or "").strip().lower()
    if dk == "hidden":
        return True
    dm = _row_field(row, "display_metadata", None)
    return isinstance(dm, Mapping) and bool(dm.get("model_only"))


def group_message_turns(messages: Sequence[Mapping[str, Any]]) -> list[list[dict[str, Any]]]:
    """Partition an in-memory Hermes message list into logical user turns (used ONLY when persistence is absent).

    Respects Hermes message metadata (``_compressed_summary``, ``display_kind``,
    ``display_metadata.model_only``, ``_row_id``, ``message_uid``) rather than naive role checks.
    """
    turns: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            continue
        if _is_compaction_summary_row(msg) or _is_model_only_or_hidden(msg):
            continue
        role = str(msg.get("role") or "").strip().lower()
        if role == "system":
            continue
        if role == "user":
            dk = str(msg.get("display_kind") or "").strip().lower()
            if dk in _NON_HUMAN_USER_DISPLAY_KINDS:
                continue
            if current:
                turns.append(current)
            enriched = dict(msg)
            if "id" not in enriched:
                raw_rid = enriched.get("_row_id")
                enriched["id"] = int(raw_rid) if isinstance(raw_rid, int) and not isinstance(raw_rid, bool) and raw_rid > 0 else (idx + 1)
            current = [enriched]
        elif current:
            enriched = dict(msg)
            if "id" not in enriched:
                raw_rid = enriched.get("_row_id")
                enriched["id"] = int(raw_rid) if isinstance(raw_rid, int) and not isinstance(raw_rid, bool) and raw_rid > 0 else (idx + 1)
            current.append(enriched)
    if current:
        turns.append(current)
    return turns


_NON_PRIMARY_AGENT_CONTEXTS = frozenset({"cron", "subagent", "flush"})


def is_non_primary_turn(agent_context: str = "primary") -> bool:
    """True when running inside a non-primary Hermes execution (subagent, detached fork, cron, hidden source).

    Uses Hermes's public ``hermes_cli.plugin_session`` and ``cron.execution_identity``
    APIs so both ``AuraMemoryProvider`` and ``AuraContextEngine`` enforce the exact same
    isolation boundary without improvised prompt-string matching.
    """
    if str(agent_context or "primary").strip().lower() in _NON_PRIMARY_AGENT_CONTEXTS:
        return True
    try:
        from hermes_cli.plugin_session import fork_origin, in_delegated_child, session_source

        if in_delegated_child():
            return True
        if fork_origin():
            return True
        if str(session_source() or "").strip().lower() in _HIDDEN_SESSION_SOURCES:
            return True
    except Exception:
        pass
    try:
        from cron.execution_identity import current_cron_execution

        if current_cron_execution() is not None:
            return True
    except Exception:
        pass
    return False


class AuraStore:
    """Thread-safe SQLite store for Aura's binary memory tree, frontier, and Porter FTS5 index."""

    def __init__(
        self,
        *,
        db_path: Optional[Path] = None,
        hermes_home: Optional[str | Path] = None,
        config: Optional[AuraConfig] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._hermes_home = Path(hermes_home) if hermes_home is not None else None
        self._conn, self.db_path = _open_sqlite(db_path=db_path, hermes_home=hermes_home)
        self._fts_enabled = False
        self._init_schema()
        self._config_override = config

    def _migrate_v1_if_needed(self) -> bool:
        """Atomically migrate v1 column names (vcc_*/nap_*) to v2 (digest/anchor_index/reduced_*)."""
        existing = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='nodes'"
        ).fetchone()
        if existing is None:
            return False
        cols = {str(r[1]) for r in self._conn.execute("PRAGMA table_info(nodes)").fetchall()}
        renames = (
            ("vcc_text", "digest"),
            ("vcc_index_json", "anchor_index_json"),
            ("nap_summary", "reduced_summary"),
            ("nap_source", "reduced_source"),
            ("nap_due", "reduce_due"),
        )
        migrated = False
        for old_col, new_col in renames:
            if old_col in cols and new_col not in cols:
                self._conn.execute(f"ALTER TABLE nodes RENAME COLUMN {old_col} TO {new_col}")
                migrated = True
        if migrated:
            self._conn.execute("DROP INDEX IF EXISTS idx_nodes_nap_due")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_reduce_due ON nodes (reduce_due, level, idx)")
        return migrated

    def _migrate_v2_if_needed(self) -> None:
        """Additively migrate v2 databases to v3 (logical ``message_uid`` identity on leaves and ingested rows)."""
        existing = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='nodes'"
        ).fetchone()
        if existing is None:
            return
        cols = {str(r[1]) for r in self._conn.execute("PRAGMA table_info(nodes)").fetchall()}
        if "anchor_uid" not in cols:
            self._conn.execute("ALTER TABLE nodes ADD COLUMN anchor_uid TEXT")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_nodes_anchor_uid ON nodes (anchor_uid) "
            "WHERE level = 0 AND anchor_uid IS NOT NULL"
        )

    def _migrate_v3_session_states_if_needed(self) -> None:
        """Additively migrate legacy ``meta`` ``session_state:*`` keys into normalized ``session_states``."""
        legacy_rows = self._conn.execute(
            "SELECT key, value FROM meta WHERE key LIKE 'session_state:%' OR key LIKE 'session_start_leaf:%'"
        ).fetchall()
        if not legacy_rows:
            return
        raw_order = self._get_meta("session_state_order", "[]")
        try:
            order_list = [str(s) for s in json.loads(raw_order) if isinstance(s, str)]
        except Exception:
            order_list = []
        order_rank = {sid: i + 1 for i, sid in enumerate(order_list)}
        next_seq = max(order_rank.values(), default=0)
        now = time.time()
        migrated_sids: set[str] = set()
        for k, v in legacy_rows:
            ks = str(k)
            if ks.startswith("session_state:"):
                sid = ks[len("session_state:") :]
                if not sid:
                    continue
                try:
                    obj = json.loads(str(v))
                except Exception:
                    continue
                if isinstance(obj, dict) and "start_leaf" in obj:
                    seq = order_rank.get(sid)
                    if seq is None:
                        next_seq += 1
                        seq = next_seq
                    snap = str(obj["snapshot"]) if obj.get("snapshot") is not None else None
                    self._conn.execute(
                        "INSERT OR IGNORE INTO session_states(session_id, start_leaf, snapshot, updated_at, seq) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (sid, max(0, int(obj["start_leaf"])), snap, now, seq),
                    )
                    migrated_sids.add(sid)
        for k, v in legacy_rows:
            ks = str(k)
            if ks.startswith("session_start_leaf:"):
                sid = ks[len("session_start_leaf:") :]
                if not sid or sid in migrated_sids:
                    continue
                try:
                    sl = max(0, int(str(v)))
                except ValueError:
                    sl = 0
                snap_row = self._conn.execute(
                    "SELECT value FROM meta WHERE key = ?",
                    (f"session_snapshot:{sid}",),
                ).fetchone()
                snap = str(snap_row[0]) if snap_row is not None else None
                next_seq += 1
                self._conn.execute(
                    "INSERT OR IGNORE INTO session_states(session_id, start_leaf, snapshot, updated_at, seq) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (sid, sl, snap, now, next_seq),
                )
        self._conn.execute(
            "DELETE FROM meta WHERE key = 'session_state_order' "
            "OR key LIKE 'session_state:%' OR key LIKE 'session_start_leaf:%' OR key LIKE 'session_snapshot:%'"
        )

    def _init_schema(self) -> None:
        with self._lock:
            migrated = self._migrate_v1_if_needed()
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_v2_if_needed()
            self._migrate_v3_session_states_if_needed()
            rebuild_nodes_fts = migrated
            try:
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
                        text,
                        tokenize='porter unicode61'
                    )
                    """
                )
                fts_exists = self._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='nodes_fts'"
                ).fetchone()
                if fts_exists is not None:
                    fts_cols = {str(r[1]) for r in self._conn.execute("PRAGMA table_info(nodes_fts)").fetchall()}
                    if "vcc_text" in fts_cols or "nap_summary" in fts_cols or "digest" not in fts_cols:
                        self._conn.execute("DROP TABLE IF EXISTS nodes_fts")
                        rebuild_nodes_fts = True
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
                        node_key UNINDEXED,
                        digest,
                        reduced_summary,
                        anchors_text,
                        tokenize='porter unicode61'
                    )
                    """
                )
                self._fts_enabled = True
            except sqlite3.DatabaseError as exc:
                logger.warning("Aura FTS5 porter unavailable (%s); falling back to LIKE/regex recall", exc)
                self._fts_enabled = False
            if rebuild_nodes_fts and self._fts_enabled:
                rows = self._conn.execute(
                    """
                    SELECT level, idx, lo_leaf, hi_leaf, session_id, lo_msg_id, hi_msg_id,
                           ts_start, ts_end, digest, anchor_index_json, reduced_summary, reduced_source, reduce_due
                    FROM nodes
                    """
                ).fetchall()
                for row in rows:
                    self._sync_node_fts(self._row_to_node(row))
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(SCHEMA_VERSION),),
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('leaf_count', '0')"
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('frontier_parts', '[]')"
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # -- Meta & config helpers ------------------------------------------------

    def _get_meta(self, key: str, default: str = "") -> str:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row is not None else default

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def read_config_overrides(self) -> dict[str, Any]:
        with self._lock:
            raw = self._get_meta("config_overrides", "{}")
            try:
                data = json.loads(raw)
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}

    def write_config_overrides(self, values: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            current = self.read_config_overrides()
            non_null: dict[str, Any] = {}
            for k, v in values.items():
                if v is None:
                    current.pop(k, None)
                else:
                    non_null[k] = v
            parsed = parse_editable_overrides(non_null)
            current.update(parsed)
            self._set_meta("config_overrides", json.dumps(current, sort_keys=True))
            self._conn.commit()
            return current

    def config(self) -> AuraConfig:
        if self._config_override is not None:
            return self._config_override
        return resolve_config(db_overrides=self.read_config_overrides(), hermes_home=self._hermes_home)

    @property
    def leaf_count(self) -> int:
        with self._lock:
            try:
                return int(self._get_meta("leaf_count", "0"))
            except ValueError:
                return 0

    def get_frontier_parts(self) -> list[tuple[int, int]]:
        with self._lock:
            raw = self._get_meta("frontier_parts", "[]")
            try:
                parsed = json.loads(raw)
                return [(int(pair[0]), int(pair[1])) for pair in parsed if isinstance(pair, (list, tuple)) and len(pair) == 2]
            except Exception:
                return []

    def _save_frontier_parts(self, parts: Sequence[tuple[int, int]]) -> None:
        self._set_meta("frontier_parts", json.dumps([[lvl, idx] for lvl, idx in parts]))

    def get_session_cursor(self, session_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT last_row_id FROM session_cursors WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return int(row[0]) if row is not None else 0

    def _set_session_cursor(self, session_id: str, last_row_id: int, ts: float) -> None:
        self._conn.execute(
            """
            INSERT INTO session_cursors(session_id, last_row_id, last_timestamp, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                last_row_id = MAX(session_cursors.last_row_id, excluded.last_row_id),
                last_timestamp = MAX(session_cursors.last_timestamp, excluded.last_timestamp),
                updated_at = excluded.updated_at
            """,
            (session_id, int(last_row_id), float(ts), time.time()),
        )

    def get_session_state(self, session_id: str) -> Optional[dict[str, Any]]:
        """Return atomic per-session cache state ``{"start_leaf": int, "snapshot": str}``, or None."""
        if not session_id:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT start_leaf, snapshot FROM session_states WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is not None:
                return {
                    "start_leaf": int(row[0]),
                    "snapshot": str(row[1]) if row[1] is not None else None,
                }
            return None

    def set_session_state(
        self,
        session_id: str,
        start_leaf: int,
        snapshot: Optional[str],
        *,
        overwrite: bool = False,
        max_retained: int = 64,
    ) -> None:
        """Atomically persist ``(start_leaf, snapshot)`` for ``session_id`` with SQL anti-join LRU eviction."""
        if not session_id:
            return
        now = time.time()
        keep = max(1, int(max_retained))
        with self._lock:
            if overwrite:
                self._conn.execute(
                    """
                    INSERT INTO session_states(session_id, start_leaf, snapshot, updated_at, seq)
                    VALUES (?, ?, ?, ?, COALESCE((SELECT MAX(seq) FROM session_states), 0) + 1)
                    ON CONFLICT(session_id) DO UPDATE SET
                        start_leaf = excluded.start_leaf,
                        snapshot = excluded.snapshot,
                        updated_at = excluded.updated_at,
                        seq = excluded.seq
                    """,
                    (session_id, max(0, int(start_leaf)), snapshot, now),
                )
            else:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO session_states(session_id, start_leaf, snapshot, updated_at, seq)
                    VALUES (?, ?, ?, ?, COALESCE((SELECT MAX(seq) FROM session_states), 0) + 1)
                    """,
                    (session_id, max(0, int(start_leaf)), snapshot, now),
                )
            # Reclaim large KV-prefix snapshots beyond the newest ``keep`` sessions while
            # preserving structural ``start_leaf`` (S) forever so resuming old sessions keeps [0..S) disjoint.
            self._conn.execute(
                """
                UPDATE session_states
                SET snapshot = NULL
                WHERE snapshot IS NOT NULL
                  AND session_id NOT IN (
                      SELECT session_id FROM session_states ORDER BY seq DESC LIMIT ?
                  )
                """,
                (keep,),
            )
            self._conn.commit()

    def clear_session_state(self, session_id: str) -> None:
        """Delete persisted session boundary/snapshot state (used on explicit ``/reset``)."""
        if not session_id:
            return
        with self._lock:
            self._conn.execute("DELETE FROM session_states WHERE session_id = ?", (session_id,))
            self._conn.commit()

    def inherit_session_state(self, parent_session_id: str, child_session_id: str) -> Optional[dict[str, Any]]:
        """Atomically copy ``parent_session_id``'s ``(start_leaf, snapshot)`` onto ``child_session_id`` in SQL."""
        if not parent_session_id or not child_session_id or parent_session_id == child_session_id:
            return self.get_session_state(child_session_id)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO session_states(session_id, start_leaf, snapshot, updated_at, seq)
                SELECT ?, start_leaf, snapshot, ?, COALESCE((SELECT MAX(seq) FROM session_states), 0) + 1
                FROM session_states
                WHERE session_id = ?
                """,
                (child_session_id, time.time(), parent_session_id),
            )
            self._conn.commit()
            return self.get_session_state(child_session_id)

    def set_session_start_leaf(self, session_id: str, start_leaf: int, *, overwrite: bool = False) -> None:
        """Record the disjoint ``S`` boundary for ``session_id`` so ``compress()`` never duplicates ``[0..S)``."""
        if not session_id:
            return
        existing = self.get_session_state(session_id)
        if not overwrite and existing is not None:
            return
        snap = existing["snapshot"] if existing is not None else None
        self.set_session_state(session_id, start_leaf, snap, overwrite=True)

    def get_session_start_leaf(self, session_id: str) -> Optional[int]:
        """Return the ``[0..S)`` session-start boundary snapshotted into ``system_prompt_block()``, or None."""
        state = self.get_session_state(session_id)
        return int(state["start_leaf"]) if state is not None else None

    def get_session_snapshot(self, session_id: str) -> Optional[str]:
        """Return the persisted byte-stable ``[0..S)`` frontier snapshot for ``session_id``, if any."""
        state = self.get_session_state(session_id)
        if state is None:
            return None
        return state.get("snapshot")

    def highest_leaf_before_msg_id(self, session_id: str, before_msg_id: int) -> Optional[int]:
        """Return the highest ``L0`` leaf index for ``session_id`` whose ``lo_msg_id < before_msg_id``."""
        if not session_id or before_msg_id <= 0:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(idx) FROM nodes WHERE level = 0 AND session_id = ? AND lo_msg_id > 0 AND lo_msg_id < ?",
                (session_id, int(before_msg_id)),
            ).fetchone()
            return int(row[0]) if row is not None and row[0] is not None else None

    def find_earliest_leaf_by_uids(self, msg_uids: Sequence[str]) -> Optional[int]:
        """Return the earliest ``L0`` leaf index covering any of ``msg_uids`` via one ``UNION ALL`` + ``json_each`` query."""
        cleaned = list(dict.fromkeys(str(u).strip() for u in msg_uids if isinstance(u, str) and u.strip()))
        if not cleaned:
            return None
        uid_json = json.dumps(cleaned)
        with self._lock:
            row = self._conn.execute(
                """
                WITH target_uids(uid) AS (SELECT value FROM json_each(?))
                SELECT MIN(leaf_idx) FROM (
                    SELECT u.leaf_idx AS leaf_idx
                    FROM ingested_uids u
                    JOIN target_uids t ON t.uid = u.msg_uid
                    UNION ALL
                    SELECT n.idx AS leaf_idx
                    FROM nodes n
                    JOIN target_uids t ON t.uid = n.anchor_uid
                    WHERE n.level = 0
                )
                """,
                (uid_json,),
            ).fetchone()
            return int(row[0]) if row is not None and row[0] is not None else None

    def highest_leaf_for_session(self, session_id: str) -> Optional[int]:
        """Return the highest ``L0`` leaf index ingested for ``session_id``, or None."""
        if not session_id:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(idx) FROM nodes WHERE level = 0 AND session_id = ?",
                (session_id,),
            ).fetchone()
            return int(row[0]) if row is not None and row[0] is not None else None

    def find_session_leaf_by_user_text(
        self,
        session_id: str,
        user_text: str,
        *,
        min_leaf: int = 0,
    ) -> Optional[int]:
        """Find the latest ``L0`` leaf (``idx >= min_leaf``) in ``session_id`` whose user ask matches ``user_text`` via ``json_extract``."""
        needle = one_line(clean_text(user_text), 140)
        if not session_id or not needle:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT idx
                FROM nodes
                WHERE level = 0
                  AND session_id = ?
                  AND idx >= ?
                  AND json_extract(anchor_index_json, '$.user_asks[0]') = ?
                ORDER BY idx DESC
                LIMIT 1
                """,
                (session_id, max(0, int(min_leaf)), needle),
            ).fetchone()
            return int(row[0]) if row is not None and row[0] is not None else None

    # -- Node CRUD & FTS sync -------------------------------------------------

    def _row_to_node(self, row: tuple[Any, ...]) -> TreeNode:
        try:
            idx_obj = json.loads(row[10])
            if not isinstance(idx_obj, dict):
                idx_obj = {}
        except Exception:
            idx_obj = {}
        return TreeNode(
            level=int(row[0]),
            idx=int(row[1]),
            lo_leaf=int(row[2]),
            hi_leaf=int(row[3]),
            session_id=str(row[4]),
            lo_msg_id=int(row[5]),
            hi_msg_id=int(row[6]),
            ts_start=float(row[7]),
            ts_end=float(row[8]),
            digest=str(row[9]),
            anchor_index=idx_obj,
            reduced_summary=str(row[11]) if row[11] is not None else None,
            reduced_source=str(row[12]) if row[12] is not None else None,
            reduce_due=bool(row[13]),
        )

    def get_node(self, level: int, idx: int) -> Optional[TreeNode]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT level, idx, lo_leaf, hi_leaf, session_id, lo_msg_id, hi_msg_id,
                       ts_start, ts_end, digest, anchor_index_json, reduced_summary, reduced_source, reduce_due
                FROM nodes WHERE level = ? AND idx = ?
                """,
                (int(level), int(idx)),
            ).fetchone()
            return self._row_to_node(row) if row is not None else None

    def _sync_node_fts(self, node: TreeNode) -> None:
        if not self._fts_enabled:
            return
        nkey = f"{node.level}:{node.idx}"
        anchors_text = " ".join(
            list(node.anchor_index.get("anchors") or [])
            + list(node.anchor_index.get("files") or [])
            + list(node.anchor_index.get("errors") or [])
        )
        self._conn.execute("DELETE FROM nodes_fts WHERE node_key = ?", (nkey,))
        self._conn.execute(
            "INSERT INTO nodes_fts(node_key, digest, reduced_summary, anchors_text) VALUES (?, ?, ?, ?)",
            (nkey, node.digest, node.reduced_summary or "", anchors_text),
        )

    def _upsert_node(self, node: TreeNode, *, anchor_uid: Optional[str] = None) -> None:
        self._conn.execute(
            """
            INSERT INTO nodes(
                level, idx, lo_leaf, hi_leaf, session_id, lo_msg_id, hi_msg_id,
                ts_start, ts_end, digest, anchor_index_json, reduced_summary, reduced_source, reduce_due, created_at, anchor_uid
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(level, idx) DO UPDATE SET
                lo_leaf = excluded.lo_leaf,
                hi_leaf = excluded.hi_leaf,
                session_id = excluded.session_id,
                lo_msg_id = excluded.lo_msg_id,
                hi_msg_id = excluded.hi_msg_id,
                ts_start = excluded.ts_start,
                ts_end = excluded.ts_end,
                digest = excluded.digest,
                anchor_index_json = excluded.anchor_index_json,
                reduced_summary = COALESCE(nodes.reduced_summary, excluded.reduced_summary),
                reduced_source = COALESCE(nodes.reduced_source, excluded.reduced_source),
                reduce_due = CASE WHEN nodes.reduced_summary IS NOT NULL THEN 0 ELSE MAX(nodes.reduce_due, excluded.reduce_due) END,
                anchor_uid = COALESCE(nodes.anchor_uid, excluded.anchor_uid)
            """,
            (
                node.level,
                node.idx,
                node.lo_leaf,
                node.hi_leaf,
                node.session_id,
                node.lo_msg_id,
                node.hi_msg_id,
                node.ts_start,
                node.ts_end,
                node.digest,
                json.dumps(node.anchor_index, sort_keys=True),
                node.reduced_summary,
                node.reduced_source,
                1 if node.reduce_due else 0,
                time.time(),
                anchor_uid,
            ),
        )
        refreshed = self.get_node(node.level, node.idx)
        if refreshed is not None:
            self._sync_node_fts(refreshed)

    def _known_uids(self, uids: Sequence[str]) -> set[str]:
        """Return the subset of ``uids`` already present in ``ingested_uids`` in one ``json_each`` JOIN."""
        cleaned = list(dict.fromkeys(u for u in uids if u))
        if not cleaned:
            return set()
        rows = self._conn.execute(
            """
            SELECT u.msg_uid
            FROM ingested_uids u
            JOIN json_each(?) AS target ON target.value = u.msg_uid
            """,
            (json.dumps(cleaned),),
        ).fetchall()
        return {str(r[0]) for r in rows}

    def _has_unseen_uids(self, uids: Sequence[str]) -> bool:
        """True if any UID in ``uids`` is absent from ``ingested_uids`` (SQL ``NOT EXISTS`` anti-join)."""
        cleaned = list(dict.fromkeys(u for u in uids if u))
        if not cleaned:
            return False
        row = self._conn.execute(
            """
            SELECT 1
            FROM json_each(?) AS target
            WHERE NOT EXISTS (
                SELECT 1 FROM ingested_uids u WHERE u.msg_uid = target.value
            )
            LIMIT 1
            """,
            (json.dumps(cleaned),),
        ).fetchone()
        return row is not None

    def _record_ingested_uids(
        self,
        leaf_idx: int,
        session_id: str,
        row_uids: Sequence[tuple[str, int]],
    ) -> None:
        if not row_uids:
            return
        self._conn.executemany(
            "INSERT OR IGNORE INTO ingested_uids(msg_uid, leaf_idx, session_id, msg_id) VALUES (?, ?, ?, ?)",
            [(uid, int(leaf_idx), session_id, int(mid)) for uid, mid in row_uids if uid],
        )

    # -- Live ingestion & identical deterministic replay ----------------------

    def ingest_turn(
        self,
        session_id: str,
        rows: Sequence[Any],
        *,
        skip_cursor_check: bool = False,
        commit: bool = True,
    ) -> Optional[TreeNode]:
        """Deterministically ingest one logical user turn as the next ``(0, N)`` leaf.

        Idempotent on Hermes's stable ``message_uid`` (surviving compaction copies,
        rotations, and ``/branch``) and ``(session_id, hi_msg_id)`` cursor when
        ``skip_cursor_check`` is False.
        """
        if not rows:
            return None
        cfg = self.config()
        proj: TurnProjection = project_turn(
            session_id,
            rows,
            node_max_bytes=cfg.node_max_bytes,
            anchor_budget=cfg.anchor_budget,
        )
        if proj.lo_msg_id == 0 and proj.hi_msg_id == 0 and not proj.segments:
            return None
        uid_list = [u for u, _ in proj.row_uids]
        with self._lock:
            # 1. Logical Hermes message_uid deduplication (immune to physical row-id churn on compaction / branch)
            if proj.anchor_uid:
                by_uid = self._conn.execute(
                    "SELECT idx, hi_msg_id, session_id, lo_msg_id FROM nodes WHERE level = 0 AND anchor_uid = ?",
                    (proj.anchor_uid,),
                ).fetchone()
                if by_uid is not None:
                    existing_idx = int(by_uid[0])
                    existing_hi = int(by_uid[1])
                    existing_sid = str(by_uid[2])
                    existing_lo = int(by_uid[3])
                    has_new_uids = self._has_unseen_uids(uid_list)
                    # Compaction tail copy or /branch copy: all message_uids already ingested -> no duplicate leaf
                    if not has_new_uids or existing_sid != proj.session_id:
                        if proj.hi_msg_id > 0:
                            self._set_session_cursor(session_id, proj.hi_msg_id, proj.ts_end)
                        if commit:
                            self._conn.commit()
                        return None
                    # Same session with genuinely new message_uids (mid-turn compaction continuation): refresh in place
                    updated = TreeNode(
                        level=0,
                        idx=existing_idx,
                        lo_leaf=existing_idx,
                        hi_leaf=existing_idx,
                        session_id=proj.session_id,
                        lo_msg_id=existing_lo if existing_lo > 0 else proj.lo_msg_id,
                        hi_msg_id=max(existing_hi, proj.hi_msg_id),
                        ts_start=proj.ts_start,
                        ts_end=proj.ts_end,
                        digest=proj.digest,
                        anchor_index=proj.anchor_index,
                        reduced_summary=None,
                        reduced_source=None,
                        reduce_due=False,
                    )
                    self._upsert_node(updated, anchor_uid=proj.anchor_uid)
                    self._replace_segments(existing_idx, proj.session_id, proj.segments)
                    self._record_ingested_uids(existing_idx, proj.session_id, proj.row_uids)
                    self._refresh_ancestors(existing_idx)
                    if proj.hi_msg_id > 0:
                        self._set_session_cursor(session_id, proj.hi_msg_id, proj.ts_end)
                    if commit:
                        self._conn.commit()
                    return updated
            elif uid_list and not self._has_unseen_uids(uid_list):
                if proj.hi_msg_id > 0:
                    self._set_session_cursor(session_id, proj.hi_msg_id, proj.ts_end)
                if commit:
                    self._conn.commit()
                return None

            if not skip_cursor_check and proj.hi_msg_id > 0:
                cursor = self.get_session_cursor(session_id)
                if proj.hi_msg_id <= cursor:
                    return None

            # 2. Physical (session_id, lo_msg_id) in-place refresh (covers mid-turn rows without message_uid or v2 leaves)
            if proj.lo_msg_id > 0:
                existing_row = self._conn.execute(
                    "SELECT idx, hi_msg_id FROM nodes WHERE level = 0 AND session_id = ? AND lo_msg_id = ?",
                    (proj.session_id, proj.lo_msg_id),
                ).fetchone()
                if existing_row is not None:
                    existing_idx = int(existing_row[0])
                    if int(existing_row[1]) >= proj.hi_msg_id and not skip_cursor_check:
                        return None
                    updated = TreeNode(
                        level=0,
                        idx=existing_idx,
                        lo_leaf=existing_idx,
                        hi_leaf=existing_idx,
                        session_id=proj.session_id,
                        lo_msg_id=proj.lo_msg_id,
                        hi_msg_id=proj.hi_msg_id,
                        ts_start=proj.ts_start,
                        ts_end=proj.ts_end,
                        digest=proj.digest,
                        anchor_index=proj.anchor_index,
                        reduced_summary=None,
                        reduced_source=None,
                        reduce_due=False,
                    )
                    self._upsert_node(updated, anchor_uid=proj.anchor_uid)
                    self._replace_segments(existing_idx, proj.session_id, proj.segments)
                    self._record_ingested_uids(existing_idx, proj.session_id, proj.row_uids)
                    self._refresh_ancestors(existing_idx)
                    if proj.hi_msg_id > 0:
                        self._set_session_cursor(session_id, proj.hi_msg_id, proj.ts_end)
                    if commit:
                        self._conn.commit()
                    return updated

            leaf_idx = self.leaf_count
            node = TreeNode(
                level=0,
                idx=leaf_idx,
                lo_leaf=leaf_idx,
                hi_leaf=leaf_idx,
                session_id=proj.session_id,
                lo_msg_id=proj.lo_msg_id,
                hi_msg_id=proj.hi_msg_id,
                ts_start=proj.ts_start,
                ts_end=proj.ts_end,
                digest=proj.digest,
                anchor_index=proj.anchor_index,
                reduced_summary=None,
                reduced_source=None,
                reduce_due=False,
            )
            self._upsert_node(node, anchor_uid=proj.anchor_uid)
            self._insert_segments(leaf_idx, proj.session_id, proj.segments)
            self._record_ingested_uids(leaf_idx, proj.session_id, proj.row_uids)
            self._set_meta("leaf_count", str(leaf_idx + 1))

            parts = self.get_frontier_parts()
            parts.append((0, leaf_idx))
            self._save_frontier_parts(parts)
            if proj.hi_msg_id > 0:
                self._set_session_cursor(session_id, proj.hi_msg_id, proj.ts_end)
            if commit:
                self._conn.commit()
            return node

    def _replace_segments(self, leaf_idx: int, session_id: str, segments: Sequence[RoleSegment]) -> None:
        if self._fts_enabled:
            self._conn.execute(
                "DELETE FROM segments_fts WHERE rowid IN (SELECT seg_id FROM segments WHERE leaf_idx = ?)",
                (leaf_idx,),
            )
        self._conn.execute("DELETE FROM segments WHERE leaf_idx = ?", (leaf_idx,))
        self._insert_segments(leaf_idx, session_id, segments)

    def _refresh_ancestors(self, leaf_idx: int) -> None:
        """Recompute deterministic digest/anchor_index on any existing parent nodes covering ``leaf_idx``."""
        cfg = self.config()
        level = 1
        idx = leaf_idx // 2
        while True:
            existing = self.get_node(level, idx)
            if existing is None:
                break
            left = self.get_node(level - 1, 2 * idx)
            right = self.get_node(level - 1, 2 * idx + 1)
            if left is None or right is None:
                break
            merged_text, merged_index = merge_nodes(
                left.display_text,
                left.anchor_index,
                right.display_text,
                right.anchor_index,
                node_max_bytes=cfg.node_max_bytes,
                anchor_budget=cfg.anchor_budget,
            )
            refreshed = TreeNode(
                level=level,
                idx=idx,
                lo_leaf=left.lo_leaf,
                hi_leaf=right.hi_leaf,
                session_id=right.session_id,
                lo_msg_id=left.lo_msg_id,
                hi_msg_id=right.hi_msg_id,
                ts_start=left.ts_start or right.ts_start,
                ts_end=right.ts_end or left.ts_end,
                digest=merged_text,
                anchor_index=merged_index,
                reduced_summary=existing.reduced_summary,
                reduced_source=existing.reduced_source,
                reduce_due=existing.reduce_due,
            )
            self._upsert_node(refreshed)
            level += 1
            idx //= 2

    def _insert_segments(self, leaf_idx: int, session_id: str, segments: Sequence[RoleSegment]) -> None:
        for seg in segments:
            cur = self._conn.execute(
                """
                INSERT INTO segments(leaf_idx, session_id, msg_id, role, text, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (leaf_idx, session_id, seg.msg_id, seg.role, seg.text, seg.timestamp),
            )
            if self._fts_enabled and cur.lastrowid is not None:
                self._conn.execute(
                    "INSERT INTO segments_fts(rowid, text) VALUES (?, ?)",
                    (int(cur.lastrowid), seg.text),
                )

    def ensure_parent_node(self, level: int, idx: int, *, mark_due: bool = True) -> Optional[TreeNode]:
        """Ensure internal node ``(level, idx)`` exists deterministically from its two children."""
        if level <= 0:
            return self.get_node(0, idx)
        with self._lock:
            existing = self.get_node(level, idx)
            if existing is not None:
                if mark_due and existing.reduced_summary is None and not existing.reduce_due:
                    self._conn.execute(
                        "UPDATE nodes SET reduce_due = 1 WHERE level = ? AND idx = ?",
                        (int(level), int(idx)),
                    )
                    existing = self.get_node(level, idx)
                return existing
            # Propagate mark_due downward so every newly created intermediate branch under a folded peak is tracked
            left = self.ensure_parent_node(level - 1, 2 * idx, mark_due=mark_due)
            right = self.ensure_parent_node(level - 1, 2 * idx + 1, mark_due=mark_due)
            if left is None or right is None:
                return None
            cfg = self.config()
            merged_text, merged_index = merge_nodes(
                left.display_text,
                left.anchor_index,
                right.display_text,
                right.anchor_index,
                node_max_bytes=cfg.node_max_bytes,
                anchor_budget=cfg.anchor_budget,
            )
            parent = TreeNode(
                level=level,
                idx=idx,
                lo_leaf=left.lo_leaf,
                hi_leaf=right.hi_leaf,
                session_id=right.session_id,
                lo_msg_id=left.lo_msg_id,
                hi_msg_id=right.hi_msg_id,
                ts_start=left.ts_start or right.ts_start,
                ts_end=right.ts_end or left.ts_end,
                digest=merged_text,
                anchor_index=merged_index,
                reduced_summary=None,
                reduced_source=None,
                reduce_due=mark_due,
            )
            self._upsert_node(parent)
            return self.get_node(level, idx)

    def get_frontier_nodes(self) -> list[TreeNode]:
        """Fetch all active frontier ``TreeNode``s in exact ``frontier_parts`` order in ONE ``json_each`` JOIN."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT n.level, n.idx, n.lo_leaf, n.hi_leaf, n.session_id, n.lo_msg_id, n.hi_msg_id,
                       n.ts_start, n.ts_end, n.digest, n.anchor_index_json, n.reduced_summary, n.reduced_source, n.reduce_due
                FROM meta, json_each(meta.value) AS fp
                JOIN nodes n
                  ON n.level = CAST(json_extract(fp.value, '$[0]') AS INTEGER)
                 AND n.idx = CAST(json_extract(fp.value, '$[1]') AS INTEGER)
                WHERE meta.key = 'frontier_parts'
                ORDER BY CAST(fp.key AS INTEGER) ASC
                """
            ).fetchall()
            return [self._row_to_node(r) for r in rows]

    def _get_leaves_range(self, lo_leaf: int, hi_leaf: int) -> list[TreeNode]:
        """Fetch leaf nodes in ``[lo_leaf, hi_leaf]`` inclusive in ONE index range scan."""
        rows = self._conn.execute(
            """
            SELECT level, idx, lo_leaf, hi_leaf, session_id, lo_msg_id, hi_msg_id,
                   ts_start, ts_end, digest, anchor_index_json, reduced_summary, reduced_source, reduce_due
            FROM nodes
            WHERE level = 0 AND idx BETWEEN ? AND ?
            ORDER BY idx ASC
            """,
            (int(lo_leaf), int(hi_leaf)),
        ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def _get_nodes_for_parts(self, parts: Sequence[tuple[int, int]]) -> list[TreeNode]:
        """Bulk-fetch an ordered list of ``(level, idx)`` node pairs in ONE ``json_each`` JOIN."""
        if not parts:
            return []
        rows = self._conn.execute(
            """
            SELECT n.level, n.idx, n.lo_leaf, n.hi_leaf, n.session_id, n.lo_msg_id, n.hi_msg_id,
                   n.ts_start, n.ts_end, n.digest, n.anchor_index_json, n.reduced_summary, n.reduced_source, n.reduce_due
            FROM json_each(?) AS fp
            JOIN nodes n
              ON n.level = CAST(json_extract(fp.value, '$[0]') AS INTEGER)
             AND n.idx = CAST(json_extract(fp.value, '$[1]') AS INTEGER)
            ORDER BY CAST(fp.key AS INTEGER) ASC
            """,
            (json.dumps([[int(lvl), int(i)] for lvl, i in parts]),),
        ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def fold_frontier(self, *, context_length: int = 0) -> list[TreeNode]:
        """Fold oldest mergeable sibling pairs in ``frontier_parts`` when over ``frontier_high_bytes``.

        Returns newly folded parent nodes (eligible for ``aura_reduce`` or ``aux_summary``).
        """
        cfg = self.config()
        high = cfg.effective_frontier_high(context_length)
        target = max(2_048, int(high * cfg.frontier_low_ratio))

        newly_folded: list[TreeNode] = []
        with self._lock:
            nodes = self.get_frontier_nodes()
            if len(nodes) < 2:
                return newly_folded
            parts: list[tuple[int, int]] = [(n.level, n.idx) for n in nodes]
            sizes: dict[tuple[int, int], int] = {(n.level, n.idx): n.line_bytes() for n in nodes}
            total_bytes = sum(sizes.values())
            if total_bytes <= high:
                return newly_folded

            while total_bytes > target:
                merged_any = False
                for pos in range(len(parts) - 1):
                    l1, i1 = parts[pos]
                    l2, i2 = parts[pos + 1]
                    if l1 == l2 and (i1 % 2 == 0) and i2 == i1 + 1:
                        parent = self.ensure_parent_node(l1 + 1, i1 // 2, mark_due=True)
                        if parent is None:
                            continue
                        p_key = (parent.level, parent.idx)
                        p_bytes = parent.line_bytes()
                        total_bytes = total_bytes - sizes.get((l1, i1), 0) - sizes.get((l2, i2), 0) + p_bytes
                        sizes[p_key] = p_bytes
                        parts[pos : pos + 2] = [p_key]
                        if parent.reduced_summary is None:
                            newly_folded.append(parent)
                        merged_any = True
                        break
                if not merged_any:
                    break

            self._save_frontier_parts(parts)
            self._conn.commit()
        return newly_folded

    # -- Disjoint frontier rendering ([0..S) and [S..C)) ----------------------

    def _dyadic_cover(self, lo_leaf: int, hi_leaf: int) -> list[tuple[int, int]]:
        """Cover leaf range ``[lo_leaf, hi_leaf]`` (inclusive) with maximal aligned dyadic nodes."""
        out: list[tuple[int, int]] = []
        cur = lo_leaf
        while cur <= hi_leaf:
            rem = hi_leaf - cur + 1
            lvl = 0
            while (cur % (1 << (lvl + 1)) == 0) and ((1 << (lvl + 1)) <= rem):
                lvl += 1
            out.append((lvl, cur >> lvl))
            cur += 1 << lvl
        return out

    def _fit_span_parts(self, lo_leaf: int, hi_leaf: int, max_bytes: int) -> list[TreeNode]:
        """Build a gap-free frontier strictly covering ``[lo_leaf, hi_leaf]`` within ``max_bytes``."""
        if hi_leaf < lo_leaf or lo_leaf < 0:
            return []
        with self._lock:
            valid_nodes = self._get_leaves_range(lo_leaf, hi_leaf)
            if not valid_nodes:
                return []
            parts: list[tuple[int, int]] = [(n.level, n.idx) for n in valid_nodes]
            sizes: dict[tuple[int, int], int] = {(n.level, n.idx): n.line_bytes() for n in valid_nodes}
            total_bytes = sum(sizes.values())

            cfg = self.config()
            target = max(2_048, int(max_bytes * cfg.frontier_low_ratio))

            if total_bytes > max_bytes:
                while total_bytes > target:
                    merged_any = False
                    for pos in range(len(parts) - 1):
                        l1, i1 = parts[pos]
                        l2, i2 = parts[pos + 1]
                        if l1 == l2 and (i1 % 2 == 0) and i2 == i1 + 1:
                            parent = self.ensure_parent_node(l1 + 1, i1 // 2, mark_due=True)
                            if parent is None:
                                continue
                            p_key = (parent.level, parent.idx)
                            p_bytes = parent.line_bytes()
                            total_bytes = total_bytes - sizes.get((l1, i1), 0) - sizes.get((l2, i2), 0) + p_bytes
                            sizes[p_key] = p_bytes
                            parts[pos : pos + 2] = [p_key]
                            merged_any = True
                            break
                    if not merged_any:
                        # Try maximal dyadic cover if odd leading leaf prevented lower pairs
                        dyadic = self._dyadic_cover(lo_leaf, hi_leaf)
                        if dyadic != parts:
                            for lvl, idx in dyadic:
                                if lvl > 0:
                                    self.ensure_parent_node(lvl, idx, mark_due=True)
                            parts = dyadic
                        break

            self._conn.commit()
            return self._get_nodes_for_parts(parts)

    def render_frontier(
        self,
        *,
        lo_leaf: int = 0,
        hi_leaf: Optional[int] = None,
        max_bytes: Optional[int] = None,
        context_length: int = 0,
        include_reduce_hint: bool = True,
    ) -> str:
        """Render the chronological binary-tree frontier covering ``[lo_leaf, hi_leaf]``."""
        cfg = self.config()
        budget = max_bytes if max_bytes is not None else cfg.effective_frontier_high(context_length)
        with self._lock:
            total = self.leaf_count
            if total == 0:
                return ""
            end = (total - 1) if hi_leaf is None else min(hi_leaf, total - 1)
            if end < lo_leaf:
                return ""

            if lo_leaf == 0 and end == total - 1:
                self.fold_frontier(context_length=context_length)
                nodes = self.get_frontier_nodes()
            else:
                nodes = self._fit_span_parts(lo_leaf, end, budget)

            if not nodes:
                return ""

            lines = [n.render_line() for n in nodes]
            # Final hard byte guard (keep newest lines if even maximal dyadic roots exceed tiny cap)
            used = 0
            kept_rev: list[str] = []
            for line in reversed(lines):
                b = len(line.encode("utf-8")) + 1
                if kept_rev and used + b > budget:
                    break
                kept_rev.append(line)
                used += b
            kept = list(reversed(kept_rev))

            if include_reduce_hint and not cfg.aux_summary:
                due = [n for n in nodes if n.reduce_due and n.reduced_summary is None and n.level >= 1]
                if due:
                    oldest_due = due[0]
                    kept.append(
                        f"[reduction due: call aura_reduce(level={oldest_due.level}, idx={oldest_due.idx}, summary=...) "
                        f"to write a concise summary line for turns {oldest_due.lo_leaf}..{oldest_due.hi_leaf}]"
                    )
            return "\n".join(kept)

    # -- Reduction updates (main > aux > det) ---------------------------------

    def list_ready_reductions_bottom_up(self, *, limit: int = 8) -> list[TreeNode]:
        """Return lowest-level un-reduced internal nodes under folded frontier branches whose children are ready.

        Executed in ONE SQLite recursive CTE + child self-JOINs (zero Python recursion / N+1 queries):
        a parent ``(l, i)`` is ready only when ``l == 1`` or both children ``(l-1, 2i)`` and
        ``(l-1, 2i+1)`` already carry a ``reduced_summary``.
        """
        with self._lock:
            rows = self._conn.execute(
                _UNREDUCED_FRONTIER_SUBTREE_CTE
                + """
                SELECT n.level, n.idx, n.lo_leaf, n.hi_leaf, n.session_id, n.lo_msg_id, n.hi_msg_id,
                       n.ts_start, n.ts_end, n.digest, n.anchor_index_json, n.reduced_summary, n.reduced_source, n.reduce_due
                FROM subtree s
                JOIN nodes n ON n.level = s.level AND n.idx = s.idx
                LEFT JOIN nodes lc ON lc.level = n.level - 1 AND lc.idx = 2 * n.idx
                LEFT JOIN nodes rc ON rc.level = n.level - 1 AND rc.idx = 2 * n.idx + 1
                WHERE n.reduced_summary IS NULL
                  AND (
                      n.level = 1
                      OR (lc.reduced_summary IS NOT NULL AND rc.reduced_summary IS NOT NULL)
                  )
                ORDER BY n.level ASC, n.idx ASC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [self._row_to_node(r) for r in rows]

    def list_frontier_reductions_due(self, *, limit: int = 8) -> list[TreeNode]:
        """Return folded branch nodes currently on the active frontier awaiting reduction."""
        return self.list_ready_reductions_bottom_up(limit=limit)

    def count_frontier_unreduced(self) -> int:
        """Count all un-reduced internal nodes under un-reduced frontier branches in ONE recursive CTE."""
        with self._lock:
            row = self._conn.execute(
                _UNREDUCED_FRONTIER_SUBTREE_CTE
                + """
                SELECT COUNT(*)
                FROM subtree s
                JOIN nodes n ON n.level = s.level AND n.idx = s.idx
                WHERE n.reduced_summary IS NULL
                """
            ).fetchone()
            return int(row[0]) if row is not None else 0

    def list_reductions_due(self, *, limit: int = 8) -> list[TreeNode]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT level, idx, lo_leaf, hi_leaf, session_id, lo_msg_id, hi_msg_id,
                       ts_start, ts_end, digest, anchor_index_json, reduced_summary, reduced_source, reduce_due
                FROM nodes
                WHERE reduce_due = 1 AND level >= 1 AND reduced_summary IS NULL
                ORDER BY level ASC, idx ASC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [self._row_to_node(r) for r in rows]

    def apply_reduction(self, level: int, idx: int, summary: str, *, source: str = "main") -> dict[str, Any]:
        """Attach or upgrade a node's ``reduced_summary`` while keeping deterministic ``anchor_index`` immutable."""
        if level < 1:
            return {"ok": False, "error": "aura_reduce applies only to merged nodes (level >= 1); leaves are deterministic."}
        if source not in {"main", "aux"}:
            return {"ok": False, "error": f"invalid reduction source: {source!r}"}
        cfg = self.config()
        cleaned = one_line(clean_text(summary), cfg.node_max_bytes)
        if not cleaned:
            return {"ok": False, "error": "summary cannot be empty"}

        with self._lock:
            node = self.get_node(level, idx)
            if node is None:
                node = self.ensure_parent_node(level, idx, mark_due=False)
            if node is None:
                return {"ok": False, "error": f"node L{level}:{idx} does not exist"}
            # Precedence invariant: main > aux > det
            if source == "aux" and node.reduced_source == "main":
                return {
                    "ok": False,
                    "skipped": True,
                    "reason": "main-model summary already present; aux never overwrites main",
                }
            self._conn.execute(
                "UPDATE nodes SET reduced_summary = ?, reduced_source = ?, reduce_due = 0 WHERE level = ? AND idx = ?",
                (cleaned, source, int(level), int(idx)),
            )
            updated = self.get_node(level, idx)
            if updated is not None:
                self._sync_node_fts(updated)
            self._conn.commit()
            return {
                "ok": True,
                "node": f"L{level}:{idx}",
                "span": f"{node.lo_leaf}..{node.hi_leaf}",
                "source": source,
                "summary": cleaned,
                "rendered": updated.render_line() if updated else cleaned,
            }

    # -- Progressive-disclosure zoom (children/descendants -> preview -> full) -

    def zoom(
        self,
        level: int,
        idx: int,
        *,
        depth: int = 1,
        persistence: Any = None,
        msg_id: Optional[int] = None,
        full: bool = False,
    ) -> dict[str, Any]:
        """Zoom into ``(level, idx)``:
        - ``level > 0``: expand ``depth`` levels (1..3, default 1 -> 2 children; up to 8 descendants).
        - ``level == 0``, ``msg_id is None and not full``: return bounded turn ``preview`` with ``[#msg_id]`` pointers.
        - ``level == 0``, ``msg_id`` or ``full=True``: resolve ``full`` raw message(s) from ``persistence.messages``.
        """
        cfg = self.config()
        step_depth = max(1, min(3, int(depth or 1)))
        with self._lock:
            node = self.get_node(level, idx)
            if node is None and level > 0:
                node = self.ensure_parent_node(level, idx, mark_due=False)
            if node is None:
                return {"ok": False, "error": f"node L{level}:{idx} not found"}

            if level > 0:
                eff_depth = min(step_depth, level)
                target_level = level - eff_depth
                start_idx = idx << eff_depth
                end_idx = (idx + 1) << eff_depth
                child_nodes = (
                    self._get_leaves_range(start_idx, end_idx - 1)
                    if target_level == 0
                    else [
                        c
                        for c_idx in range(start_idx, end_idx)
                        if (c := self.ensure_parent_node(target_level, c_idx, mark_due=False)) is not None
                    ]
                )
                children = [
                    {
                        "level": child.level,
                        "idx": child.idx,
                        "span": [child.lo_leaf, child.hi_leaf],
                        "date": format_date(child.ts_start),
                        "rendered": child.render_line(),
                        "anchor_index": child.anchor_index,
                    }
                    for child in child_nodes
                ]
                return {
                    "ok": True,
                    "mode": "children" if eff_depth == 1 else "descendants",
                    "depth": eff_depth,
                    "target_level": target_level,
                    "node": f"L{level}:{idx}",
                    "span": [node.lo_leaf, node.hi_leaf],
                    "rendered": node.render_line(),
                    "anchor_index": node.anchor_index,
                    "children": children,
                }

            # Leaf level (level == 0)
            if msg_id is not None:
                raw_text = self._read_full_message(persistence, node.session_id, int(msg_id))
                if raw_text is not None:
                    return {
                        "ok": True,
                        "mode": "full",
                        "node": f"L0:{idx}",
                        "session_id": node.session_id,
                        "msg_id": int(msg_id),
                        "content": raw_text,
                    }
                seg_rows = self._conn.execute(
                    "SELECT role, text, timestamp FROM segments WHERE leaf_idx = ? AND msg_id = ?",
                    (idx, int(msg_id)),
                ).fetchall()
                if seg_rows:
                    return {
                        "ok": True,
                        "mode": "full_cached",
                        "node": f"L0:{idx}",
                        "session_id": node.session_id,
                        "msg_id": int(msg_id),
                        "segments": [{"role": r[0], "text": r[1], "date": format_date(r[2])} for r in seg_rows],
                    }
                return {"ok": False, "error": f"message #{msg_id} not found in turn L0:{idx}"}

            rows = self._read_turn_rows(
                persistence,
                node.session_id,
                node.lo_msg_id,
                hi_msg_id=node.hi_msg_id,
                tool_preview_chars=None if full else cfg.tool_preview_chars,
            )
            if rows:
                view_text = render_preview_rows(
                    rows,
                    tool_preview_chars=(64_000 if full else cfg.tool_preview_chars),
                )
                return {
                    "ok": True,
                    "mode": "full" if full else "preview",
                    "node": f"L0:{idx}",
                    "session_id": node.session_id,
                    "msg_range": [node.lo_msg_id, node.hi_msg_id],
                    "date": format_date(node.ts_start),
                    "anchor_index": node.anchor_index,
                    "trajectory": view_text,
                    "hint": "Call aura_zoom(level=0, idx=..., msg_id=<N>) to inspect one exact raw message.",
                }

            segs = self._conn.execute(
                "SELECT msg_id, role, text FROM segments WHERE leaf_idx = ? ORDER BY seg_id ASC",
                (idx,),
            ).fetchall()
            lines = [f"[#{r[0]} {r[1]}] {r[2]}" for r in segs]
            return {
                "ok": True,
                "mode": "full_cached" if full else "preview_cached",
                "node": f"L0:{idx}",
                "session_id": node.session_id,
                "msg_range": [node.lo_msg_id, node.hi_msg_id],
                "date": format_date(node.ts_start),
                "anchor_index": node.anchor_index,
                "trajectory": "\n".join(lines) if lines else node.digest,
            }

    def _read_turn_rows(
        self,
        persistence: Any,
        session_id: str,
        lo_msg_id: int,
        *,
        hi_msg_id: int = 0,
        tool_preview_chars: Optional[int],
    ) -> list[Any]:
        if persistence is None or not session_id or lo_msg_id <= 0:
            return []
        try:
            msgs_repo = getattr(persistence, "messages", None)
            if msgs_repo is None:
                return []
            page = msgs_repo.read_prompt_page(
                session_id,
                lo_msg_id,
                limit=120,
                tool_preview_chars=tool_preview_chars,
            )
            if page is None:
                # If compaction replaced lo_msg_id with an active clone, follow Hermes's resolve_active_row_id
                resolver = getattr(msgs_repo, "resolve_active_row_id", None)
                if callable(resolver):
                    active_id = resolver(session_id, lo_msg_id)
                    if active_id is not None and int(active_id) != lo_msg_id:
                        page = msgs_repo.read_prompt_page(
                            session_id,
                            int(active_id),
                            limit=120,
                            tool_preview_chars=tool_preview_chars,
                        )
            if page is not None:
                raw_rows = getattr(page, "messages", None)
                if raw_rows is None:
                    raw_rows = getattr(page, "rows", None)
                if raw_rows:
                    # read_prompt_page returns rows in display order starting at the turn's opening prompt.
                    # Never bound by physical `r.id <= hi_msg_id` (compaction re-issues higher IDs for
                    # carried tail copies at the same display_order); stop at the next human user turn.
                    prompt_ids = self._collect_timeline_prompt_ids(msgs_repo, session_id)
                    out = list(raw_rows)
                    turn_slice: list[Any] = [out[0]]
                    for r in out[1:]:
                        if _is_compaction_summary_row(r) or _is_model_only_or_hidden(r):
                            continue
                        rid = int(getattr(r, "id", 0) or 0)
                        role = str(getattr(r, "role", "") or "").strip().lower()
                        is_next_turn = (
                            (rid in prompt_ids)
                            if prompt_ids is not None
                            else (
                                role == "user"
                                and str(getattr(r, "display_kind", "") or "").strip().lower()
                                not in _NON_HUMAN_USER_DISPLAY_KINDS
                            )
                        )
                        if is_next_turn:
                            break
                        if role == "user":
                            continue
                        turn_slice.append(r)
                    return turn_slice
            # Fallback for compaction-archived/rewound turns: read_around returns AnchoredWindow.window
            read_around = getattr(msgs_repo, "read_around", None)
            if callable(read_around):
                span_est = max(12, min(80, (hi_msg_id - lo_msg_id + 1) if hi_msg_id >= lo_msg_id else 20))
                win = read_around(session_id, lo_msg_id, window=span_est)
                win_rows = (
                    getattr(win, "window", None)
                    or getattr(win, "messages", None)
                    or getattr(win, "rows", None)
                )
                if win_rows:
                    upper = hi_msg_id if hi_msg_id >= lo_msg_id else lo_msg_id + span_est
                    bounded = [r for r in win_rows if lo_msg_id <= int(getattr(r, "id", 0) or 0) <= upper]
                    if bounded:
                        return bounded
        except Exception as exc:
            logger.debug("Aura read_prompt_page failed for %s#%s: %s", session_id, lo_msg_id, exc)
        return []

    def _read_full_message(self, persistence: Any, session_id: str, msg_id: int) -> Optional[str]:
        if persistence is None or not session_id or msg_id <= 0:
            return None
        try:
            msgs_repo = getattr(persistence, "messages", None)
            if msgs_repo is None:
                return None
            row = msgs_repo.read_display_message(session_id, msg_id, include_lineage=True)
            if row is None:
                resolver = getattr(msgs_repo, "resolve_active_row_id", None)
                if callable(resolver):
                    active_id = resolver(session_id, msg_id)
                    if active_id is not None and int(active_id) != msg_id:
                        row = msgs_repo.read_display_message(session_id, int(active_id), include_lineage=True)
            if row is not None:
                return clean_text(getattr(row, "content", ""))
        except Exception as exc:
            logger.debug("Aura read_display_message failed for %s#%s: %s", session_id, msg_id, exc)
        return None

    # -- Role-tagged, subtree-scoped Porter FTS5 + regex recall ---------------

    def _covering_frontier_map(self) -> list[tuple[int, int, int, int]]:
        """List of ``(lo_leaf, hi_leaf, fl, fi)`` for the current frontier."""
        out: list[tuple[int, int, int, int]] = []
        for fl, fi in self.get_frontier_parts():
            span = 1 << fl
            lo = fi * span
            hi = lo + span - 1
            out.append((lo, hi, fl, fi))
        return out

    def _find_covering(self, leaf_idx: int, cover_map: Sequence[tuple[int, int, int, int]]) -> Optional[str]:
        for lo, hi, fl, fi in cover_map:
            if lo <= leaf_idx <= hi:
                return f"L{fl}:{fi}"
        return None

    def recall(
        self,
        query: str,
        *,
        mode: str = "fts",
        level: Optional[int] = None,
        idx: Optional[int] = None,
        role: Optional[str] = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Search Aura's Porter-FTS5, regex, or exact anchor_index with optional subtree scope & role filter.

        Returns hits tagged with their covering frontier node ``L<fl>:<fi>``,
        exact coordinates, role, date, and ``(session_id, msg_id)``.
        """
        q = (query or "").strip()
        if not q:
            return {"ok": False, "error": "query cannot be empty"}
        lim = max(1, min(int(limit or 10), 50))
        norm_mode = (mode or "fts").strip().lower()
        if norm_mode not in {"fts", "regex", "anchor"}:
            return {"ok": False, "error": f"mode must be 'fts', 'regex', or 'anchor' (got {mode!r})"}

        scope_lo: Optional[int] = None
        scope_hi: Optional[int] = None
        if level is not None or idx is not None:
            if level is None or idx is None:
                return {"ok": False, "error": "subtree scoping requires both level and idx"}
            scope_span = 1 << int(level)
            scope_lo = int(idx) * scope_span
            scope_hi = scope_lo + scope_span - 1

        norm_role = (role or "").strip().lower() or None
        if norm_role is not None and norm_role not in {"user", "assistant", "tool_call", "tool_result", "summary"}:
            return {"ok": False, "error": f"invalid role filter: {role!r}"}

        with self._lock:
            cover_map = self._covering_frontier_map()
            hits: list[dict[str, Any]] = []

            if norm_mode == "anchor":
                hits = self._recall_anchor(q, scope_lo, scope_hi, lim, cover_map)
            elif norm_mode == "regex":
                try:
                    rx = re.compile(q, re.IGNORECASE)
                except re.error as exc:
                    return {"ok": False, "error": f"invalid regex: {exc}"}
                hits = self._recall_regex(rx, scope_lo, scope_hi, norm_role, lim, cover_map)
            else:
                hits = self._recall_fts(q, scope_lo, scope_hi, norm_role, lim, cover_map)

            return {
                "ok": True,
                "mode": norm_mode,
                "query": q,
                "scope": f"L{level}:{idx} ({scope_lo}..{scope_hi})" if scope_lo is not None else "all",
                "count": len(hits),
                "hits": hits,
            }

    def _recall_anchor(
        self,
        query: str,
        scope_lo: Optional[int],
        scope_hi: Optional[int],
        limit: int,
        cover_map: Sequence[tuple[int, int, int, int]],
        *,
        tokens: Optional[Sequence[str]] = None,
    ) -> list[dict[str, Any]]:
        """Exact/substring match over structured ``anchor_index`` fields inside SQLite via ``json_each`` CTE."""
        raw_tokens = list(tokens) if tokens is not None else [t for t in re.split(r"\s+", query.strip()) if t]
        needles = list(dict.fromkeys(t.lower() for t in raw_tokens if t))
        if not needles:
            return []
        node_where = ["n.level = 0", "json_valid(n.anchor_index_json)"]
        params: list[Any] = []
        if scope_lo is not None and scope_hi is not None:
            node_where.append("n.idx BETWEEN ? AND ?")
            params.extend([scope_lo, scope_hi])
        any_pred = " OR ".join("instr(lower(val), ?) > 0" for _ in needles)
        params.extend(needles)
        having_pred = " AND ".join("MAX(instr(lower(val), ?) > 0) = 1" for _ in needles)
        params.extend(needles)
        params.append(limit)
        sql = f"""
            WITH leaf_items AS (
                SELECT n.idx, n.lo_leaf, n.session_id, n.lo_msg_id, n.ts_start,
                       n.digest, n.reduced_summary, CAST(j.value AS TEXT) AS val
                FROM nodes n,
                     json_each(n.anchor_index_json) AS field,
                     json_each(field.value) AS j
                WHERE {' AND '.join(node_where)}
                  AND field.key IN ('anchors', 'files', 'spills', 'errors')
                  AND json_type(field.value) = 'array'
            ),
            matched_items AS (
                SELECT idx, lo_leaf, session_id, lo_msg_id, ts_start, digest, reduced_summary, val
                FROM leaf_items
                WHERE ({any_pred})
            )
            SELECT idx, lo_leaf, session_id, lo_msg_id, ts_start, digest, reduced_summary,
                   json_group_array(DISTINCT val) AS matched_json
            FROM matched_items
            GROUP BY idx
            HAVING {having_pred}
            ORDER BY idx DESC
            LIMIT ?
        """
        hits: list[dict[str, Any]] = []
        for i, lo_l, sid, lo_m, ts_s, dig, red_s, matched_json in self._conn.execute(sql, params):
            try:
                matched = [str(x) for x in json.loads(matched_json or "[]")]
            except Exception:
                matched = []
            hits.append({
                "kind": "anchor",
                "frontier_node": self._find_covering(int(lo_l), cover_map),
                "leaf": f"L0:{int(i)}",
                "leaf_idx": int(i),
                "role": "anchor",
                "date": format_date(float(ts_s or 0.0)),
                "session_id": str(sid),
                "msg_id": int(lo_m),
                "matched_anchors": matched[:6],
                "snippet": one_line(str(red_s or dig), 260),
                "zoom_hint": f"aura_zoom(level=0, idx={int(i)})",
            })
        return hits

    def _format_node_hit(
        self,
        nr: tuple[Any, ...],
        cover_map: Sequence[tuple[int, int, int, int]],
    ) -> dict[str, Any]:
        lvl, i, lo_l, hi_l, sid, lo_m, ts_s, dig, red_s = nr
        return {
            "kind": "node",
            "frontier_node": self._find_covering(int(lo_l), cover_map),
            "node": f"L{int(lvl)}:{int(i)}",
            "span": [int(lo_l), int(hi_l)],
            "role": "summary",
            "date": format_date(float(ts_s or 0.0)),
            "session_id": str(sid),
            "msg_id": int(lo_m),
            "snippet": one_line(str(red_s or dig), 260),
            "zoom_hint": f"aura_zoom(level={int(lvl)}, idx={int(i)})",
        }

    def _recall_fts(
        self,
        query: str,
        scope_lo: Optional[int],
        scope_hi: Optional[int],
        role: Optional[str],
        limit: int,
        cover_map: Sequence[tuple[int, int, int, int]],
    ) -> list[dict[str, Any]]:
        if not self._fts_enabled:
            rx = re.compile(re.escape(query), re.IGNORECASE)
            return self._recall_regex(rx, scope_lo, scope_hi, role, limit, cover_map)

        fts_expr = _fts_query_safe(query)
        or_expr = _fts_or_query(query)

        # Dedicated chapter-summary search when role='summary'
        if role == "summary":
            if not fts_expr:
                return []
            node_rows = self._run_node_fts(fts_expr, scope_lo, scope_hi, limit, min_level=1)
            if not node_rows and or_expr and or_expr != fts_expr:
                node_rows = self._run_node_fts(or_expr, scope_lo, scope_hi, limit, min_level=1)
            if not node_rows:
                node_rows = self._run_node_fts(fts_expr, scope_lo, scope_hi, limit, min_level=0)
            return [self._format_node_hit(nr, cover_map) for nr in node_rows[:limit]]

        hits: list[dict[str, Any]] = []
        seen_anchor_leaves: set[int] = set()

        # Channel 1: exact anchor boost when query names technical identifiers (#PR, SHA, path, Error)
        anchor_budget = 0
        if role is None:
            q_anchors = extract_anchors(query, limit=4)
            if q_anchors:
                anchor_budget = max(1, min(3, limit // 3))
                for ah in self._recall_anchor(query, scope_lo, scope_hi, anchor_budget, cover_map, tokens=q_anchors):
                    hits.append(ah)
                    seen_anchor_leaves.add(int(ah["leaf_idx"]))

        # Channel 2: reserved chapter-summary hits (level >= 1) so segments never starve branch reductions
        node_hits: list[dict[str, Any]] = []
        if role is None and fts_expr and limit >= 3:
            node_reserve = max(2, limit // 4)
            node_rows = self._run_node_fts(fts_expr, scope_lo, scope_hi, node_reserve, min_level=1)
            if not node_rows and or_expr and or_expr != fts_expr:
                node_rows = self._run_node_fts(or_expr, scope_lo, scope_hi, node_reserve, min_level=1)
            node_hits = [self._format_node_hit(nr, cover_map) for nr in node_rows[:node_reserve]]

        # Channel 3: diverse segment hits via SQLite window functions (deduped + capped per leaf in SQL)
        seg_cap = max(0, limit - len(hits) - len(node_hits))
        single_leaf_scope = scope_lo is not None and scope_hi is not None and scope_lo == scope_hi
        max_per_leaf = limit if single_leaf_scope else 2
        fetch_cap = seg_cap + len(node_hits)

        def _run_seg_query(expr: str) -> list[tuple[Any, ...]]:
            if fetch_cap <= 0:
                return []
            where = ["segments_fts MATCH ?"]
            params: list[Any] = [expr]
            if scope_lo is not None and scope_hi is not None:
                where.append("s.leaf_idx BETWEEN ? AND ?")
                params.extend([scope_lo, scope_hi])
            if role is not None:
                where.append("s.role = ?")
                params.append(role)
            params.extend([max_per_leaf, fetch_cap])
            sql = f"""
                WITH fts_hits AS (
                    SELECT s.leaf_idx, s.session_id, s.msg_id, s.role, s.text, s.timestamp,
                           bm25(segments_fts) AS rank
                    FROM segments_fts
                    JOIN segments s ON s.seg_id = segments_fts.rowid
                    WHERE {' AND '.join(where)}
                ),
                ranked AS (
                    SELECT leaf_idx, session_id, msg_id, role, text, timestamp, rank,
                           ROW_NUMBER() OVER (
                               PARTITION BY leaf_idx, msg_id, role
                               ORDER BY rank ASC
                           ) AS key_rn
                    FROM fts_hits
                ),
                per_leaf AS (
                    SELECT leaf_idx, session_id, msg_id, role, text, timestamp, rank,
                           ROW_NUMBER() OVER (
                               PARTITION BY leaf_idx
                               ORDER BY rank ASC, msg_id DESC
                           ) AS leaf_rn
                    FROM ranked
                    WHERE key_rn = 1
                )
                SELECT leaf_idx, session_id, msg_id, role, text, timestamp, rank
                FROM per_leaf
                WHERE leaf_rn <= ?
                ORDER BY rank ASC, leaf_idx DESC
                LIMIT ?
            """
            try:
                return self._conn.execute(sql, params).fetchall()
            except sqlite3.DatabaseError:
                return []

        seg_rows = _run_seg_query(fts_expr) if fts_expr else []
        if not seg_rows and or_expr and or_expr != fts_expr:
            seg_rows = _run_seg_query(or_expr)

        seg_hits = [
            {
                "kind": "segment",
                "frontier_node": self._find_covering(int(leaf_idx), cover_map),
                "leaf": f"L0:{int(leaf_idx)}",
                "leaf_idx": int(leaf_idx),
                "role": str(seg_role),
                "date": format_date(float(ts or 0.0)),
                "session_id": str(sid),
                "msg_id": int(mid),
                "snippet": one_line(str(txt), 260),
                "zoom_hint": f"aura_zoom(level=0, idx={int(leaf_idx)}, msg_id={int(mid)})",
            }
            for leaf_idx, sid, mid, seg_role, txt, ts, _rank in seg_rows
        ]

        # Combine: exact anchors -> diverse segments -> reserved chapter nodes, filling up to limit
        if len(seg_hits) < seg_cap and role is None and fts_expr:
            # Segments came up short; allow extra node hits to fill remaining slots
            extra = limit - len(hits) - len(seg_hits)
            if extra > len(node_hits):
                more_nodes = self._run_node_fts(fts_expr, scope_lo, scope_hi, extra, min_level=0)
                if not more_nodes and or_expr and or_expr != fts_expr:
                    more_nodes = self._run_node_fts(or_expr, scope_lo, scope_hi, extra, min_level=0)
                seen_n = {h["node"] for h in node_hits}
                for nr in more_nodes:
                    nh = self._format_node_hit(nr, cover_map)
                    if nh["node"] not in seen_n:
                        seen_n.add(nh["node"])
                        node_hits.append(nh)
                        if len(hits) + len(seg_hits) + len(node_hits) >= limit:
                            break
        else:
            seg_hits = seg_hits[:seg_cap]

        hits.extend(seg_hits)
        hits.extend(node_hits[: max(0, limit - len(hits))])
        return hits[:limit]

    def _run_node_fts(
        self,
        expr: str,
        scope_lo: Optional[int],
        scope_hi: Optional[int],
        limit: int,
        *,
        min_level: int = 0,
    ) -> list[tuple[Any, ...]]:
        where = ["nodes_fts MATCH ?", "n.level >= ?"]
        params: list[Any] = [expr, int(min_level)]
        if scope_lo is not None and scope_hi is not None:
            where.append("n.hi_leaf >= ? AND n.lo_leaf <= ?")
            params.extend([scope_lo, scope_hi])
        params.append(limit)
        sql = f"""
            SELECT n.level, n.idx, n.lo_leaf, n.hi_leaf, n.session_id, n.lo_msg_id,
                   n.ts_start, n.digest, n.reduced_summary
            FROM nodes_fts
            JOIN nodes n
              ON n.level = CAST(substr(nodes_fts.node_key, 1, instr(nodes_fts.node_key, ':') - 1) AS INTEGER)
             AND n.idx = CAST(substr(nodes_fts.node_key, instr(nodes_fts.node_key, ':') + 1) AS INTEGER)
            WHERE {' AND '.join(where)}
            ORDER BY bm25(nodes_fts) ASC, n.level DESC, n.idx DESC
            LIMIT ?
        """
        try:
            return self._conn.execute(sql, params).fetchall()
        except sqlite3.DatabaseError:
            return []

    def _recall_regex(
        self,
        rx: re.Pattern[str],
        scope_lo: Optional[int],
        scope_hi: Optional[int],
        role: Optional[str],
        limit: int,
        cover_map: Sequence[tuple[int, int, int, int]],
    ) -> list[dict[str, Any]]:
        pat = rx.pattern
        if role == "summary":
            where = ["level >= 1", "COALESCE(reduced_summary, digest, '') REGEXP ?"]
            params: list[Any] = [pat]
            if scope_lo is not None and scope_hi is not None:
                where.append("hi_leaf >= ? AND lo_leaf <= ?")
                params.extend([scope_lo, scope_hi])
            params.append(limit)
            sql = f"""
                SELECT level, idx, lo_leaf, hi_leaf, session_id, lo_msg_id, ts_start, digest, reduced_summary
                FROM nodes
                WHERE {' AND '.join(where)}
                ORDER BY level DESC, idx DESC
                LIMIT ?
            """
            return [self._format_node_hit(nr, cover_map) for nr in self._conn.execute(sql, params)]

        where = ["text REGEXP ?"]
        params = [pat]
        if scope_lo is not None and scope_hi is not None:
            where.append("leaf_idx BETWEEN ? AND ?")
            params.extend([scope_lo, scope_hi])
        if role is not None:
            where.append("role = ?")
            params.append(role)
        single_leaf_scope = scope_lo is not None and scope_hi is not None and scope_lo == scope_hi
        max_per_leaf = limit if single_leaf_scope else 2
        params.extend([max_per_leaf, limit])
        sql = f"""
            WITH matched AS (
                SELECT leaf_idx, session_id, msg_id, role, text, timestamp, seg_id,
                       ROW_NUMBER() OVER (
                           PARTITION BY leaf_idx
                           ORDER BY seg_id DESC
                       ) AS leaf_rn
                FROM segments
                WHERE {' AND '.join(where)}
            )
            SELECT leaf_idx, session_id, msg_id, role, text, timestamp
            FROM matched
            WHERE leaf_rn <= ?
            ORDER BY leaf_idx DESC, seg_id DESC
            LIMIT ?
        """
        return [
            {
                "kind": "segment",
                "frontier_node": self._find_covering(int(leaf_idx), cover_map),
                "leaf": f"L0:{int(leaf_idx)}",
                "leaf_idx": int(leaf_idx),
                "role": str(seg_role),
                "date": format_date(float(ts or 0.0)),
                "session_id": str(sid),
                "msg_id": int(mid),
                "snippet": one_line(str(txt), 260),
                "zoom_hint": f"aura_zoom(level=0, idx={int(leaf_idx)}, msg_id={int(mid)})",
            }
            for leaf_idx, sid, mid, seg_role, txt, ts in self._conn.execute(sql, params)
        ]

    def find_focus_nodes(self, topic: str, *, before_leaf: int, limit: int = 2) -> list[TreeNode]:
        """Find deep historical nodes (``hi_leaf < before_leaf``, ``level >= 1``) matching ``topic`` for compaction-boundary foveation."""
        q = (topic or "").strip()
        if not q or before_leaf <= 0 or limit <= 0 or not self._fts_enabled:
            return []
        fts_expr = _fts_query_safe(q)
        or_expr = _fts_or_query(q)
        if not fts_expr:
            return []
        with self._lock:
            rows = self._run_node_fts(fts_expr, 0, before_leaf - 1, limit * 2, min_level=1)
            if not rows and or_expr and or_expr != fts_expr:
                rows = self._run_node_fts(or_expr, 0, before_leaf - 1, limit * 2, min_level=1)
            out: list[TreeNode] = []
            for nr in rows:
                lvl, i = int(nr[0]), int(nr[1])
                node = self.get_node(lvl, i)
                if node is not None and node.hi_leaf < before_leaf:
                    out.append(node)
                    if len(out) >= limit:
                        break
            return out

    # -- Deterministic replay over Hermes persistence -------------------------

    def sync_session_turns(
        self,
        session_id: str,
        *,
        persistence: Any = None,
        messages: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> int:
        """Single canonical idempotent turn ingestion across ContextEngine, MemoryProvider, and pre-compress.

        When Hermes's public ``persistence`` handle is present, ``persistence.messages`` is
        the single authoritative source of truth (using Hermes's own ``read_session_timeline``
        turn policy + ``message_uid`` identity). The in-memory fallback runs ONLY when
        ``persistence is None``.
        """
        if not session_id:
            return 0
        if persistence is not None:
            return self.catch_up_session(persistence, session_id)
        if not messages:
            return 0
        ingested = 0
        cursor = self.get_session_cursor(session_id)
        for turn_rows in group_message_turns(messages):
            uids = [
                str(u).strip()
                for r in turn_rows
                if isinstance((u := r.get("message_uid")), str) and u.strip()
            ]
            hi_id = max(int(r.get("id", 0) or 0) for r in turn_rows)
            if not uids and hi_id <= cursor:
                continue
            if self.ingest_turn(session_id, turn_rows) is not None:
                ingested += 1
                cursor = max(cursor, hi_id)
        return ingested

    def _collect_timeline_prompt_ids(self, msgs_repo: Any, session_id: str) -> Optional[set[int]]:
        """Collect Hermes's authoritative human-prompt row IDs via public ``read_session_timeline``."""
        read_timeline = getattr(msgs_repo, "read_session_timeline", None)
        if not callable(read_timeline):
            return None
        prompt_ids: set[int] = set()
        after_id = 0
        for _ in range(100):
            try:
                tl = read_timeline(session_id, limit=500, after_row_id=after_id)
            except Exception as exc:
                logger.debug("Aura read_session_timeline failed for %s: %s", session_id, exc)
                return None
            entries = getattr(tl, "entries", ()) or ()
            for entry in entries:
                rid = int(getattr(entry, "row_id", 0) or 0)
                if rid > 0:
                    prompt_ids.add(rid)
            has_more = bool(getattr(tl, "has_more", False))
            next_cursor = getattr(tl, "next_cursor", None)
            if not has_more or not next_cursor or int(next_cursor) == after_id:
                break
            after_id = int(next_cursor)
        return prompt_ids

    def catch_up_session(self, persistence: Any, session_id: str) -> int:
        """Ingest any newly committed turns of ``session_id`` via public ``persistence.messages``.

        Uses Hermes's authoritative ``read_session_timeline()`` (human-turn boundaries
        enforced by ``session_rules.turns``) combined with one ``read_transcript(DISPLAY)``
        pass (O(1) queries per session) and logical ``message_uid`` deduplication.
        Falls back cleanly to timeline + ``read_prompt_page`` for lightweight repository fakes.
        """
        if persistence is None or not session_id:
            return 0
        msgs_repo = getattr(persistence, "messages", None)
        if msgs_repo is None:
            return 0
        cursor = self.get_session_cursor(session_id)

        # Fast O(1)-query path: Hermes timeline prompt anchors + single TranscriptRead(DISPLAY) pass
        read_transcript = getattr(msgs_repo, "read_transcript", None)
        if callable(read_transcript):
            prompt_ids = self._collect_timeline_prompt_ids(msgs_repo, session_id)
            try:
                from persistence.conversation.messages import TranscriptRead, TranscriptView

                all_rows = list(
                    read_transcript(
                        session_id,
                        TranscriptRead(view=TranscriptView.DISPLAY, tool_preview_chars=1_200),
                    )
                )
            except Exception as exc:
                logger.debug("Aura read_transcript failed for %s (%s); trying timeline path", session_id, exc)
                all_rows = None
            if all_rows is not None:
                turns: list[list[Any]] = []
                current: list[Any] = []
                for row in all_rows:
                    if _is_compaction_summary_row(row) or _is_model_only_or_hidden(row):
                        continue
                    rid = int(getattr(row, "id", 0) or 0)
                    role = str(getattr(row, "role", "") or "").strip().lower()
                    if role == "system":
                        continue
                    is_human_anchor = (
                        (rid in prompt_ids)
                        if prompt_ids is not None
                        else (
                            role == "user"
                            and str(getattr(row, "display_kind", "") or "").strip().lower()
                            not in _NON_HUMAN_USER_DISPLAY_KINDS
                        )
                    )
                    if is_human_anchor:
                        if current:
                            turns.append(current)
                        current = [row]
                    elif role == "user":
                        # Non-human/synthetic user row excluded by Hermes timeline: never split or pollute turns
                        continue
                    elif current:
                        current.append(row)
                if current:
                    turns.append(current)
                ingested = 0
                cursor_advanced = False
                with self._lock:
                    candidates = [
                        (turn_rows, max(int(getattr(r, "id", 0) or 0) for r in turn_rows))
                        for turn_rows in turns
                    ]
                    candidate_turns = [(t, hi) for t, hi in candidates if hi > cursor]
                    # One batch json_each JOIN for all candidate UIDs (zero per-turn SQL round-trips)
                    all_cand_uids = [
                        str(u).strip()
                        for t, _ in candidate_turns
                        for r in t
                        if isinstance((u := getattr(r, "message_uid", None)), str) and u.strip()
                    ]
                    known_uids = self._known_uids(all_cand_uids) if all_cand_uids else set()
                    for turn_rows, hi_id in candidate_turns:
                        uids = [
                            str(u).strip()
                            for r in turn_rows
                            if isinstance((u := getattr(r, "message_uid", None)), str) and u.strip()
                        ]
                        if uids and all(u in known_uids for u in uids):
                            # Carried compaction tail or /branch copy: already indexed under its message_uid
                            last_ts = max(float(getattr(r, "timestamp", 0.0) or 0.0) for r in turn_rows)
                            self._set_session_cursor(session_id, hi_id, last_ts)
                            cursor_advanced = True
                            continue
                        if self.ingest_turn(session_id, turn_rows, commit=False) is not None:
                            ingested += 1
                            known_uids.update(uids)
                    if ingested > 0 or cursor_advanced:
                        self._conn.commit()
                return ingested

        # Timeline + PromptPage path (compatible with lightweight repository fakes)
        ingested = 0
        after_id = cursor
        while True:
            try:
                timeline = msgs_repo.read_session_timeline(session_id, limit=200, after_row_id=after_id)
            except Exception as exc:
                logger.debug("Aura read_session_timeline failed for %s: %s", session_id, exc)
                break
            entries = getattr(timeline, "entries", ()) or ()
            if not entries:
                break
            for entry in entries:
                row_id = int(getattr(entry, "row_id", 0) or 0)
                if row_id <= 0:
                    continue
                try:
                    page = msgs_repo.read_prompt_page(session_id, row_id, limit=200, tool_preview_chars=None)
                except Exception:
                    page = None
                raw_rows = None
                if page is not None:
                    raw_rows = getattr(page, "messages", None)
                    if raw_rows is None:
                        raw_rows = getattr(page, "rows", None)
                rows = list(raw_rows or ())
                if rows:
                    created = self.ingest_turn(session_id, rows)
                    if created is not None:
                        ingested += 1
                after_id = max(after_id, row_id)
            if len(entries) < 200:
                break
        return ingested

    def replay_from_persistence(
        self,
        persistence: Any,
        *,
        include_hidden: bool = False,
        dry_run: bool = False,
        exclude_session_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Deterministically replay all interactive sessions from ``persistence`` chronologically."""
        if persistence is None:
            return {"ok": False, "error": "persistence handle unavailable"}
        sessions_repo = getattr(persistence, "sessions", None)
        msgs_repo = getattr(persistence, "messages", None)
        if sessions_repo is None or msgs_repo is None:
            return {"ok": False, "error": "persistence missing sessions/messages repositories"}
        excluded = {str(s) for s in exclude_session_ids if s}

        # Enumerate sessions via public search_sessions (most recent first -> sort oldest first for replay)
        try:
            from persistence.conversation.sessions import SessionWindow

            entries = list(sessions_repo.search_sessions(window=SessionWindow(limit=10_000)))
        except Exception as exc:
            return {"ok": False, "error": f"failed to list sessions: {exc}"}

        def _unwrap_session(entry: Any) -> tuple[str, str, float]:
            rec = getattr(entry, "session", None) or entry
            sid = str(getattr(rec, "id", None) or getattr(rec, "session_id", "") or "")
            source = str(getattr(rec, "source", "") or "").strip().lower()
            started = float(getattr(rec, "started_at", 0.0) or 0.0)
            return sid, source, started

        unwrapped = [_unwrap_session(e) for e in entries]
        ordered = sorted(unwrapped, key=lambda t: t[2])
        sessions_scanned = 0
        turns_ingested = 0
        turns_skipped = 0

        for sid, source, _started in ordered:
            if not sid or sid in excluded:
                continue
            if not include_hidden and source in _HIDDEN_SESSION_SOURCES:
                continue
            sessions_scanned += 1
            if dry_run:
                try:
                    tl = msgs_repo.read_session_timeline(sid, limit=10_000, after_row_id=self.get_session_cursor(sid))
                    turns_ingested += len(getattr(tl, "entries", ()) or ())
                except Exception:
                    pass
                continue
            n = self.catch_up_session(persistence, sid)
            if n > 0:
                turns_ingested += n
            else:
                turns_skipped += 1

        if not dry_run and turns_ingested > 0:
            self.fold_frontier()

        return {
            "ok": True,
            "dry_run": dry_run,
            "sessions_scanned": sessions_scanned,
            "turns_ingested": turns_ingested,
            "sessions_already_current": turns_skipped,
            "total_leaves": self.leaf_count,
            "frontier_nodes": len(self.get_frontier_parts()),
        }

    # -- Status & MemoryProvider read_memory_notes bridge ---------------------

    def stats(self) -> dict[str, Any]:
        with self._lock:
            counts = self._conn.execute(
                _UNREDUCED_FRONTIER_SUBTREE_CTE
                + """
                SELECT
                    (SELECT COUNT(*) FROM nodes),
                    (SELECT COUNT(*) FROM nodes WHERE reduced_summary IS NOT NULL),
                    (SELECT COUNT(*) FROM segments),
                    (SELECT COUNT(*) FROM session_cursors),
                    (SELECT COUNT(*) FROM subtree s JOIN nodes n ON n.level = s.level AND n.idx = s.idx WHERE n.reduced_summary IS NULL)
                """
            ).fetchone()
            node_count, reduced_count, seg_count, sess_count, due_count = (int(x or 0) for x in counts)
            frontier_nodes = self.get_frontier_nodes()
            f_bytes = sum(n.line_bytes() for n in frontier_nodes)
            return {
                "db_path": str(self.db_path),
                "schema_version": SCHEMA_VERSION,
                "fts_porter": self._fts_enabled,
                "leaves": self.leaf_count,
                "nodes": node_count,
                "segments": seg_count,
                "sessions_indexed": sess_count,
                "frontier_nodes": len(frontier_nodes),
                "frontier_bytes": f_bytes,
                "reduced_nodes": reduced_count,
                "reduce_due_nodes": due_count,
            }

    def export_memory_notes(self) -> str:
        """Return a read-only Markdown digest of the active Aura frontier."""
        frontier = self.render_frontier(include_reduce_hint=False)
        if not frontier:
            return ""
        return f"# Aura Memory Tree Frontier\n\n{frontier}\n"
