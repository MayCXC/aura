"""SQLite binary-tree store for Aura.

Uses Hermes's official ``plugins.plugin_storage.plugin_db("aura")`` (WAL mode,
profile-scoped under ``<HERMES_HOME>/plugin-data/aura/data.db``) with a clean
direct-path fallback for standalone tests/CLI. Zero files outside SQLite.
"""

from __future__ import annotations

import heapq
import logging
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .config import AuraConfig, PLUGIN_NAME, hermes_config_path, parse_editable_overrides, resolve_config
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

SCHEMA_VERSION = 1
_ANCHOR_KINDS: tuple[str, ...] = ("user_asks", "files", "spills", "errors", "actions", "anchors", "sessions")
_SQL_CHUNK = 450
_NODE_COLS = (
    "level, idx, lo_leaf, hi_leaf, session_id, lo_msg_id, hi_msg_id, "
    "ts_start, ts_end, digest, turn_count, reduced_summary, reduced_source"
)
_NODE_COLS_N = (
    "n.level, n.idx, n.lo_leaf, n.hi_leaf, n.session_id, n.lo_msg_id, n.hi_msg_id, "
    "n.ts_start, n.ts_end, n.digest, n.turn_count, n.reduced_summary, n.reduced_source"
)
_NON_HUMAN_USER_DISPLAY_KINDS = frozenset({"hidden", "failed_turn", "content_refused", "async_delegation_complete"})


def _hidden_session_sources() -> frozenset[str]:
    """Non-interactive session sources excluded from primary Aura indexing (via Hermes's public ``INTERNAL_LISTING_SOURCES``)."""
    try:
        from persistence.conversation.sessions import INTERNAL_LISTING_SOURCES

        return frozenset(str(s).strip().lower() for s in INTERNAL_LISTING_SOURCES) | {"subagent"}
    except Exception:
        return frozenset({"subagent", "kanban", "tool", "oneshot"})


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS config_overrides (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_cursors (
    session_id TEXT PRIMARY KEY,
    last_row_id INTEGER NOT NULL DEFAULT 0,
    last_prompt_row_id INTEGER NOT NULL DEFAULT 0,
    last_timestamp REAL NOT NULL DEFAULT 0.0,
    updated_at REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS session_states (
    session_id TEXT PRIMARY KEY,
    start_leaf INTEGER NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS frontier (
    lo_leaf INTEGER PRIMARY KEY,
    hi_leaf INTEGER NOT NULL,
    level INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    line_bytes INTEGER NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_frontier_node ON frontier (level, idx);

CREATE TABLE IF NOT EXISTS nodes (
    node_id INTEGER PRIMARY KEY,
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
    turn_count INTEGER NOT NULL DEFAULT 1,
    reduced_summary TEXT,
    reduced_source TEXT,
    created_at REAL NOT NULL DEFAULT 0.0,
    anchor_uid TEXT,
    UNIQUE (level, idx)
);

CREATE INDEX IF NOT EXISTS idx_nodes_leaves ON nodes (lo_leaf, hi_leaf);
CREATE INDEX IF NOT EXISTS idx_nodes_anchor_uid ON nodes (anchor_uid) WHERE level = 0 AND anchor_uid IS NOT NULL;

CREATE TABLE IF NOT EXISTS node_anchors (
    level INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    kind TEXT NOT NULL,
    ord INTEGER NOT NULL,
    value TEXT NOT NULL,
    value_lc TEXT NOT NULL,
    PRIMARY KEY (level, idx, kind, ord)
);

CREATE INDEX IF NOT EXISTS idx_node_anchors_leaf_val ON node_anchors (kind, value_lc, idx) WHERE level = 0;
CREATE INDEX IF NOT EXISTS idx_node_anchors_branch_val ON node_anchors (value_lc, level, idx) WHERE level >= 1;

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
    SELECT level, idx
    FROM frontier
    WHERE level >= 1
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
        if str(session_source() or "").strip().lower() in _hidden_session_sources():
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
        self._local_override_epoch = 0
        self._config_cache_key: Optional[tuple[Any, ...]] = None
        self._config_cache_val: Optional[AuraConfig] = None
        self._root_salt_cache: Optional[str] = None

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_SCHEMA_SQL)
            try:
                self._conn.executescript(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
                        text,
                        content='segments',
                        content_rowid='seg_id',
                        tokenize='porter unicode61'
                    );
                    CREATE TRIGGER IF NOT EXISTS segments_fts_insert AFTER INSERT ON segments BEGIN
                        INSERT INTO segments_fts(rowid, text) VALUES (new.seg_id, new.text);
                    END;
                    CREATE TRIGGER IF NOT EXISTS segments_fts_delete AFTER DELETE ON segments BEGIN
                        INSERT INTO segments_fts(segments_fts, rowid, text)
                        VALUES ('delete', old.seg_id, old.text);
                    END;
                    CREATE TRIGGER IF NOT EXISTS segments_fts_update AFTER UPDATE OF text ON segments
                    WHEN old.text IS NOT new.text BEGIN
                        INSERT INTO segments_fts(segments_fts, rowid, text)
                        VALUES ('delete', old.seg_id, old.text);
                        INSERT INTO segments_fts(rowid, text) VALUES (new.seg_id, new.text);
                    END;

                    CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
                        digest,
                        reduced_summary,
                        content='nodes',
                        content_rowid='node_id',
                        tokenize='porter unicode61'
                    );
                    CREATE TRIGGER IF NOT EXISTS nodes_fts_insert AFTER INSERT ON nodes BEGIN
                        INSERT INTO nodes_fts(rowid, digest, reduced_summary)
                        VALUES (new.node_id, new.digest, new.reduced_summary);
                    END;
                    CREATE TRIGGER IF NOT EXISTS nodes_fts_delete AFTER DELETE ON nodes BEGIN
                        INSERT INTO nodes_fts(nodes_fts, rowid, digest, reduced_summary)
                        VALUES ('delete', old.node_id, old.digest, old.reduced_summary);
                    END;
                    CREATE TRIGGER IF NOT EXISTS nodes_fts_update
                    AFTER UPDATE OF digest, reduced_summary ON nodes
                    WHEN old.digest IS NOT new.digest OR old.reduced_summary IS NOT new.reduced_summary BEGIN
                        INSERT INTO nodes_fts(nodes_fts, rowid, digest, reduced_summary)
                        VALUES ('delete', old.node_id, old.digest, old.reduced_summary);
                        INSERT INTO nodes_fts(rowid, digest, reduced_summary)
                        VALUES (new.node_id, new.digest, new.reduced_summary);
                    END;
                    """
                )
                self._fts_enabled = True
            except sqlite3.DatabaseError as exc:
                logger.warning("Aura FTS5 porter unavailable (%s); falling back to regex recall", exc)
                self._fts_enabled = False
            self._conn.execute(f"PRAGMA user_version = {int(SCHEMA_VERSION)}")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # -- Normalized config overrides & derived counters -----------------------

    def read_config_overrides(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM config_overrides").fetchall()
            if not rows:
                return {}
            return parse_editable_overrides({str(k): str(v) for k, v in rows})

    def write_config_overrides(self, values: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            to_delete: list[tuple[str]] = []
            non_null: dict[str, Any] = {}
            for k, v in values.items():
                if v is None:
                    to_delete.append((str(k),))
                else:
                    non_null[str(k)] = v
            if to_delete:
                self._conn.executemany("DELETE FROM config_overrides WHERE key = ?", to_delete)
            parsed = parse_editable_overrides(non_null)
            if parsed:
                self._conn.executemany(
                    """
                    INSERT INTO config_overrides(key, value) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    [
                        (k, ("true" if v else "false") if isinstance(v, bool) else str(v))
                        for k, v in parsed.items()
                    ],
                )
            self._local_override_epoch += 1
            self._conn.commit()
            return self.read_config_overrides()

    def config(self) -> AuraConfig:
        if self._config_override is not None:
            return self._config_override
        with self._lock:
            cfg_path = hermes_config_path(self._hermes_home)
            yaml_stat: tuple[str, int, int] = ("", 0, 0)
            if cfg_path is not None:
                try:
                    st = cfg_path.stat()
                    yaml_stat = (str(cfg_path), int(st.st_mtime_ns), int(st.st_size))
                except OSError:
                    yaml_stat = (str(cfg_path), -1, -1)
            dv_row = self._conn.execute("PRAGMA data_version").fetchone()
            data_ver = int(dv_row[0]) if dv_row is not None else 0
            cache_key = (yaml_stat, data_ver, self._local_override_epoch)
            if self._config_cache_val is not None and self._config_cache_key == cache_key:
                return self._config_cache_val
            resolved = resolve_config(db_overrides=self.read_config_overrides(), hermes_home=self._hermes_home)
            self._config_cache_key = cache_key
            self._config_cache_val = resolved
            return resolved

    def get_root_salt(self) -> str:
        """O(1) cached root-leaf ``(session_id:ts_start)`` salt (zero ``node_anchors`` join)."""
        if self._root_salt_cache is not None:
            return self._root_salt_cache
        with self._lock:
            row = self._conn.execute(
                "SELECT session_id, ts_start FROM nodes WHERE level = 0 AND idx = 0"
            ).fetchone()
            if row is None:
                return "0"
            salt = f"{row[0]}:{float(row[1])}"
            self._root_salt_cache = salt
            return salt

    @property
    def leaf_count(self) -> int:
        """O(1) right-edge B-tree seek on ``nodes(level=0)`` — cannot drift from stored leaves."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(idx) + 1, 0) FROM nodes WHERE level = 0"
            ).fetchone()
            return int(row[0] or 0) if row is not None else 0

    def get_frontier_parts(self) -> list[tuple[int, int]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT level, idx FROM frontier ORDER BY lo_leaf ASC"
            ).fetchall()
            return [(int(r[0]), int(r[1])) for r in rows]

    def _save_frontier_parts(
        self,
        parts: Sequence[tuple[int, int]],
        *,
        sizes: Optional[Mapping[tuple[int, int], int]] = None,
    ) -> None:
        """Replace the normalized ``frontier`` table atomically from ordered ``(level, idx)`` pairs."""
        self._conn.execute("DELETE FROM frontier")
        if not parts:
            return
        if sizes is not None:
            rows = [
                (
                    int(idx) << int(lvl),
                    ((int(idx) + 1) << int(lvl)) - 1,
                    int(lvl),
                    int(idx),
                    int(sizes[(int(lvl), int(idx))]),
                )
                for lvl, idx in parts
            ]
        else:
            nodes = self._get_nodes_for_parts(parts)
            rows = [
                (n.lo_leaf, n.hi_leaf, n.level, n.idx, n.line_bytes())
                for n in nodes
            ]
        self._conn.executemany(
            "INSERT INTO frontier(lo_leaf, hi_leaf, level, idx, line_bytes) VALUES (?, ?, ?, ?, ?)",
            rows,
        )

    def _append_frontier_leaf(self, node: TreeNode) -> None:
        """O(1) single-row append of a newly ingested leaf onto ``frontier``."""
        self._conn.execute(
            "INSERT OR REPLACE INTO frontier(lo_leaf, hi_leaf, level, idx, line_bytes) VALUES (?, ?, 0, ?, ?)",
            (node.lo_leaf, node.hi_leaf, node.idx, node.line_bytes()),
        )

    def _update_frontier_line_bytes(self, node: TreeNode) -> None:
        """O(1) incremental byte-length sync whenever a node currently on ``frontier`` changes."""
        self._conn.execute(
            "UPDATE frontier SET line_bytes = ? WHERE level = ? AND idx = ?",
            (node.line_bytes(), node.level, node.idx),
        )

    def get_session_cursor(self, session_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT last_row_id FROM session_cursors WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return int(row[0]) if row is not None else 0

    def get_session_cursor_state(self, session_id: str) -> tuple[int, int]:
        """Return ``(last_row_id, last_prompt_row_id)`` for ``session_id``."""
        with self._lock:
            row = self._conn.execute(
                "SELECT last_row_id, last_prompt_row_id FROM session_cursors WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return 0, 0
            return int(row[0] or 0), int(row[1] or 0)

    def _set_session_cursor(
        self,
        session_id: str,
        last_row_id: int,
        ts: float,
        *,
        last_prompt_row_id: int = 0,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO session_cursors(session_id, last_row_id, last_prompt_row_id, last_timestamp, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                last_row_id = MAX(session_cursors.last_row_id, excluded.last_row_id),
                last_prompt_row_id = MAX(session_cursors.last_prompt_row_id, excluded.last_prompt_row_id),
                last_timestamp = MAX(session_cursors.last_timestamp, excluded.last_timestamp),
                updated_at = excluded.updated_at
            """,
            (session_id, int(last_row_id), int(last_prompt_row_id), float(ts), time.time()),
        )

    def get_session_start_leaf(self, session_id: str) -> Optional[int]:
        """Return the structural ``[0..S)`` session-start leaf boundary for ``session_id``, or None."""
        if not session_id:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT start_leaf FROM session_states WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return int(row[0]) if row is not None else None

    def set_session_start_leaf(self, session_id: str, start_leaf: int, *, overwrite: bool = False) -> None:
        """Record the structural ``[0..S)`` leaf boundary for ``session_id`` so ``compress()`` never duplicates ``[0..S)``."""
        if not session_id:
            return
        now = time.time()
        with self._lock:
            if overwrite:
                self._conn.execute(
                    """
                    INSERT INTO session_states(session_id, start_leaf, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        start_leaf = excluded.start_leaf,
                        updated_at = excluded.updated_at
                    """,
                    (session_id, max(0, int(start_leaf)), now),
                )
            else:
                self._conn.execute(
                    "INSERT OR IGNORE INTO session_states(session_id, start_leaf, updated_at) VALUES (?, ?, ?)",
                    (session_id, max(0, int(start_leaf)), now),
                )
            self._conn.commit()

    def clear_session_start_leaf(self, session_id: str) -> None:
        """Delete the stored ``S`` boundary for ``session_id`` (used on explicit ``/reset``)."""
        if not session_id:
            return
        with self._lock:
            self._conn.execute("DELETE FROM session_states WHERE session_id = ?", (session_id,))
            self._conn.commit()

    def inherit_session_start_leaf(self, parent_session_id: str, child_session_id: str) -> Optional[int]:
        """Atomically copy ``parent_session_id``'s ``start_leaf`` boundary onto ``child_session_id`` in SQL."""
        if not parent_session_id or not child_session_id or parent_session_id == child_session_id:
            return self.get_session_start_leaf(child_session_id)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO session_states(session_id, start_leaf, updated_at)
                SELECT ?, start_leaf, ?
                FROM session_states
                WHERE session_id = ?
                """,
                (child_session_id, time.time(), parent_session_id),
            )
            self._conn.commit()
            return self.get_session_start_leaf(child_session_id)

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
        """Return the earliest ``L0`` leaf index covering any of ``msg_uids`` via indexed ``IN`` lookups."""
        cleaned = list(dict.fromkeys(str(u).strip() for u in msg_uids if isinstance(u, str) and u.strip()))
        if not cleaned:
            return None
        earliest: Optional[int] = None
        with self._lock:
            for start in range(0, len(cleaned), _SQL_CHUNK):
                chunk = cleaned[start : start + _SQL_CHUNK]
                ph = ",".join("?" for _ in chunk)
                row = self._conn.execute(
                    f"""
                    SELECT MIN(leaf_idx) FROM (
                        SELECT leaf_idx FROM ingested_uids WHERE msg_uid IN ({ph})
                        UNION ALL
                        SELECT idx AS leaf_idx FROM nodes WHERE level = 0 AND anchor_uid IN ({ph})
                    )
                    """,
                    chunk + chunk,
                ).fetchone()
                if row is not None and row[0] is not None:
                    cand = int(row[0])
                    earliest = cand if earliest is None else min(earliest, cand)
        return earliest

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
        """Find the latest ``L0`` leaf (``idx >= min_leaf``) in ``session_id`` matching ``user_text`` via indexed ``node_anchors``."""
        needle = one_line(clean_text(user_text), 140)
        if not session_id or not needle:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT n.idx
                FROM node_anchors a
                JOIN nodes n ON n.level = 0 AND n.idx = a.idx
                WHERE a.level = 0
                  AND a.kind = 'user_asks'
                  AND a.ord = 0
                  AND a.value = ?
                  AND n.session_id = ?
                  AND n.idx >= ?
                ORDER BY n.idx DESC
                LIMIT 1
                """,
                (needle, session_id, max(0, int(min_leaf))),
            ).fetchone()
            return int(row[0]) if row is not None and row[0] is not None else None

    # -- Node CRUD, normalized node_anchors, & FTS sync -----------------------

    def _load_anchors_for_keys(
        self,
        keys: Sequence[tuple[int, int]],
    ) -> dict[tuple[int, int], dict[str, list[str]]]:
        """Batch-load normalized ``node_anchors`` rows for ``keys`` via ``VALUES`` CTEs (zero JSON, zero N+1)."""
        out: dict[tuple[int, int], dict[str, list[str]]] = {}
        if not keys:
            return out
        unique_keys = list(dict.fromkeys((int(lvl), int(i)) for lvl, i in keys))
        for start in range(0, len(unique_keys), _SQL_CHUNK):
            chunk = unique_keys[start : start + _SQL_CHUNK]
            vals_sql = ",".join("(?, ?)" for _ in chunk)
            params: list[int] = []
            for lvl, i in chunk:
                params.append(lvl)
                params.append(i)
            rows = self._conn.execute(
                f"""
                WITH target(level, idx) AS (VALUES {vals_sql})
                SELECT a.level, a.idx, a.kind, a.value
                FROM target t
                JOIN node_anchors a ON a.level = t.level AND a.idx = t.idx
                ORDER BY a.level, a.idx, a.kind, a.ord ASC
                """,
                params,
            ).fetchall()
            for lvl, i, kind, val in rows:
                bucket = out.setdefault((int(lvl), int(i)), {})
                bucket.setdefault(str(kind), []).append(str(val))
        return out

    def _rows_to_nodes(self, rows: Sequence[tuple[Any, ...]]) -> list[TreeNode]:
        if not rows:
            return []
        keys = [(int(r[0]), int(r[1])) for r in rows]
        anchors_by_key = self._load_anchors_for_keys(keys)
        out: list[TreeNode] = []
        for row in rows:
            lvl = int(row[0])
            idx = int(row[1])
            turn_count = int(row[10] or 1)
            raw_map = anchors_by_key.get((lvl, idx), {})
            idx_obj: dict[str, Any] = {k: list(raw_map.get(k, ())) for k in _ANCHOR_KINDS}
            idx_obj["turn_count"] = turn_count
            out.append(
                TreeNode(
                    level=lvl,
                    idx=idx,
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
                )
            )
        return out

    def _row_to_node(self, row: tuple[Any, ...]) -> TreeNode:
        return self._rows_to_nodes([row])[0]

    def get_node(self, level: int, idx: int) -> Optional[TreeNode]:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_NODE_COLS} FROM nodes WHERE level = ? AND idx = ?",
                (int(level), int(idx)),
            ).fetchone()
            return self._row_to_node(row) if row is not None else None

    def _upsert_node_anchors(self, level: int, idx: int, anchor_index: Mapping[str, Any]) -> None:
        self._conn.execute("DELETE FROM node_anchors WHERE level = ? AND idx = ?", (int(level), int(idx)))
        rows: list[tuple[int, int, str, int, str, str]] = []
        for kind in _ANCHOR_KINDS:
            items = anchor_index.get(kind) or ()
            for ord_i, val in enumerate(items):
                s = str(val)
                if s:
                    rows.append((int(level), int(idx), kind, ord_i, s, s.lower()))
        if rows:
            self._conn.executemany(
                "INSERT INTO node_anchors(level, idx, kind, ord, value, value_lc) VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )

    def _upsert_node(self, node: TreeNode, *, anchor_uid: Optional[str] = None) -> TreeNode:
        turn_count = int(node.anchor_index.get("turn_count") or node.span)
        row = self._conn.execute(
            """
            INSERT INTO nodes(
                level, idx, lo_leaf, hi_leaf, session_id, lo_msg_id, hi_msg_id,
                ts_start, ts_end, digest, turn_count, reduced_summary, reduced_source, created_at, anchor_uid
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(level, idx) DO UPDATE SET
                lo_leaf = excluded.lo_leaf,
                hi_leaf = excluded.hi_leaf,
                session_id = excluded.session_id,
                lo_msg_id = excluded.lo_msg_id,
                hi_msg_id = excluded.hi_msg_id,
                ts_start = excluded.ts_start,
                ts_end = excluded.ts_end,
                digest = excluded.digest,
                turn_count = excluded.turn_count,
                reduced_summary = COALESCE(nodes.reduced_summary, excluded.reduced_summary),
                reduced_source = COALESCE(nodes.reduced_source, excluded.reduced_source),
                anchor_uid = COALESCE(nodes.anchor_uid, excluded.anchor_uid)
            RETURNING reduced_summary, reduced_source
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
                turn_count,
                node.reduced_summary,
                node.reduced_source,
                time.time(),
                anchor_uid,
            ),
        ).fetchone()
        self._upsert_node_anchors(node.level, node.idx, node.anchor_index)
        ret_summary = str(row[0]) if row is not None and row[0] is not None else None
        ret_source = str(row[1]) if row is not None and row[1] is not None else None
        effective = (
            node
            if (ret_summary == node.reduced_summary and ret_source == node.reduced_source)
            else TreeNode(
                level=node.level,
                idx=node.idx,
                lo_leaf=node.lo_leaf,
                hi_leaf=node.hi_leaf,
                session_id=node.session_id,
                lo_msg_id=node.lo_msg_id,
                hi_msg_id=node.hi_msg_id,
                ts_start=node.ts_start,
                ts_end=node.ts_end,
                digest=node.digest,
                anchor_index=node.anchor_index,
                reduced_summary=ret_summary,
                reduced_source=ret_source,
            )
        )
        if effective.level == 0 and effective.idx == 0:
            self._root_salt_cache = f"{effective.session_id}:{effective.ts_start}"
        self._update_frontier_line_bytes(effective)
        return effective

    def _known_uids(self, uids: Sequence[str]) -> set[str]:
        """Return the subset of ``uids`` already present in ``ingested_uids`` via indexed ``IN`` lookup."""
        cleaned = list(dict.fromkeys(u for u in uids if u))
        if not cleaned:
            return set()
        found: set[str] = set()
        for start in range(0, len(cleaned), _SQL_CHUNK):
            chunk = cleaned[start : start + _SQL_CHUNK]
            ph = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT msg_uid FROM ingested_uids WHERE msg_uid IN ({ph})",
                chunk,
            ).fetchall()
            found.update(str(r[0]) for r in rows)
        return found

    def _has_unseen_uids(self, uids: Sequence[str]) -> bool:
        """True if any UID in ``uids`` is absent from ``ingested_uids`` (SQL ``NOT EXISTS`` anti-join)."""
        cleaned = list(dict.fromkeys(u for u in uids if u))
        if not cleaned:
            return False
        for start in range(0, len(cleaned), _SQL_CHUNK):
            chunk = cleaned[start : start + _SQL_CHUNK]
            vals_sql = ",".join("(?)" for _ in chunk)
            row = self._conn.execute(
                f"""
                WITH target(uid) AS (VALUES {vals_sql})
                SELECT 1
                FROM target t
                WHERE NOT EXISTS (
                    SELECT 1 FROM ingested_uids u WHERE u.msg_uid = t.uid
                )
                LIMIT 1
                """,
                chunk,
            ).fetchone()
            if row is not None:
                return True
        return False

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
        cfg: Optional[AuraConfig] = None,
        prechecked_known_uids: Optional[set[str]] = None,
    ) -> Optional[TreeNode]:
        """Deterministically ingest one logical user turn as the next ``(0, N)`` leaf.

        Idempotent on Hermes's stable ``message_uid`` (surviving compaction copies,
        rotations, and ``/branch``) and ``(session_id, hi_msg_id)`` cursor when
        ``skip_cursor_check`` is False.
        """
        if not rows:
            return None
        resolved_cfg = cfg if cfg is not None else self.config()
        proj: TurnProjection = project_turn(
            session_id,
            rows,
            node_max_bytes=resolved_cfg.node_max_bytes,
            anchor_budget=resolved_cfg.anchor_budget,
            tool_preview_chars=resolved_cfg.tool_preview_chars,
        )
        if proj.lo_msg_id == 0 and proj.hi_msg_id == 0 and not proj.segments:
            return None
        uid_list = [u for u, _ in proj.row_uids]

        def _any_unseen(uids: list[str]) -> bool:
            if not uids:
                return False
            if prechecked_known_uids is not None:
                return any(u not in prechecked_known_uids for u in uids)
            return self._has_unseen_uids(uids)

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
                    has_new_uids = _any_unseen(uid_list)
                    # Compaction tail copy or /branch copy: all message_uids already ingested -> no duplicate leaf
                    if not has_new_uids or existing_sid != proj.session_id:
                        if proj.hi_msg_id > 0:
                            self._set_session_cursor(
                                session_id,
                                proj.hi_msg_id,
                                proj.ts_end,
                                last_prompt_row_id=proj.lo_msg_id,
                            )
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
                    )
                    updated = self._upsert_node(updated, anchor_uid=proj.anchor_uid)
                    self._replace_segments(existing_idx, proj.session_id, proj.segments)
                    self._record_ingested_uids(existing_idx, proj.session_id, proj.row_uids)
                    self._refresh_ancestors(existing_idx, cfg=resolved_cfg)
                    if proj.hi_msg_id > 0:
                        self._set_session_cursor(
                            session_id,
                            proj.hi_msg_id,
                            proj.ts_end,
                            last_prompt_row_id=existing_lo if existing_lo > 0 else proj.lo_msg_id,
                        )
                    if commit:
                        self._conn.commit()
                    return updated
            elif uid_list and not _any_unseen(uid_list):
                if proj.hi_msg_id > 0:
                    self._set_session_cursor(
                        session_id,
                        proj.hi_msg_id,
                        proj.ts_end,
                        last_prompt_row_id=proj.lo_msg_id,
                    )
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
                    )
                    self._upsert_node(updated, anchor_uid=proj.anchor_uid)
                    self._replace_segments(existing_idx, proj.session_id, proj.segments)
                    self._record_ingested_uids(existing_idx, proj.session_id, proj.row_uids)
                    self._refresh_ancestors(existing_idx, cfg=resolved_cfg)
                    if proj.hi_msg_id > 0:
                        self._set_session_cursor(
                            session_id,
                            proj.hi_msg_id,
                            proj.ts_end,
                            last_prompt_row_id=proj.lo_msg_id,
                        )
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
            )
            self._upsert_node(node, anchor_uid=proj.anchor_uid)
            self._insert_segments(leaf_idx, proj.session_id, proj.segments)
            self._record_ingested_uids(leaf_idx, proj.session_id, proj.row_uids)
            self._append_frontier_leaf(node)
            if proj.hi_msg_id > 0:
                self._set_session_cursor(
                    session_id,
                    proj.hi_msg_id,
                    proj.ts_end,
                    last_prompt_row_id=proj.lo_msg_id,
                )
            if commit:
                self._conn.commit()
            return node

    def _replace_segments(self, leaf_idx: int, session_id: str, segments: Sequence[RoleSegment]) -> None:
        self._conn.execute("DELETE FROM segments WHERE leaf_idx = ?", (leaf_idx,))
        self._insert_segments(leaf_idx, session_id, segments)

    def _refresh_ancestors(self, leaf_idx: int, *, cfg: Optional[AuraConfig] = None) -> None:
        """Recompute deterministic digest/anchor_index on existing ancestors of ``leaf_idx`` in ONE CTE fetch."""
        resolved_cfg = cfg if cfg is not None else self.config()
        # Fetch the contiguous existing ancestor path AND both children of every ancestor in ONE recursive CTE.
        rows = self._conn.execute(
            f"""
            WITH RECURSIVE anc(level, idx) AS (
                SELECT 1, ? >> 1
                WHERE EXISTS (SELECT 1 FROM nodes WHERE level = 1 AND idx = (? >> 1))
                UNION ALL
                SELECT a.level + 1, a.idx >> 1
                FROM anc a
                WHERE EXISTS (SELECT 1 FROM nodes WHERE level = a.level + 1 AND idx = (a.idx >> 1))
            ),
            needed(level, idx) AS (
                SELECT level, idx FROM anc
                UNION
                SELECT level - 1, idx << 1 FROM anc
                UNION
                SELECT level - 1, (idx << 1) + 1 FROM anc
            )
            SELECT {_NODE_COLS_N}
            FROM needed k
            JOIN nodes n ON n.level = k.level AND n.idx = k.idx
            ORDER BY n.level ASC, n.idx ASC
            """,
            (int(leaf_idx), int(leaf_idx)),
        ).fetchall()
        if not rows:
            return
        by_key = {(nd.level, nd.idx): nd for nd in self._rows_to_nodes(rows)}
        level = 1
        idx = int(leaf_idx) >> 1
        while True:
            existing = by_key.get((level, idx))
            if existing is None:
                break
            left = by_key.get((level - 1, idx << 1))
            right = by_key.get((level - 1, (idx << 1) + 1))
            if left is None or right is None:
                break
            merged_text, merged_index = merge_nodes(
                left.display_text,
                left.anchor_index,
                right.display_text,
                right.anchor_index,
                node_max_bytes=resolved_cfg.node_max_bytes,
                anchor_budget=resolved_cfg.anchor_budget,
            )
            new_ts_start = left.ts_start or right.ts_start
            new_ts_end = right.ts_end or left.ts_end
            # Short-circuit upward propagation as soon as deterministic merge output is unchanged.
            if (
                merged_text == existing.digest
                and merged_index == existing.anchor_index
                and existing.hi_msg_id == right.hi_msg_id
                and existing.ts_start == new_ts_start
                and existing.ts_end == new_ts_end
            ):
                break
            refreshed = TreeNode(
                level=level,
                idx=idx,
                lo_leaf=left.lo_leaf,
                hi_leaf=right.hi_leaf,
                session_id=right.session_id,
                lo_msg_id=left.lo_msg_id,
                hi_msg_id=right.hi_msg_id,
                ts_start=new_ts_start,
                ts_end=new_ts_end,
                digest=merged_text,
                anchor_index=merged_index,
                reduced_summary=existing.reduced_summary,
                reduced_source=existing.reduced_source,
            )
            by_key[(level, idx)] = self._upsert_node(refreshed)
            level += 1
            idx >>= 1

    def _insert_segments(self, leaf_idx: int, session_id: str, segments: Sequence[RoleSegment]) -> None:
        if not segments:
            return
        self._conn.executemany(
            """
            INSERT INTO segments(leaf_idx, session_id, msg_id, role, text, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [(leaf_idx, session_id, seg.msg_id, seg.role, seg.text, seg.timestamp) for seg in segments],
        )

    def ensure_parent_node(
        self,
        level: int,
        idx: int,
        *,
        cfg: Optional[AuraConfig] = None,
    ) -> Optional[TreeNode]:
        """Ensure internal node ``(level, idx)`` exists deterministically from its two children."""
        if level <= 0:
            return self.get_node(0, idx)
        with self._lock:
            existing = self.get_node(level, idx)
            if existing is not None:
                return existing
            resolved_cfg = cfg if cfg is not None else self.config()
            left = self.ensure_parent_node(level - 1, 2 * idx, cfg=resolved_cfg)
            right = self.ensure_parent_node(level - 1, 2 * idx + 1, cfg=resolved_cfg)
            if left is None or right is None:
                return None
            merged_text, merged_index = merge_nodes(
                left.display_text,
                left.anchor_index,
                right.display_text,
                right.anchor_index,
                node_max_bytes=resolved_cfg.node_max_bytes,
                anchor_budget=resolved_cfg.anchor_budget,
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
            )
            return self._upsert_node(parent)

    def get_children(self, level: int, idx: int) -> tuple[Optional[TreeNode], Optional[TreeNode]]:
        """Fetch both binary-tree children ``(level-1, 2*idx)`` and ``(level-1, 2*idx+1)`` in ONE range query."""
        if level < 1:
            return None, None
        lo_c = int(idx) << 1
        hi_c = lo_c + 1
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_NODE_COLS} FROM nodes WHERE level = ? AND idx BETWEEN ? AND ? ORDER BY idx ASC",
                (int(level) - 1, lo_c, hi_c),
            ).fetchall()
            by_idx = {nd.idx: nd for nd in self._rows_to_nodes(rows)}
            return by_idx.get(lo_c), by_idx.get(hi_c)

    def get_frontier_nodes(self, *, max_bytes: Optional[int] = None) -> list[TreeNode]:
        """Fetch active frontier ``TreeNode``s in exact ``lo_leaf`` order via a direct indexed JOIN.

        When ``max_bytes`` is set, trims to the newest-fitting suffix directly inside SQLite via a
        window running sum on ``line_bytes`` before joining ``node_anchors``.
        """
        with self._lock:
            if max_bytes is not None and max_bytes > 0:
                rows = self._conn.execute(
                    f"""
                    WITH suffix AS (
                        SELECT level, idx, lo_leaf,
                               ROW_NUMBER() OVER (ORDER BY lo_leaf DESC) AS rn,
                               SUM(line_bytes) OVER (
                                   ORDER BY lo_leaf DESC
                                   ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                               ) AS cum_bytes
                        FROM frontier
                    )
                    SELECT {_NODE_COLS_N}
                    FROM suffix s
                    JOIN nodes n ON n.level = s.level AND n.idx = s.idx
                    WHERE s.cum_bytes <= ? OR s.rn = 1
                    ORDER BY s.lo_leaf ASC
                    """,
                    (int(max_bytes),),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"""
                    SELECT {_NODE_COLS_N}
                    FROM frontier f
                    JOIN nodes n ON n.level = f.level AND n.idx = f.idx
                    ORDER BY f.lo_leaf ASC
                    """
                ).fetchall()
            return self._rows_to_nodes(rows)

    def _get_leaves_range(self, lo_leaf: int, hi_leaf: int) -> list[TreeNode]:
        """Fetch leaf nodes in ``[lo_leaf, hi_leaf]`` inclusive in ONE index range scan."""
        rows = self._conn.execute(
            f"""
            SELECT {_NODE_COLS}
            FROM nodes
            WHERE level = 0 AND idx BETWEEN ? AND ?
            ORDER BY idx ASC
            """,
            (int(lo_leaf), int(hi_leaf)),
        ).fetchall()
        return self._rows_to_nodes(rows)

    def _get_nodes_for_parts(self, parts: Sequence[tuple[int, int]]) -> list[TreeNode]:
        """Bulk-fetch an ordered list of ``(level, idx)`` node pairs via native SQLite ``VALUES`` CTE (zero JSON)."""
        if not parts:
            return []
        out_rows: list[tuple[Any, ...]] = []
        chunk_size = _SQL_CHUNK // 2  # 3 params per tuple (ord, level, idx) -> <= 675 vars
        for start in range(0, len(parts), chunk_size):
            chunk = parts[start : start + chunk_size]
            vals_sql = ",".join("(?, ?, ?)" for _ in chunk)
            params: list[int] = []
            for ord_i, (lvl, i) in enumerate(chunk):
                params.extend((ord_i, int(lvl), int(i)))
            rows = self._conn.execute(
                f"""
                WITH fp(ord, level, idx) AS (VALUES {vals_sql})
                SELECT {_NODE_COLS_N}
                FROM fp
                JOIN nodes n ON n.level = fp.level AND n.idx = fp.idx
                ORDER BY fp.ord ASC
                """,
                params,
            ).fetchall()
            out_rows.extend(rows)
        return self._rows_to_nodes(out_rows)

    def _fold_parts_due(
        self,
        parts: list[tuple[int, int]],
        sizes: dict[tuple[int, int], int],
        *,
        total_bytes: int,
        target_bytes: int,
        span_end: int,
        cfg: Optional[AuraConfig] = None,
    ) -> tuple[list[tuple[int, int]], int, list[TreeNode], list[tuple[int, int]], list[tuple[int, int]]]:
        """Fold aligned sibling pairs by scale-invariant due score down to ``target_bytes``.

        Priority maximizes ``d(l, i) = ((T + 1) - i * 2^l) / 2^l = (T + 1) / 2^l - i``
        (``T = span_end``, ties broken oldest-first by slot index) — the unique dimensionless
        (``gamma* = 1``), last-leaf-anchored (``mu* = 1``) Euler-Lagrange optimum for
        scale-invariant ``1 / age`` resolution, executed in ``O(n log n)`` via Python's
        C implicit binary array heap (``heapq``) over linked neighbor indices.
        """
        n = len(parts)
        if n < 2 or total_bytes <= target_bytes:
            return parts, total_bytes, [], [], []

        resolved_cfg = cfg if cfg is not None else self.config()
        view: list[Optional[tuple[int, int]]] = list(parts)
        nxt = [k + 1 for k in range(n)]
        prv = [k - 1 for k in range(n)]
        heap: list[tuple[float, int, tuple[int, int], tuple[int, int]]] = []
        newly_folded: list[TreeNode] = []

        def make_entry(k: int) -> Optional[tuple[float, int, tuple[int, int], tuple[int, int]]]:
            if k < 0 or k >= n:
                return None
            j = nxt[k]
            if j >= n:
                return None
            a = view[k]
            b = view[j]
            if a is None or b is None:
                return None
            l1, i1 = a
            l2, i2 = b
            if l1 != l2 or (i1 & 1) != 0 or i2 != i1 + 1:
                return None
            # Exact power-of-two IEEE-754 division (bit-exact for span_end < 2^52):
            # d(l, i) = (T + 1) / 2^l - i = ((T + 1) - (i << l)) / (1 << l)
            due = ((span_end + 1) - (i1 << l1)) / float(1 << l1)
            return (-due, k, a, b)

        # Build the implicit binary array heap in O(n) C time via heapq.heapify
        heap = [entry for k in range(n - 1) if (entry := make_entry(k)) is not None]
        heapq.heapify(heap)

        def offer(k: int) -> None:
            entry = make_entry(k)
            if entry is not None:
                heapq.heappush(heap, entry)

        while heap and total_bytes > target_bytes:
            _, k, a, b = heapq.heappop(heap)
            j = nxt[k]
            if j >= n or view[k] != a or view[j] != b:
                continue
            l1, i1 = a
            parent = self.ensure_parent_node(l1 + 1, i1 >> 1, cfg=resolved_cfg)
            if parent is None:
                continue
            p_key = (parent.level, parent.idx)
            p_bytes = parent.line_bytes()
            total_bytes = total_bytes - sizes.get(a, 0) - sizes.get(b, 0) + p_bytes
            sizes[p_key] = p_bytes
            view[k] = p_key
            view[j] = None
            nj = nxt[j]
            nxt[k] = nj
            if nj < n:
                prv[nj] = k
            if parent.reduced_summary is None:
                newly_folded.append(parent)
            offer(prv[k])
            offer(k)

        out: list[tuple[int, int]] = []
        removed: list[tuple[int, int]] = []
        added: list[tuple[int, int]] = []
        for orig, cur in zip(parts, view):
            if cur is not None:
                out.append(cur)
            if cur != orig:
                removed.append(orig)
                if cur is not None:
                    added.append(cur)
        return out, total_bytes, newly_folded, removed, added

    def fold_frontier(self, *, context_length: int = 0, cfg: Optional[AuraConfig] = None) -> list[TreeNode]:
        """Fold most-due aligned sibling pairs in ``frontier`` when over ``frontier_high_bytes``.

        O(1) SQL aggregate fast-path (zero node fetches or string formatting on turns below ``high``).
        When folding fires, applies only the minimal delta (removed children / inserted parents) to
        ``frontier`` using ``d(l, i) = (T + 1) / 2^l - i`` down to ``frontier_low_ratio * high``.
        """
        resolved_cfg = cfg if cfg is not None else self.config()
        high = resolved_cfg.effective_frontier_high(context_length)
        target = max(2 * resolved_cfg.node_max_bytes, int(high * resolved_cfg.frontier_low_ratio))

        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(line_bytes), 0), COALESCE(MAX(hi_leaf), -1) FROM frontier"
            ).fetchone()
            cnt = int(row[0] or 0) if row is not None else 0
            total_bytes = int(row[1] or 0) if row is not None else 0
            max_hi = int(row[2] if row is not None and row[2] is not None else -1)
            if cnt < 2 or total_bytes <= high or max_hi < 0:
                return []

            f_rows = self._conn.execute(
                "SELECT level, idx, line_bytes FROM frontier ORDER BY lo_leaf ASC"
            ).fetchall()
            orig_parts: list[tuple[int, int]] = [(int(r[0]), int(r[1])) for r in f_rows]
            sizes: dict[tuple[int, int], int] = {(int(r[0]), int(r[1])): int(r[2]) for r in f_rows}

            _, _, newly_folded, removed, added = self._fold_parts_due(
                orig_parts,
                sizes,
                total_bytes=total_bytes,
                target_bytes=target,
                span_end=max_hi + 1,
                cfg=resolved_cfg,
            )
            if removed or added:
                if removed:
                    self._conn.executemany(
                        "DELETE FROM frontier WHERE level = ? AND idx = ?",
                        removed,
                    )
                if added:
                    self._conn.executemany(
                        "INSERT INTO frontier(lo_leaf, hi_leaf, level, idx, line_bytes) VALUES (?, ?, ?, ?, ?)",
                        [
                            (idx << lvl, ((idx + 1) << lvl) - 1, lvl, idx, sizes[(lvl, idx)])
                            for lvl, idx in added
                        ],
                    )
                self._conn.commit()
        return newly_folded

    def rebalance_frontier(self, *, context_length: int = 0, cfg: Optional[AuraConfig] = None) -> list[TreeNode]:
        """Non-destructively rebuild ``frontier`` from leaves ``[0..leaf_count-1]`` using due-score folding.

        Preserves every existing node and ``reduced_summary`` in ``nodes`` (including cached
        higher-level ancestors for future reuse when the tree grows back into them).
        """
        resolved_cfg = cfg if cfg is not None else self.config()
        high = resolved_cfg.effective_frontier_high(context_length)
        target = max(2 * resolved_cfg.node_max_bytes, int(high * resolved_cfg.frontier_low_ratio))

        with self._lock:
            total = self.leaf_count
            if total == 0:
                self._save_frontier_parts([])
                self._conn.commit()
                return []
            leaves = self._get_leaves_range(0, total - 1)
            if not leaves:
                return []
            parts: list[tuple[int, int]] = [(n.level, n.idx) for n in leaves]
            sizes: dict[tuple[int, int], int] = {(n.level, n.idx): n.line_bytes() for n in leaves}
            total_bytes = sum(sizes.values())
            newly_folded: list[TreeNode] = []
            if total_bytes > high:
                parts, _, newly_folded, _, _ = self._fold_parts_due(
                    parts,
                    sizes,
                    total_bytes=total_bytes,
                    target_bytes=target,
                    span_end=total,
                    cfg=resolved_cfg,
                )
            self._save_frontier_parts(parts, sizes=sizes)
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

    def _fit_span_parts(
        self,
        lo_leaf: int,
        hi_leaf: int,
        max_bytes: int,
        *,
        cfg: Optional[AuraConfig] = None,
    ) -> list[TreeNode]:
        """Build a gap-free due-score frontier strictly covering ``[lo_leaf, hi_leaf]`` within ``max_bytes``.

        Seeds incrementally from existing ``frontier`` rows overlapping ``[lo_leaf, hi_leaf]``
        (decomposing only 0-2 straddling boundary nodes via ``_dyadic_cover``) so already-folded
        branches are reused directly rather than re-folded from raw leaves.
        """
        if hi_leaf < lo_leaf or lo_leaf < 0:
            return []
        resolved_cfg = cfg if cfg is not None else self.config()
        with self._lock:
            f_rows = self._conn.execute(
                """
                SELECT lo_leaf, hi_leaf, level, idx, line_bytes
                FROM frontier
                WHERE hi_leaf >= ? AND lo_leaf <= ?
                ORDER BY lo_leaf ASC
                """,
                (int(lo_leaf), int(hi_leaf)),
            ).fetchall()
            loaded: dict[tuple[int, int], TreeNode] = {}
            if f_rows:
                parts: list[tuple[int, int]] = []
                sizes: dict[tuple[int, int], int] = {}
                boundary_parts: list[tuple[int, int]] = []
                for f_lo, f_hi, f_lvl, f_idx, f_bytes in f_rows:
                    f_lo_i, f_hi_i, f_lvl_i, f_idx_i = int(f_lo), int(f_hi), int(f_lvl), int(f_idx)
                    if f_lo_i >= lo_leaf and f_hi_i <= hi_leaf:
                        pk = (f_lvl_i, f_idx_i)
                        parts.append(pk)
                        sizes[pk] = int(f_bytes)
                    else:
                        sub = self._dyadic_cover(max(f_lo_i, lo_leaf), min(f_hi_i, hi_leaf))
                        parts.extend(sub)
                        boundary_parts.extend(sub)
                if boundary_parts:
                    for b_lvl, b_idx in boundary_parts:
                        if b_lvl > 0:
                            bn = self.ensure_parent_node(b_lvl, b_idx, cfg=resolved_cfg)
                            if bn is not None:
                                loaded[(bn.level, bn.idx)] = bn
                                sizes[(bn.level, bn.idx)] = bn.line_bytes()
                    missing_b = [pk for pk in boundary_parts if pk not in loaded]
                    if missing_b:
                        for bn in self._get_nodes_for_parts(missing_b):
                            loaded[(bn.level, bn.idx)] = bn
                            sizes[(bn.level, bn.idx)] = bn.line_bytes()
            else:
                valid_nodes = self._get_leaves_range(lo_leaf, hi_leaf)
                if not valid_nodes:
                    return []
                parts = [(n.level, n.idx) for n in valid_nodes]
                sizes = {}
                for n in valid_nodes:
                    pk = (n.level, n.idx)
                    loaded[pk] = n
                    sizes[pk] = n.line_bytes()

            if not parts:
                return []
            total_bytes = sum(sizes.get(p, 0) for p in parts)
            target = max(2 * resolved_cfg.node_max_bytes, int(max_bytes * resolved_cfg.frontier_low_ratio))

            if total_bytes > max_bytes:
                parts, total_bytes, newly_folded, _, _ = self._fold_parts_due(
                    parts,
                    sizes,
                    total_bytes=total_bytes,
                    target_bytes=target,
                    span_end=hi_leaf + 1,
                    cfg=resolved_cfg,
                )
                for fn in newly_folded:
                    loaded[(fn.level, fn.idx)] = fn
                if total_bytes > target:
                    # Fallback to maximal aligned dyadic cover if odd span boundary left residual bytes
                    dyadic = self._dyadic_cover(lo_leaf, hi_leaf)
                    if dyadic != parts:
                        for lvl, idx in dyadic:
                            if lvl > 0 and (lvl, idx) not in loaded:
                                dn = self.ensure_parent_node(lvl, idx, cfg=resolved_cfg)
                                if dn is not None:
                                    loaded[(dn.level, dn.idx)] = dn
                        parts = dyadic

            self._conn.commit()
            missing = [pk for pk in parts if pk not in loaded]
            if missing:
                for mn in self._get_nodes_for_parts(missing):
                    loaded[(mn.level, mn.idx)] = mn
            return [loaded[pk] for pk in parts if pk in loaded]

    def _project_frontier_prefix(self, hi_leaf: int, *, max_bytes: Optional[int] = None) -> list[TreeNode]:
        """Pure read-only SQLite range projection of ``frontier`` onto ``[0..hi_leaf]`` inclusive.

        Executed in ONE SQLite query: detects any straddling boundary node via window
        ``MAX(CASE WHEN hi_leaf > ? THEN 1 ELSE 0 END) OVER ()`` and, when none straddles and
        ``max_bytes`` is supplied, trims to the newest-fitting suffix inside SQLite before joining
        ``node_anchors``. Performs ZERO writes or commits.
        """
        if hi_leaf < 0:
            return []
        budget = int(max_bytes) if (max_bytes is not None and max_bytes > 0) else 0
        rows = self._conn.execute(
            f"""
            WITH scoped AS (
                SELECT level, idx, lo_leaf, hi_leaf,
                       ROW_NUMBER() OVER (ORDER BY lo_leaf DESC) AS rn,
                       SUM(line_bytes) OVER (
                           ORDER BY lo_leaf DESC
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                       ) AS cum_bytes,
                       MAX(CASE WHEN hi_leaf > ? THEN 1 ELSE 0 END) OVER () AS has_straddle
                FROM frontier
                WHERE lo_leaf <= ?
            )
            SELECT {_NODE_COLS_N}
            FROM scoped s
            JOIN nodes n ON n.level = s.level AND n.idx = s.idx
            WHERE s.has_straddle = 1 OR ? <= 0 OR s.cum_bytes <= ? OR s.rn = 1
            ORDER BY s.lo_leaf ASC
            """,
            (int(hi_leaf), int(hi_leaf), budget, budget),
        ).fetchall()
        if not rows:
            return []
        nodes = self._rows_to_nodes(rows)
        if nodes[-1].hi_leaf <= hi_leaf:
            return nodes
        # Decompose the single straddling rightmost node strictly within <= hi_leaf
        straddler = nodes[-1]
        dyadic = self._dyadic_cover(straddler.lo_leaf, hi_leaf)
        return nodes[:-1] + self._get_nodes_for_parts(dyadic)

    def render_frontier_with_hint(
        self,
        *,
        lo_leaf: int = 0,
        hi_leaf: Optional[int] = None,
        max_bytes: Optional[int] = None,
        context_length: int = 0,
        include_reduce_hint: bool = True,
        read_only: bool = False,
    ) -> tuple[str, str]:
        """Render ``(passive_frontier_lines, active_reduce_hint)`` separately.

        Keeping the active ``aura_reduce`` prompt outside the passive ``<K>...</K>`` archive
        box prevents active maintenance instructions from colliding with the passive-data rule.
        """
        cfg = self.config()
        budget = max_bytes if max_bytes is not None else cfg.effective_frontier_high(context_length)
        with self._lock:
            total = self.leaf_count
            if total == 0:
                return "", ""
            end = (total - 1) if hi_leaf is None else min(hi_leaf, total - 1)
            if end < lo_leaf:
                return "", ""

            full_frontier_view = False
            if lo_leaf == 0 and read_only:
                nodes = self._project_frontier_prefix(end, max_bytes=budget)
                full_frontier_view = end == total - 1
            elif lo_leaf == 0 and end == total - 1:
                self.fold_frontier(context_length=context_length, cfg=cfg)
                nodes = self.get_frontier_nodes(max_bytes=budget)
                full_frontier_view = True
            else:
                nodes = self._fit_span_parts(lo_leaf, end, budget, cfg=cfg)

            if not nodes:
                return "", ""

            lines = [n.render_line() for n in nodes]
            used = 0
            kept_rev: list[str] = []
            for line in reversed(lines):
                b = len(line.encode("utf-8")) + 1
                if kept_rev and used + b > budget:
                    break
                kept_rev.append(line)
                used += b
            kept = list(reversed(kept_rev))

            hint = ""
            if include_reduce_hint and not cfg.aux_summary:
                if full_frontier_view and len(kept) == len(nodes):
                    ready_list = self.list_ready_reductions_bottom_up(limit=1)
                    ready_node = ready_list[0] if ready_list else None
                else:
                    ready_node = self._first_ready_reduction_under([(n.level, n.idx) for n in nodes if n.level >= 1])
                if ready_node is not None:
                    hint = (
                        f"Reduction due: call aura_reduce(level={ready_node.level}, idx={ready_node.idx}, summary=...) "
                        f"to write a concise summary line for turns {ready_node.lo_leaf}..{ready_node.hi_leaf}."
                    )
            return "\n".join(kept), hint

    def render_frontier(
        self,
        *,
        lo_leaf: int = 0,
        hi_leaf: Optional[int] = None,
        max_bytes: Optional[int] = None,
        context_length: int = 0,
        include_reduce_hint: bool = True,
        read_only: bool = False,
    ) -> str:
        """Render the chronological binary-tree frontier covering ``[lo_leaf, hi_leaf]``."""
        body, hint = self.render_frontier_with_hint(
            lo_leaf=lo_leaf,
            hi_leaf=hi_leaf,
            max_bytes=max_bytes,
            context_length=context_length,
            include_reduce_hint=include_reduce_hint,
            read_only=read_only,
        )
        if not body:
            return ""
        return f"{body}\n{hint}" if hint else body

    def _first_ready_reduction_under(self, parts: Sequence[tuple[int, int]]) -> Optional[TreeNode]:
        """Return the lowest-level ready unreduced node strictly under ``parts`` via native ``VALUES`` CTE."""
        branch_parts = [(int(lvl), int(i)) for lvl, i in parts if int(lvl) >= 1]
        if not branch_parts:
            return None
        best_row: Optional[tuple[Any, ...]] = None
        for start in range(0, len(branch_parts), _SQL_CHUNK):
            chunk = branch_parts[start : start + _SQL_CHUNK]
            vals_sql = ",".join("(?, ?)" for _ in chunk)
            params: list[int] = []
            for lvl, i in chunk:
                params.extend((lvl, i))
            row = self._conn.execute(
                f"""
                WITH RECURSIVE subtree(level, idx) AS (
                    VALUES {vals_sql}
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
                SELECT {_NODE_COLS_N}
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
                LIMIT 1
                """,
                params,
            ).fetchone()
            if row is not None and (best_row is None or (int(row[0]), int(row[1])) < (int(best_row[0]), int(best_row[1]))):
                best_row = row
        return self._row_to_node(best_row) if best_row is not None else None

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
                + f"""
                SELECT {_NODE_COLS_N}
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
            return self._rows_to_nodes(rows)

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
                node = self.ensure_parent_node(level, idx, cfg=cfg)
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
                "UPDATE nodes SET reduced_summary = ?, reduced_source = ? WHERE level = ? AND idx = ?",
                (cleaned, source, int(level), int(idx)),
            )
            updated = TreeNode(
                level=node.level,
                idx=node.idx,
                lo_leaf=node.lo_leaf,
                hi_leaf=node.hi_leaf,
                session_id=node.session_id,
                lo_msg_id=node.lo_msg_id,
                hi_msg_id=node.hi_msg_id,
                ts_start=node.ts_start,
                ts_end=node.ts_end,
                digest=node.digest,
                anchor_index=node.anchor_index,
                reduced_summary=cleaned,
                reduced_source=source,
            )
            self._update_frontier_line_bytes(updated)
            self._conn.commit()
            return {
                "ok": True,
                "node": f"L{level}:{idx}",
                "span": f"{node.lo_leaf}..{node.hi_leaf}",
                "source": source,
                "summary": cleaned,
                "rendered": updated.render_line(),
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
                node = self.ensure_parent_node(level, idx, cfg=cfg)
            if node is None:
                return {"ok": False, "error": f"node L{level}:{idx} not found"}

            if level > 0:
                eff_depth = min(step_depth, level)
                target_level = level - eff_depth
                start_idx = idx << eff_depth
                end_idx = (idx + 1) << eff_depth
                if target_level == 0:
                    child_nodes = self._get_leaves_range(start_idx, end_idx - 1)
                else:
                    existing_rows = self._conn.execute(
                        f"""
                        SELECT {_NODE_COLS}
                        FROM nodes
                        WHERE level = ? AND idx BETWEEN ? AND ?
                        ORDER BY idx ASC
                        """,
                        (int(target_level), int(start_idx), int(end_idx - 1)),
                    ).fetchall()
                    by_idx = {nd.idx: nd for nd in self._rows_to_nodes(existing_rows)}
                    child_nodes = []
                    for c_idx in range(start_idx, end_idx):
                        c = by_idx.get(c_idx)
                        if c is None:
                            c = self.ensure_parent_node(target_level, c_idx, cfg=cfg)
                        if c is not None:
                            child_nodes.append(c)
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
                    prompt_ids = self._collect_timeline_prompt_ids(
                        msgs_repo,
                        session_id,
                        after_row_id=lo_msg_id,
                        page_limit=10,
                        max_pages=1,
                    )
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

    @staticmethod
    def _fmt_frontier(fl: Any, fi: Any) -> Optional[str]:
        return f"L{int(fl)}:{int(fi)}" if fl is not None and fi is not None else None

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

        Returns hits tagged with their covering frontier node ``L<fl>:<fi>`` (resolved directly in
        SQLite via ``LEFT JOIN frontier``), exact coordinates, role, date, and ``(session_id, msg_id)``.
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
            hits: list[dict[str, Any]] = []

            if norm_mode == "anchor":
                hits = self._recall_anchor(q, scope_lo, scope_hi, lim)
            elif norm_mode == "regex":
                try:
                    rx = re.compile(q, re.IGNORECASE)
                except re.error as exc:
                    return {"ok": False, "error": f"invalid regex: {exc}"}
                hits = self._recall_regex(rx, scope_lo, scope_hi, norm_role, lim)
            else:
                hits = self._recall_fts(q, scope_lo, scope_hi, norm_role, lim)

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
        *,
        tokens: Optional[Sequence[str]] = None,
    ) -> list[dict[str, Any]]:
        """Exact/substring match over normalized ``node_anchors`` via SQLite ``CROSS JOIN`` CTE (zero JSON)."""
        raw_tokens = list(tokens) if tokens is not None else [t for t in re.split(r"\s+", query.strip()) if t]
        needles = list(dict.fromkeys(t.lower() for t in raw_tokens if t))
        if not needles:
            return []
        vals_sql = ",".join("(?)" for _ in needles)
        where = [
            "a.level = 0",
            "a.kind IN ('anchors', 'files', 'spills', 'errors')",
            "instr(a.value_lc, nd.tok) > 0",
        ]
        params: list[Any] = list(needles)
        if scope_lo is not None and scope_hi is not None:
            where.append("a.idx BETWEEN ? AND ?")
            params.extend([scope_lo, scope_hi])
        params.append(limit)
        sql = f"""
            WITH needles(tok) AS (VALUES {vals_sql}),
            matched_items AS MATERIALIZED (
                SELECT a.idx, a.value, nd.tok
                FROM node_anchors a
                CROSS JOIN needles nd
                WHERE {' AND '.join(where)}
            ),
            grouped AS (
                SELECT idx
                FROM matched_items
                GROUP BY idx
                HAVING COUNT(DISTINCT tok) = (SELECT COUNT(*) FROM needles)
                ORDER BY idx DESC
                LIMIT ?
            )
            SELECT n.idx, n.lo_leaf, n.session_id, n.lo_msg_id, n.ts_start,
                   n.digest, n.reduced_summary, f.level, f.idx,
                   (
                       SELECT GROUP_CONCAT(val, char(31))
                       FROM (SELECT DISTINCT value AS val FROM matched_items mi WHERE mi.idx = g.idx LIMIT 6)
                   ) AS matched_vals
            FROM grouped g
            JOIN nodes n ON n.level = 0 AND n.idx = g.idx
            LEFT JOIN frontier f ON n.lo_leaf BETWEEN f.lo_leaf AND f.hi_leaf
            ORDER BY n.idx DESC
        """
        hits: list[dict[str, Any]] = []
        for i, lo_l, sid, lo_m, ts_s, dig, red_s, fl, fi, matched_vals in self._conn.execute(sql, params):
            matched = [s for s in str(matched_vals or "").split("\x1f") if s]
            hits.append({
                "kind": "anchor",
                "frontier_node": self._fmt_frontier(fl, fi),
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

    def _format_node_hit(self, nr: tuple[Any, ...]) -> dict[str, Any]:
        lvl, i, lo_l, hi_l, sid, lo_m, ts_s, dig, red_s, fl, fi = nr
        return {
            "kind": "node",
            "frontier_node": self._fmt_frontier(fl, fi),
            "node": f"L{int(lvl)}:{int(i)}",
            "span": [int(lo_l), int(hi_l)],
            "role": "summary",
            "date": format_date(float(ts_s or 0.0)),
            "session_id": str(sid),
            "msg_id": int(lo_m),
            "snippet": one_line(str(red_s or dig), 260),
            "zoom_hint": f"aura_zoom(level={int(lvl)}, idx={int(i)})",
        }

    _CHANNEL_TIE_PRIORITY: dict[str, int] = {
        "anchor": 6,
        "summary": 5,
        "assistant": 4,
        "user": 3,
        "tool_result": 2,
        "tool_call": 1,
    }

    @classmethod
    def _select_submodular_hits(
        cls,
        candidates: Sequence[tuple[str, int, int, dict[str, Any]]],
        limit: int,
    ) -> list[dict[str, Any]]:
        """Parameter-free greedy maximizer of submodular ``(channel, leaf)`` coverage utility.

        Each candidate is ``(channel, within_channel_rank, leaf_coord, hit_dict)`` where
        ``within_channel_rank >= 1`` is strictly scale-invariant (eliminating cross-role BM25
        document-length distortion). Marginal utility:
            ``Delta U(h | S) = 1 / (r_c(h) * (1 + n_c(S)) * (1 + n_leaf(S)))``
        with deterministic semantic tie-break ``anchor > summary > assistant > user > tool_result > tool_call``
        and recency (newest leaf).
        """
        if not candidates or limit <= 0:
            return []
        chosen: list[dict[str, Any]] = []
        used: set[int] = set()
        role_cnt: dict[str, int] = {}
        leaf_cnt: dict[int, int] = {}
        prio_map = cls._CHANNEL_TIE_PRIORITY
        while len(chosen) < limit:
            best_score: Optional[tuple[float, int, int]] = None
            best_idx: Optional[int] = None
            for i, (ch, r_c, l_coord, _hit) in enumerate(candidates):
                if i in used:
                    continue
                marginal = 1.0 / (max(1, r_c) * (1 + role_cnt.get(ch, 0)) * (1 + leaf_cnt.get(l_coord, 0)))
                score = (marginal, prio_map.get(ch, 0), l_coord)
                if best_score is None or score > best_score:
                    best_score = score
                    best_idx = i
            if best_idx is None:
                break
            used.add(best_idx)
            ch, _r_c, l_coord, hit = candidates[best_idx]
            role_cnt[ch] = role_cnt.get(ch, 0) + 1
            leaf_cnt[l_coord] = leaf_cnt.get(l_coord, 0) + 1
            chosen.append(hit)
        return chosen

    def _recall_fts(
        self,
        query: str,
        scope_lo: Optional[int],
        scope_hi: Optional[int],
        role: Optional[str],
        limit: int,
    ) -> list[dict[str, Any]]:
        if not self._fts_enabled:
            rx = re.compile(re.escape(query), re.IGNORECASE)
            return self._recall_regex(rx, scope_lo, scope_hi, role, limit)

        fts_expr = _fts_query_safe(query)
        or_expr = _fts_or_query(query)

        # Dedicated chapter-summary search when role='summary' (branches first, leaves fallback in ONE query)
        if role == "summary":
            if not fts_expr:
                return []
            node_rows = self._run_node_fts(fts_expr, scope_lo, scope_hi, limit, min_level=0, prefer_branches=True)
            if not node_rows and or_expr and or_expr != fts_expr:
                node_rows = self._run_node_fts(or_expr, scope_lo, scope_hi, limit, min_level=0, prefer_branches=True)
            branch_rows = [nr for nr in node_rows if int(nr[0]) >= 1]
            chosen = branch_rows if branch_rows else node_rows
            return [self._format_node_hit(nr) for nr in chosen[:limit]]

        candidates: list[tuple[str, int, int, dict[str, Any]]] = []
        single_leaf_scope = scope_lo is not None and scope_hi is not None and scope_lo == scope_hi
        dedupe_partition = "role, msg_id" if single_leaf_scope else "role, leaf_idx"

        q_anchors = extract_anchors(query, limit=4) if role is None else []

        def _run_unified_fts(expr: str, include_anchors: bool) -> list[tuple[Any, ...]]:
            ctes: list[str] = []
            unions: list[str] = []
            params: list[Any] = []

            if include_anchors and q_anchors:
                needles = list(dict.fromkeys(t.lower() for t in q_anchors if t))
                if needles:
                    vals_sql = ",".join("(?)" for _ in needles)
                    a_where = [
                        "a.level = 0",
                        "a.kind IN ('anchors', 'files', 'spills', 'errors')",
                        "instr(a.value_lc, nd.tok) > 0",
                    ]
                    params.extend(needles)
                    if scope_lo is not None and scope_hi is not None:
                        a_where.append("a.idx BETWEEN ? AND ?")
                        params.extend([scope_lo, scope_hi])
                    params.append(limit)
                    ctes.append(
                        f"""
                        anchor_needles(tok) AS (VALUES {vals_sql}),
                        anchor_matches AS MATERIALIZED (
                            SELECT a.idx, a.value, nd.tok
                            FROM node_anchors a
                            CROSS JOIN anchor_needles nd
                            WHERE {' AND '.join(a_where)}
                        ),
                        anchor_grouped AS (
                            SELECT idx,
                                   ROW_NUMBER() OVER (ORDER BY idx DESC) AS ch_rank
                            FROM anchor_matches
                            GROUP BY idx
                            HAVING COUNT(DISTINCT tok) = (SELECT COUNT(*) FROM anchor_needles)
                            ORDER BY idx DESC
                            LIMIT ?
                        )
                        """
                    )
                    unions.append(
                        """
                        SELECT 'anchor' AS chan, ag.ch_rank, 0 AS n_level, n.idx AS n_idx,
                               n.lo_leaf, n.hi_leaf, n.session_id, n.lo_msg_id AS msg_id,
                               n.ts_start AS ts, COALESCE(n.reduced_summary, n.digest) AS body,
                               (
                                   SELECT GROUP_CONCAT(val, char(31))
                                   FROM (SELECT DISTINCT value AS val FROM anchor_matches am WHERE am.idx = ag.idx LIMIT 6)
                               ) AS extra
                        FROM anchor_grouped ag
                        JOIN nodes n ON n.level = 0 AND n.idx = ag.idx
                        """
                    )

            if role is None and expr:
                n_where = ["nodes_fts MATCH ?"]
                params.append(expr)
                if scope_lo is not None and scope_hi is not None:
                    n_where.append("n.hi_leaf >= ? AND n.lo_leaf <= ?")
                    params.extend([scope_lo, scope_hi])
                params.append(limit)
                ctes.append(
                    f"""
                    node_hits AS (
                        SELECT n.level, n.idx, n.lo_leaf, n.hi_leaf, n.session_id, n.lo_msg_id,
                               n.ts_start, COALESCE(n.reduced_summary, n.digest) AS body,
                               ROW_NUMBER() OVER (
                                   ORDER BY (n.level >= 1) DESC, bm25(nodes_fts) ASC, n.level DESC, n.idx DESC
                               ) AS ch_rank
                        FROM nodes_fts
                        JOIN nodes n ON n.node_id = nodes_fts.rowid
                        WHERE {' AND '.join(n_where)}
                        ORDER BY (n.level >= 1) DESC, bm25(nodes_fts) ASC, n.level DESC, n.idx DESC
                        LIMIT ?
                    )
                    """
                )
                unions.append(
                    """
                    SELECT CASE WHEN nh.level >= 1 THEN 'summary' ELSE 'summary_leaf' END AS chan,
                           nh.ch_rank, nh.level AS n_level, nh.idx AS n_idx,
                           nh.lo_leaf, nh.hi_leaf, nh.session_id, nh.lo_msg_id AS msg_id,
                           nh.ts_start AS ts, nh.body, '' AS extra
                    FROM node_hits nh
                    """
                )

            if expr:
                s_where = ["segments_fts MATCH ?"]
                params.append(expr)
                if scope_lo is not None and scope_hi is not None:
                    s_where.append("s.leaf_idx BETWEEN ? AND ?")
                    params.extend([scope_lo, scope_hi])
                if role is not None:
                    s_where.append("s.role = ?")
                    params.append(role)
                params.append(limit)
                ctes.append(
                    f"""
                    seg_hits AS (
                        SELECT s.leaf_idx, s.session_id, s.msg_id, s.role, s.text, s.timestamp,
                               bm25(segments_fts) AS rank
                        FROM segments_fts
                        JOIN segments s ON s.seg_id = segments_fts.rowid
                        WHERE {' AND '.join(s_where)}
                    ),
                    seg_per_unit AS (
                        SELECT leaf_idx, session_id, msg_id, role, text, timestamp, rank,
                               ROW_NUMBER() OVER (
                                   PARTITION BY {dedupe_partition}
                                   ORDER BY rank ASC, msg_id DESC
                               ) AS unit_rn
                        FROM seg_hits
                    ),
                    seg_by_role AS (
                        SELECT leaf_idx, session_id, msg_id, role, text, timestamp,
                               ROW_NUMBER() OVER (
                                   PARTITION BY role
                                   ORDER BY rank ASC, leaf_idx DESC, msg_id DESC
                               ) AS ch_rank
                        FROM seg_per_unit
                        WHERE unit_rn = 1
                    ),
                    seg_top AS (
                        SELECT leaf_idx, session_id, msg_id, role, text, timestamp, ch_rank
                        FROM seg_by_role
                        WHERE ch_rank <= ?
                    )
                    """
                )
                unions.append(
                    """
                    SELECT sb.role AS chan, sb.ch_rank, 0 AS n_level, sb.leaf_idx AS n_idx,
                           sb.leaf_idx AS lo_leaf, sb.leaf_idx AS hi_leaf,
                           sb.session_id, sb.msg_id, sb.timestamp AS ts, sb.text AS body, '' AS extra
                    FROM seg_top sb
                    """
                )

            if not unions:
                return []
            sql = (
                f"WITH {', '.join(ctes)}, "
                f"combined AS ({' UNION ALL '.join(unions)}) "
                "SELECT c.chan, c.ch_rank, c.n_level, c.n_idx, c.lo_leaf, c.hi_leaf, "
                "       c.session_id, c.msg_id, c.ts, c.body, c.extra, f.level, f.idx "
                "FROM combined c "
                "LEFT JOIN frontier f ON c.lo_leaf BETWEEN f.lo_leaf AND f.hi_leaf"
            )
            try:
                return self._conn.execute(sql, params).fetchall()
            except sqlite3.DatabaseError:
                return []

        rows = _run_unified_fts(fts_expr, include_anchors=True)
        has_fts_chan = any(r[0] != "anchor" for r in rows)
        if not has_fts_chan and or_expr and or_expr != fts_expr:
            rows.extend(_run_unified_fts(or_expr, include_anchors=False))

        leaf_summary_backfill: list[tuple[str, int, int, dict[str, Any]]] = []
        branch_rank = 0
        for chan, ch_rank, n_lvl, n_idx, lo_l, hi_l, sid, mid, ts, body, extra, fl, fi in rows:
            chan_s = str(chan)
            if chan_s == "anchor":
                matched = [s for s in str(extra or "").split("\x1f") if s]
                hit = {
                    "kind": "anchor",
                    "frontier_node": self._fmt_frontier(fl, fi),
                    "leaf": f"L0:{int(n_idx)}",
                    "leaf_idx": int(n_idx),
                    "role": "anchor",
                    "date": format_date(float(ts or 0.0)),
                    "session_id": str(sid),
                    "msg_id": int(mid),
                    "matched_anchors": matched[:6],
                    "snippet": one_line(str(body), 260),
                    "zoom_hint": f"aura_zoom(level=0, idx={int(n_idx)})",
                }
                candidates.append(("anchor", int(ch_rank), int(n_idx), hit))
            elif chan_s in ("summary", "summary_leaf"):
                hit = {
                    "kind": "node",
                    "frontier_node": self._fmt_frontier(fl, fi),
                    "node": f"L{int(n_lvl)}:{int(n_idx)}",
                    "span": [int(lo_l), int(hi_l)],
                    "role": "summary",
                    "date": format_date(float(ts or 0.0)),
                    "session_id": str(sid),
                    "msg_id": int(mid),
                    "snippet": one_line(str(body), 260),
                    "zoom_hint": f"aura_zoom(level={int(n_lvl)}, idx={int(n_idx)})",
                }
                if chan_s == "summary":
                    branch_rank += 1
                    candidates.append(("summary", branch_rank, int(hi_l), hit))
                else:
                    leaf_summary_backfill.append(("summary", int(ch_rank), int(hi_l), hit))
            else:
                hit = {
                    "kind": "segment",
                    "frontier_node": self._fmt_frontier(fl, fi),
                    "leaf": f"L0:{int(n_idx)}",
                    "leaf_idx": int(n_idx),
                    "role": chan_s,
                    "date": format_date(float(ts or 0.0)),
                    "session_id": str(sid),
                    "msg_id": int(mid),
                    "snippet": one_line(str(body), 260),
                    "zoom_hint": f"aura_zoom(level=0, idx={int(n_idx)}, msg_id={int(mid)})",
                }
                candidates.append((chan_s, int(ch_rank), int(n_idx), hit))

        if len(candidates) < limit and role is None and leaf_summary_backfill:
            for offset, (_ch, _rc, hi_coord, hit) in enumerate(leaf_summary_backfill, start=1):
                candidates.append(("summary", branch_rank + offset, hi_coord, hit))

        return self._select_submodular_hits(candidates, limit)

    def _run_node_fts(
        self,
        expr: str,
        scope_lo: Optional[int],
        scope_hi: Optional[int],
        limit: int,
        *,
        min_level: int = 0,
        prefer_branches: bool = False,
    ) -> list[tuple[Any, ...]]:
        where = ["nodes_fts MATCH ?", "n.level >= ?"]
        params: list[Any] = [expr, int(min_level)]
        if scope_lo is not None and scope_hi is not None:
            where.append("n.hi_leaf >= ? AND n.lo_leaf <= ?")
            params.extend([scope_lo, scope_hi])
        params.append(limit)
        order_prefix = "(n.level >= 1) DESC, " if prefer_branches else ""
        sql = f"""
            WITH matched AS (
                SELECT n.level, n.idx, n.lo_leaf, n.hi_leaf, n.session_id, n.lo_msg_id,
                       n.ts_start, n.digest, n.reduced_summary, bm25(nodes_fts) AS rank
                FROM nodes_fts
                JOIN nodes n
                  ON n.node_id = nodes_fts.rowid
                WHERE {' AND '.join(where)}
                ORDER BY {order_prefix}bm25(nodes_fts) ASC, n.level DESC, n.idx DESC
                LIMIT ?
            )
            SELECT m.level, m.idx, m.lo_leaf, m.hi_leaf, m.session_id, m.lo_msg_id,
                   m.ts_start, m.digest, m.reduced_summary, f.level, f.idx
            FROM matched m
            LEFT JOIN frontier f ON m.lo_leaf BETWEEN f.lo_leaf AND f.hi_leaf
            ORDER BY {order_prefix.replace('n.', 'm.')}m.rank ASC, m.level DESC, m.idx DESC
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
    ) -> list[dict[str, Any]]:
        pat = rx.pattern
        if role == "summary":
            where = ["n.level >= 1", "COALESCE(n.reduced_summary, n.digest, '') REGEXP ?"]
            params: list[Any] = [pat]
            if scope_lo is not None and scope_hi is not None:
                where.append("n.hi_leaf >= ? AND n.lo_leaf <= ?")
                params.extend([scope_lo, scope_hi])
            params.append(limit)
            sql = f"""
                WITH matched AS (
                    SELECT n.level, n.idx, n.lo_leaf, n.hi_leaf, n.session_id, n.lo_msg_id,
                           n.ts_start, n.digest, n.reduced_summary
                    FROM nodes n
                    WHERE {' AND '.join(where)}
                    ORDER BY n.level DESC, n.idx DESC
                    LIMIT ?
                )
                SELECT m.level, m.idx, m.lo_leaf, m.hi_leaf, m.session_id, m.lo_msg_id,
                       m.ts_start, m.digest, m.reduced_summary, f.level, f.idx
                FROM matched m
                LEFT JOIN frontier f ON m.lo_leaf BETWEEN f.lo_leaf AND f.hi_leaf
                ORDER BY m.level DESC, m.idx DESC
            """
            return [self._format_node_hit(nr) for nr in self._conn.execute(sql, params)]

        s_where = ["text REGEXP ?"]
        params = [pat]
        if scope_lo is not None and scope_hi is not None:
            s_where.append("leaf_idx BETWEEN ? AND ?")
            params.extend([scope_lo, scope_hi])
        if role is not None:
            s_where.append("role = ?")
            params.append(role)
        single_leaf_scope = scope_lo is not None and scope_hi is not None and scope_lo == scope_hi
        dedupe_partition = "role, msg_id" if single_leaf_scope else "role, leaf_idx"

        ctes = [
            f"""
            seg_matched AS (
                SELECT leaf_idx, session_id, msg_id, role, text, timestamp, seg_id,
                       ROW_NUMBER() OVER (
                           PARTITION BY {dedupe_partition}
                           ORDER BY seg_id DESC
                       ) AS unit_rn
                FROM segments
                WHERE {' AND '.join(s_where)}
            ),
            seg_by_role AS (
                SELECT leaf_idx, session_id, msg_id, role, text, timestamp,
                       ROW_NUMBER() OVER (
                           PARTITION BY role
                           ORDER BY leaf_idx DESC, seg_id DESC
                       ) AS ch_rank
                FROM seg_matched
                WHERE unit_rn = 1
            ),
            seg_top AS (
                SELECT leaf_idx, session_id, msg_id, role, text, timestamp, ch_rank
                FROM seg_by_role
                WHERE ch_rank <= ?
            )
            """
        ]
        unions = [
            """
            SELECT sb.role AS chan, sb.ch_rank, 0 AS n_level, sb.leaf_idx AS n_idx,
                   sb.leaf_idx AS lo_leaf, sb.leaf_idx AS hi_leaf,
                   sb.session_id, sb.msg_id, sb.timestamp AS ts, sb.text AS body
            FROM seg_top sb
            """
        ]
        params.append(limit)
        if role is None:
            n_where = ["n.level >= 1", "COALESCE(n.reduced_summary, n.digest, '') REGEXP ?"]
            params.append(pat)
            if scope_lo is not None and scope_hi is not None:
                n_where.append("n.hi_leaf >= ? AND n.lo_leaf <= ?")
                params.extend([scope_lo, scope_hi])
            params.append(limit)
            ctes.append(
                f"""
                node_matched AS (
                    SELECT n.level, n.idx, n.lo_leaf, n.hi_leaf, n.session_id, n.lo_msg_id,
                           n.ts_start, COALESCE(n.reduced_summary, n.digest) AS body,
                           ROW_NUMBER() OVER (ORDER BY n.level DESC, n.idx DESC) AS ch_rank
                    FROM nodes n
                    WHERE {' AND '.join(n_where)}
                    ORDER BY n.level DESC, n.idx DESC
                    LIMIT ?
                )
                """
            )
            unions.append(
                """
                SELECT 'summary' AS chan, nm.ch_rank, nm.level AS n_level, nm.idx AS n_idx,
                       nm.lo_leaf, nm.hi_leaf, nm.session_id, nm.lo_msg_id AS msg_id,
                       nm.ts_start AS ts, nm.body
                FROM node_matched nm
                """
            )
        sql = (
            f"WITH {', '.join(ctes)}, "
            f"combined AS ({' UNION ALL '.join(unions)}) "
            "SELECT c.chan, c.ch_rank, c.n_level, c.n_idx, c.lo_leaf, c.hi_leaf, "
            "       c.session_id, c.msg_id, c.ts, c.body, f.level, f.idx "
            "FROM combined c "
            "LEFT JOIN frontier f ON c.lo_leaf BETWEEN f.lo_leaf AND f.hi_leaf"
        )
        candidates: list[tuple[str, int, int, dict[str, Any]]] = []
        for chan, ch_rank, n_lvl, n_idx, lo_l, hi_l, sid, mid, ts, body, fl, fi in self._conn.execute(sql, params):
            chan_s = str(chan)
            if chan_s == "summary":
                hit = {
                    "kind": "node",
                    "frontier_node": self._fmt_frontier(fl, fi),
                    "node": f"L{int(n_lvl)}:{int(n_idx)}",
                    "span": [int(lo_l), int(hi_l)],
                    "role": "summary",
                    "date": format_date(float(ts or 0.0)),
                    "session_id": str(sid),
                    "msg_id": int(mid),
                    "snippet": one_line(str(body), 260),
                    "zoom_hint": f"aura_zoom(level={int(n_lvl)}, idx={int(n_idx)})",
                }
                candidates.append(("summary", int(ch_rank), int(hi_l), hit))
            else:
                hit = {
                    "kind": "segment",
                    "frontier_node": self._fmt_frontier(fl, fi),
                    "leaf": f"L0:{int(n_idx)}",
                    "leaf_idx": int(n_idx),
                    "role": chan_s,
                    "date": format_date(float(ts or 0.0)),
                    "session_id": str(sid),
                    "msg_id": int(mid),
                    "snippet": one_line(str(body), 260),
                    "zoom_hint": f"aura_zoom(level=0, idx={int(n_idx)}, msg_id={int(mid)})",
                }
                candidates.append((chan_s, int(ch_rank), int(n_idx), hit))

        return self._select_submodular_hits(candidates, limit)

    def find_focus_nodes(self, topic: str, *, before_leaf: int, limit: int = 2) -> list[TreeNode]:
        """Find deep historical nodes (``hi_leaf < before_leaf``, ``level >= 1``) matching ``topic`` in ONE SQL query."""
        q = (topic or "").strip()
        if not q or before_leaf <= 0 or limit <= 0:
            return []
        fts_expr = _fts_query_safe(q)
        or_expr = _fts_or_query(q)
        tokens = list(dict.fromkeys(tok.lower() for tok in q.split() if len(tok) >= 2))

        def _run_combined(expr: str) -> list[TreeNode]:
            ctes: list[str] = []
            unions: list[str] = []
            params: list[Any] = []
            if self._fts_enabled and expr:
                ctes.append(
                    """
                    fts_hits AS MATERIALIZED (
                        SELECT n.node_id, bm25(nodes_fts) AS rank_val
                        FROM nodes_fts
                        JOIN nodes n ON n.node_id = nodes_fts.rowid
                        WHERE nodes_fts MATCH ?
                          AND n.level >= 1
                          AND n.hi_leaf < ?
                        ORDER BY bm25(nodes_fts) ASC, n.level DESC, n.idx DESC
                        LIMIT ?
                    )
                    """
                )
                params.extend([expr, int(before_leaf), int(limit)])
                unions.append("SELECT node_id, 0 AS prio, rank_val FROM fts_hits")
            if tokens:
                ph = ",".join("?" for _ in tokens)
                anti = "AND NOT EXISTS (SELECT 1 FROM fts_hits f WHERE f.node_id = n.node_id)" if unions else ""
                ctes.append(
                    f"""
                    anchor_hits AS (
                        SELECT n.node_id, -CAST(COUNT(DISTINCT na.value_lc) AS REAL) AS rank_val
                        FROM node_anchors na
                        JOIN nodes n ON n.level = na.level AND n.idx = na.idx
                        WHERE na.level >= 1
                          AND n.hi_leaf < ?
                          AND na.value_lc IN ({ph})
                          {anti}
                        GROUP BY n.node_id
                        ORDER BY COUNT(DISTINCT na.value_lc) DESC, n.level DESC, n.idx DESC
                        LIMIT ?
                    )
                    """
                )
                params.extend([int(before_leaf), *tokens, int(limit)])
                unions.append("SELECT node_id, 1 AS prio, rank_val FROM anchor_hits")
            if not unions:
                return []
            sql = (
                f"WITH {', '.join(ctes)}, "
                f"picked AS ({' UNION ALL '.join(unions)}) "
                f"SELECT {_NODE_COLS_N} "
                "FROM picked p "
                "JOIN nodes n ON n.node_id = p.node_id "
                "ORDER BY p.prio ASC, p.rank_val ASC, n.level DESC, n.idx DESC "
                "LIMIT ?"
            )
            params.append(int(limit))
            try:
                rows = self._conn.execute(sql, params).fetchall()
                return self._rows_to_nodes(rows)
            except sqlite3.DatabaseError:
                return []

        with self._lock:
            out = _run_combined(fts_expr)
            if not out and self._fts_enabled and or_expr and or_expr != fts_expr:
                out = _run_combined(or_expr)
            return out

    # -- Deterministic replay over Hermes persistence -------------------------

    def sync_session_turns(
        self,
        session_id: str,
        *,
        persistence: Any = None,
        messages: Optional[Sequence[Mapping[str, Any]]] = None,
        cfg: Optional[AuraConfig] = None,
    ) -> int:
        """Single canonical idempotent turn ingestion across ContextEngine, MemoryProvider, and pre-compress.

        When Hermes's public ``persistence`` handle is present, ``persistence.messages`` is
        the single authoritative source of truth (using Hermes's own ``read_session_timeline``
        turn policy + ``message_uid`` identity). The in-memory fallback runs ONLY when
        ``persistence is None``.
        """
        if not session_id:
            return 0
        resolved_cfg = cfg if cfg is not None else self.config()
        if persistence is not None:
            return self.catch_up_session(persistence, session_id, cfg=resolved_cfg)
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
            if self.ingest_turn(session_id, turn_rows, cfg=resolved_cfg) is not None:
                ingested += 1
                cursor = max(cursor, hi_id)
        return ingested

    def _collect_timeline_prompt_ids(
        self,
        msgs_repo: Any,
        session_id: str,
        *,
        after_row_id: int = 0,
        page_limit: int = 500,
        max_pages: int = 100,
    ) -> Optional[set[int]]:
        """Collect Hermes's authoritative human-prompt row IDs after ``after_row_id`` via public ``read_session_timeline``."""
        read_timeline = getattr(msgs_repo, "read_session_timeline", None)
        if not callable(read_timeline):
            return None
        prompt_ids: set[int] = set()
        after_id = int(after_row_id or 0)
        for _ in range(max(1, int(max_pages))):
            try:
                tl = read_timeline(session_id, limit=max(1, int(page_limit)), after_row_id=after_id)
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

    def catch_up_session(
        self,
        persistence: Any,
        session_id: str,
        *,
        cfg: Optional[AuraConfig] = None,
    ) -> int:
        """Incrementally ingest newly committed turns of ``session_id`` via public ``persistence.messages``.

        - O(1) short-circuit via ``active_watermark(session_id)`` when ``watermark <= cursor``
          (eliminates duplicate scans between ``on_turn_complete`` / ``sync_turn`` / ``compress`` / ``replay``).
        - O(delta) incremental tail read when ``cursor > 0`` using keyset
          ``TranscriptRead(view=ACTIVE, after_id=...)`` + ``read_session_timeline(after_row_id=last_prompt_row_id)``.
        - Full ``TranscriptRead(view=DISPLAY)`` runs only once on cold replay (``cursor == 0``) to capture
          archived historical turns, then every subsequent live turn stays strictly incremental.
        """
        if persistence is None or not session_id:
            return 0
        msgs_repo = getattr(persistence, "messages", None)
        if msgs_repo is None:
            return 0
        cursor, last_prompt_row_id = self.get_session_cursor_state(session_id)

        # 1. O(1) watermark fast-path: skip immediately when no new rows were committed since cursor
        if cursor > 0:
            active_wm_fn = getattr(msgs_repo, "active_watermark", None)
            if callable(active_wm_fn):
                try:
                    wm = active_wm_fn(session_id)
                    if wm is not None and hasattr(wm, "last_active"):
                        wm_id = wm.last_active
                        if wm_id is None or int(wm_id) <= cursor:
                            return 0
                except Exception as exc:
                    logger.debug("Aura active_watermark probe skipped for %s: %s", session_id, exc)

        resolved_cfg = cfg if cfg is not None else self.config()

        # 2. Fast transcript path: O(delta) ACTIVE keyset tail when cursor > 0, cold DISPLAY once when cursor == 0
        read_transcript = getattr(msgs_repo, "read_transcript", None)
        if callable(read_transcript):
            all_rows: Optional[list[Any]] = None
            prompt_ids: Optional[set[int]] = None
            incremental_mode = False
            try:
                from persistence.conversation.messages import MessageId, TranscriptRead, TranscriptView

                preview_cap = max(resolved_cfg.tool_preview_chars, resolved_cfg.node_max_bytes * 2)
                if cursor > 0 and last_prompt_row_id > 0:
                    since_id = max(0, last_prompt_row_id - 1)
                    inc_prompts = self._collect_timeline_prompt_ids(
                        msgs_repo,
                        session_id,
                        after_row_id=last_prompt_row_id,
                    )
                    if inc_prompts is not None:
                        prompt_ids = {last_prompt_row_id} | inc_prompts
                    all_rows = list(
                        read_transcript(
                            session_id,
                            TranscriptRead(
                                view=TranscriptView.ACTIVE,
                                after_id=MessageId(since_id),
                                tool_preview_chars=preview_cap,
                            ),
                        )
                    )
                    incremental_mode = True
                else:
                    prompt_ids = self._collect_timeline_prompt_ids(msgs_repo, session_id)
                    all_rows = list(
                        read_transcript(
                            session_id,
                            TranscriptRead(view=TranscriptView.DISPLAY, tool_preview_chars=preview_cap),
                        )
                    )
            except Exception as exc:
                logger.debug("Aura read_transcript failed for %s (%s); trying timeline path", session_id, exc)
                all_rows = None

            if all_rows is not None:
                # ONE batch json_each JOIN for all UIDs in the fetched rows (serves both carried-tail
                # user-prompt detection on incremental ACTIVE reads and per-turn deduplication).
                with self._lock:
                    all_row_uids = [
                        str(u).strip()
                        for r in all_rows
                        if isinstance((u := getattr(r, "message_uid", None)), str)
                        and u.strip()
                        and (incremental_mode or int(getattr(r, "id", 0) or 0) > cursor)
                    ]
                    known_uids = self._known_uids(all_row_uids) if all_row_uids else set()

                    turns: list[list[Any]] = []
                    current: list[Any] = []
                    for row in all_rows:
                        if _is_compaction_summary_row(row) or _is_model_only_or_hidden(row):
                            continue
                        rid = int(getattr(row, "id", 0) or 0)
                        role = str(getattr(row, "role", "") or "").strip().lower()
                        if role == "system":
                            continue
                        row_uid = str(getattr(row, "message_uid", "") or "").strip()
                        is_human_anchor = (
                            (rid in prompt_ids or (incremental_mode and role == "user" and row_uid in known_uids))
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
                    for turn_rows in turns:
                        hi_id = max(int(getattr(r, "id", 0) or 0) for r in turn_rows)
                        if hi_id <= cursor:
                            continue
                        uids = [
                            str(u).strip()
                            for r in turn_rows
                            if isinstance((u := getattr(r, "message_uid", None)), str) and u.strip()
                        ]
                        lo_id = min(int(getattr(r, "id", 0) or 0) for r in turn_rows)
                        if uids and all(u in known_uids for u in uids):
                            # Carried compaction tail or /branch copy: advance last_row_id without clobbering
                            # last_prompt_row_id (whose stable display sort_id belongs to the original prompt).
                            last_ts = max(float(getattr(r, "timestamp", 0.0) or 0.0) for r in turn_rows)
                            self._set_session_cursor(
                                session_id,
                                hi_id,
                                last_ts,
                                last_prompt_row_id=(lo_id if (prompt_ids is not None and lo_id in prompt_ids) else 0),
                            )
                            cursor_advanced = True
                            continue
                        if self.ingest_turn(
                            session_id,
                            turn_rows,
                            commit=False,
                            cfg=resolved_cfg,
                            prechecked_known_uids=known_uids,
                        ) is not None:
                            ingested += 1
                            known_uids.update(uids)
                    if ingested > 0 or cursor_advanced:
                        self._conn.commit()
                return ingested

        # 3. Timeline + PromptPage fallback (compatible with lightweight repository fakes)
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
                    created = self.ingest_turn(session_id, rows, cfg=resolved_cfg)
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
        rebalance: bool = False,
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

        cfg = self.config()
        hidden_sources = _hidden_session_sources()
        for sid, source, _started in ordered:
            if not sid or sid in excluded:
                continue
            if not include_hidden and source in hidden_sources:
                continue
            sessions_scanned += 1
            if dry_run:
                try:
                    tl = msgs_repo.read_session_timeline(sid, limit=10_000, after_row_id=self.get_session_cursor(sid))
                    turns_ingested += len(getattr(tl, "entries", ()) or ())
                except Exception:
                    pass
                continue
            n = self.catch_up_session(persistence, sid, cfg=cfg)
            if n > 0:
                turns_ingested += n
            else:
                turns_skipped += 1

        rebalanced = False
        if not dry_run:
            if rebalance:
                self.rebalance_frontier(cfg=cfg)
                rebalanced = True
            elif turns_ingested > 0:
                self.fold_frontier(cfg=cfg)

        with self._lock:
            f_cnt_row = self._conn.execute("SELECT COUNT(*) FROM frontier").fetchone()
            frontier_cnt = int(f_cnt_row[0] or 0) if f_cnt_row is not None else 0
        return {
            "ok": True,
            "dry_run": dry_run,
            "rebalanced": rebalanced,
            "sessions_scanned": sessions_scanned,
            "turns_ingested": turns_ingested,
            "sessions_already_current": turns_skipped,
            "total_leaves": self.leaf_count,
            "frontier_nodes": frontier_cnt,
        }

    # -- Status & MemoryProvider read_memory_notes bridge ---------------------

    def stats(self) -> dict[str, Any]:
        with self._lock:
            counts = self._conn.execute(
                _UNREDUCED_FRONTIER_SUBTREE_CTE
                + """
                SELECT
                    (SELECT COALESCE(MAX(idx) + 1, 0) FROM nodes WHERE level = 0),
                    (SELECT COUNT(*) FROM nodes),
                    (SELECT COUNT(*) FROM nodes WHERE reduced_summary IS NOT NULL),
                    (SELECT COUNT(*) FROM segments),
                    (SELECT COUNT(*) FROM session_cursors),
                    (SELECT COUNT(*) FROM subtree s JOIN nodes n ON n.level = s.level AND n.idx = s.idx WHERE n.reduced_summary IS NULL),
                    (SELECT COUNT(*) FROM frontier),
                    (SELECT COALESCE(SUM(line_bytes), 0) FROM frontier)
                """
            ).fetchone()
            leaf_cnt, node_count, reduced_count, seg_count, sess_count, due_count, f_count, f_bytes = (
                int(x or 0) for x in counts
            )
            user_ver_row = self._conn.execute("PRAGMA user_version").fetchone()
            schema_ver = int(user_ver_row[0]) if user_ver_row is not None else SCHEMA_VERSION
            return {
                "db_path": str(self.db_path),
                "schema_version": schema_ver,
                "fts_porter": self._fts_enabled,
                "leaves": leaf_cnt,
                "nodes": node_count,
                "segments": seg_count,
                "sessions_indexed": sess_count,
                "frontier_nodes": f_count,
                "frontier_bytes": f_bytes,
                "reduced_nodes": reduced_count,
                "reduce_due_nodes": due_count,
            }

    def export_memory_notes(self) -> str:
        """Return a read-only Markdown digest of the active Aura frontier."""
        frontier = self.render_frontier(include_reduce_hint=False, read_only=True)
        if not frontier:
            return ""
        return f"# Aura Memory Tree Frontier\n\n{frontier}\n"
