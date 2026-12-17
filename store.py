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
    format_date,
    merge_vcc_nodes,
    one_line,
    project_turn,
    render_v_ui_rows,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
_HIDDEN_SESSION_SOURCES = frozenset({"subagent", "kanban", "tool"})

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
    vcc_text TEXT NOT NULL,
    vcc_index_json TEXT NOT NULL,
    nap_summary TEXT,
    nap_source TEXT,
    nap_due INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (level, idx)
);

CREATE INDEX IF NOT EXISTS idx_nodes_leaves ON nodes (lo_leaf, hi_leaf);
CREATE INDEX IF NOT EXISTS idx_nodes_nap_due ON nodes (nap_due, level, idx);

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
"""


def _open_sqlite(db_path: Optional[Path] = None, *, hermes_home: Optional[str | Path] = None) -> tuple[sqlite3.Connection, Path]:
    """Open Aura's profile-scoped WAL SQLite database via Hermes's plugin_db when active."""
    if db_path is not None:
        target = Path(db_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target), check_same_thread=False)
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            conn.execute("PRAGMA journal_mode = WAL")
        except sqlite3.DatabaseError:
            pass
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn, target

    if hermes_home is not None:
        target = Path(hermes_home) / "plugin-data" / PLUGIN_NAME / "data.db"
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target), check_same_thread=False)
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            conn.execute("PRAGMA journal_mode = WAL")
        except sqlite3.DatabaseError:
            pass
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn, target

    try:
        from plugins.plugin_storage import plugin_data_dir, plugin_db

        conn = plugin_db(PLUGIN_NAME)
        return conn, plugin_data_dir(PLUGIN_NAME) / "data.db"
    except Exception:
        from pathlib import Path as _Path
        import os as _os

        home = _Path(_os.environ.get("HERMES_HOME") or (_Path.home() / ".hermes"))
        target = home / "plugin-data" / PLUGIN_NAME / "data.db"
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target), check_same_thread=False)
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            conn.execute("PRAGMA journal_mode = WAL")
        except sqlite3.DatabaseError:
            pass
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn, target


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
    vcc_text: str
    vcc_index: dict[str, Any]
    nap_summary: Optional[str]
    nap_source: Optional[str]
    nap_due: bool

    @property
    def span(self) -> int:
        return self.hi_leaf - self.lo_leaf + 1

    @property
    def display_text(self) -> str:
        return self.nap_summary if self.nap_summary else self.vcc_text

    def render_line(self) -> str:
        """Render one frontier line with programmatic ID, date, summary, and exact anchors."""
        d1 = format_date(self.ts_start)
        d2 = format_date(self.ts_end)
        date_tag = d1 if d1 == d2 or d2 == "unknown" else f"{d1}..{d2}"
        anchors = list(self.vcc_index.get("anchors") or [])
        files = list(self.vcc_index.get("files") or [])
        tag_items: list[str] = []
        for item in anchors[:4]:
            if item not in self.display_text:
                tag_items.append(item)
        for f in files[:2]:
            if f not in self.display_text and f not in tag_items:
                tag_items.append(f)
        suffix = f" [anchors: {', '.join(tag_items)}]" if tag_items else ""
        src_mark = ""
        if self.nap_source == "main":
            src_mark = "*"
        elif self.nap_source == "aux":
            src_mark = "~"
        return f"L{self.level}:{self.idx} ({self.lo_leaf}+{self.span}{src_mark} {date_tag}) | {self.display_text}{suffix}"

    def line_bytes(self) -> int:
        return len(self.render_line().encode("utf-8")) + 1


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

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_SCHEMA_SQL)
            try:
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
                        text,
                        tokenize='porter unicode61'
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
                        node_key UNINDEXED,
                        vcc_text,
                        nap_summary,
                        anchors_text,
                        tokenize='porter unicode61'
                    )
                    """
                )
                self._fts_enabled = True
            except sqlite3.DatabaseError as exc:
                logger.warning("Aura FTS5 porter unavailable (%s); falling back to LIKE/regex recall", exc)
                self._fts_enabled = False
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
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

    def set_session_start_leaf(self, session_id: str, start_leaf: int) -> None:
        """Record the disjoint ``S`` boundary for ``session_id`` so ``compress()`` never duplicates ``[0..S)``."""
        if not session_id:
            return
        with self._lock:
            self._set_meta(f"session_start_leaf:{session_id}", str(max(0, int(start_leaf))))
            self._conn.commit()

    def get_session_start_leaf(self, session_id: str) -> Optional[int]:
        """Return the ``[0..S)`` session-start boundary snapshotted into ``system_prompt_block()``, or None."""
        if not session_id:
            return None
        with self._lock:
            raw = self._get_meta(f"session_start_leaf:{session_id}", "")
            if not raw:
                return None
            try:
                return int(raw)
            except ValueError:
                return None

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
            vcc_text=str(row[9]),
            vcc_index=idx_obj,
            nap_summary=str(row[11]) if row[11] is not None else None,
            nap_source=str(row[12]) if row[12] is not None else None,
            nap_due=bool(row[13]),
        )

    def get_node(self, level: int, idx: int) -> Optional[TreeNode]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT level, idx, lo_leaf, hi_leaf, session_id, lo_msg_id, hi_msg_id,
                       ts_start, ts_end, vcc_text, vcc_index_json, nap_summary, nap_source, nap_due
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
            list(node.vcc_index.get("anchors") or [])
            + list(node.vcc_index.get("files") or [])
            + list(node.vcc_index.get("errors") or [])
        )
        self._conn.execute("DELETE FROM nodes_fts WHERE node_key = ?", (nkey,))
        self._conn.execute(
            "INSERT INTO nodes_fts(node_key, vcc_text, nap_summary, anchors_text) VALUES (?, ?, ?, ?)",
            (nkey, node.vcc_text, node.nap_summary or "", anchors_text),
        )

    def _upsert_node(self, node: TreeNode) -> None:
        self._conn.execute(
            """
            INSERT INTO nodes(
                level, idx, lo_leaf, hi_leaf, session_id, lo_msg_id, hi_msg_id,
                ts_start, ts_end, vcc_text, vcc_index_json, nap_summary, nap_source, nap_due, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(level, idx) DO UPDATE SET
                lo_leaf = excluded.lo_leaf,
                hi_leaf = excluded.hi_leaf,
                session_id = excluded.session_id,
                lo_msg_id = excluded.lo_msg_id,
                hi_msg_id = excluded.hi_msg_id,
                ts_start = excluded.ts_start,
                ts_end = excluded.ts_end,
                vcc_text = excluded.vcc_text,
                vcc_index_json = excluded.vcc_index_json,
                nap_summary = COALESCE(nodes.nap_summary, excluded.nap_summary),
                nap_source = COALESCE(nodes.nap_source, excluded.nap_source),
                nap_due = CASE WHEN nodes.nap_summary IS NOT NULL THEN 0 ELSE excluded.nap_due END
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
                node.vcc_text,
                json.dumps(node.vcc_index, sort_keys=True),
                node.nap_summary,
                node.nap_source,
                1 if node.nap_due else 0,
                time.time(),
            ),
        )
        refreshed = self.get_node(node.level, node.idx)
        if refreshed is not None:
            self._sync_node_fts(refreshed)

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

        Idempotent on ``(session_id, hi_msg_id)`` when ``skip_cursor_check`` is False:
        live ``on_turn_complete`` and historical ``replay`` call this exact method.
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
        with self._lock:
            if not skip_cursor_check and proj.hi_msg_id > 0:
                cursor = self.get_session_cursor(session_id)
                if proj.hi_msg_id <= cursor:
                    return None

            # Upsert in-place if this turn's opening (session_id, lo_msg_id) was already ingested mid-turn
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
                        vcc_text=proj.vcc_text,
                        vcc_index=proj.vcc_index,
                        nap_summary=None,
                        nap_source=None,
                        nap_due=False,
                    )
                    self._upsert_node(updated)
                    self._replace_segments(existing_idx, proj.session_id, proj.segments)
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
                vcc_text=proj.vcc_text,
                vcc_index=proj.vcc_index,
                nap_summary=None,
                nap_source=None,
                nap_due=False,
            )
            self._upsert_node(node)
            self._insert_segments(leaf_idx, proj.session_id, proj.segments)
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
            old_ids = [
                int(r[0])
                for r in self._conn.execute("SELECT rowid FROM segments WHERE leaf_idx = ?", (leaf_idx,)).fetchall()
            ]
            for seg_id in old_ids:
                self._conn.execute("DELETE FROM segments_fts WHERE rowid = ?", (seg_id,))
        self._conn.execute("DELETE FROM segments WHERE leaf_idx = ?", (leaf_idx,))
        self._insert_segments(leaf_idx, session_id, segments)

    def _refresh_ancestors(self, leaf_idx: int) -> None:
        """Recompute deterministic vcc_text/vcc_index on any existing parent nodes covering ``leaf_idx``."""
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
            merged_text, merged_index = merge_vcc_nodes(
                left.display_text,
                left.vcc_index,
                right.display_text,
                right.vcc_index,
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
                vcc_text=merged_text,
                vcc_index=merged_index,
                nap_summary=existing.nap_summary,
                nap_source=existing.nap_source,
                nap_due=existing.nap_due,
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

    def ensure_parent_node(self, level: int, idx: int, *, mark_nap_due: bool = True) -> Optional[TreeNode]:
        """Ensure internal node ``(level, idx)`` exists deterministically from its two children."""
        if level <= 0:
            return self.get_node(0, idx)
        with self._lock:
            existing = self.get_node(level, idx)
            if existing is not None:
                return existing
            left = self.ensure_parent_node(level - 1, 2 * idx, mark_nap_due=False)
            right = self.ensure_parent_node(level - 1, 2 * idx + 1, mark_nap_due=False)
            if left is None or right is None:
                return None
            cfg = self.config()
            merged_text, merged_index = merge_vcc_nodes(
                left.display_text,
                left.vcc_index,
                right.display_text,
                right.vcc_index,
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
                vcc_text=merged_text,
                vcc_index=merged_index,
                nap_summary=None,
                nap_source=None,
                nap_due=mark_nap_due,
            )
            self._upsert_node(parent)
            return self.get_node(level, idx)

    def fold_frontier(self, *, context_length: int = 0) -> list[TreeNode]:
        """Fold oldest mergeable sibling pairs in ``frontier_parts`` when over ``frontier_high_bytes``.

        Mirrors UniiChat's monotonic anti-chain ``HIGH -> HIGH * low_ratio`` batch fold.
        Returns newly folded parent nodes (eligible for ``aura_nap`` or ``aux_summary``).
        """
        cfg = self.config()
        high = cfg.effective_frontier_high(context_length)
        target = max(2_048, int(high * cfg.frontier_low_ratio))

        newly_folded: list[TreeNode] = []
        with self._lock:
            parts = self.get_frontier_parts()
            if len(parts) < 2:
                return newly_folded

            def _total_bytes(p: Sequence[tuple[int, int]]) -> int:
                total = 0
                for lvl, i in p:
                    n = self.get_node(lvl, i)
                    if n is not None:
                        total += n.line_bytes()
                return total

            if _total_bytes(parts) <= high:
                return newly_folded

            while _total_bytes(parts) > target:
                merged_any = False
                for pos in range(len(parts) - 1):
                    l1, i1 = parts[pos]
                    l2, i2 = parts[pos + 1]
                    if l1 == l2 and (i1 % 2 == 0) and i2 == i1 + 1:
                        parent = self.ensure_parent_node(l1 + 1, i1 // 2, mark_nap_due=True)
                        if parent is None:
                            continue
                        parts[pos : pos + 2] = [(parent.level, parent.idx)]
                        if parent.nap_summary is None:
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
            parts: list[tuple[int, int]] = [(0, i) for i in range(lo_leaf, hi_leaf + 1)]
            nodes = [self.get_node(0, i) for i in range(lo_leaf, hi_leaf + 1)]
            valid_nodes = [n for n in nodes if n is not None]
            if not valid_nodes:
                return []

            def _size(ps: Sequence[tuple[int, int]]) -> int:
                s = 0
                for lvl, i in ps:
                    n = self.get_node(lvl, i)
                    if n is not None:
                        s += n.line_bytes()
                return s

            while _size(parts) > max_bytes:
                merged_any = False
                for pos in range(len(parts) - 1):
                    l1, i1 = parts[pos]
                    l2, i2 = parts[pos + 1]
                    if l1 == l2 and (i1 % 2 == 0) and i2 == i1 + 1:
                        parent = self.ensure_parent_node(l1 + 1, i1 // 2, mark_nap_due=True)
                        if parent is None:
                            continue
                        parts[pos : pos + 2] = [(parent.level, parent.idx)]
                        merged_any = True
                        break
                if not merged_any:
                    # Try maximal dyadic cover if odd leading leaf prevented lower pairs
                    dyadic = self._dyadic_cover(lo_leaf, hi_leaf)
                    if dyadic != parts:
                        for lvl, idx in dyadic:
                            if lvl > 0:
                                self.ensure_parent_node(lvl, idx, mark_nap_due=True)
                        parts = dyadic
                    break

            self._conn.commit()
            result: list[TreeNode] = []
            for lvl, idx in parts:
                n = self.get_node(lvl, idx)
                if n is not None:
                    result.append(n)
            return result

    def render_frontier(
        self,
        *,
        lo_leaf: int = 0,
        hi_leaf: Optional[int] = None,
        max_bytes: Optional[int] = None,
        context_length: int = 0,
        include_nap_hint: bool = True,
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
                parts = self.get_frontier_parts()
                nodes = [n for lvl, i in parts if (n := self.get_node(lvl, i)) is not None]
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

            if include_nap_hint and not cfg.aux_summary:
                due = [n for n in nodes if n.nap_due and n.nap_summary is None and n.level >= 1]
                if due:
                    oldest_due = due[0]
                    kept.append(
                        f"[nap due: call aura_nap(level={oldest_due.level}, idx={oldest_due.idx}, summary=...) "
                        f"to write a concise semantic line for turns {oldest_due.lo_leaf}..{oldest_due.hi_leaf}]"
                    )
            return "\n".join(kept)

    # -- Nap updates (main > aux > det) ---------------------------------------

    def list_ready_naps_bottom_up(self, *, limit: int = 8) -> list[TreeNode]:
        """Return lowest-level un-napped internal nodes under folded frontier branches whose children are ready.

        Mirrors UniiChat/OptMem bottom-up tree compression: a parent ``(l, i)`` is ready
        only when ``l == 1`` (children are ``L0`` leaves) or both children ``(l-1, 2i)``
        and ``(l-1, 2i+1)`` already carry a semantic ``nap_summary``, so high-level nodes
        never summarize over un-napped deterministic ``opening -> closing`` placeholders.
        """
        with self._lock:
            parts = self.get_frontier_parts()
            folded_roots = [(lvl, idx) for lvl, idx in parts if lvl >= 1]
            if not folded_roots:
                return []
            ready: list[TreeNode] = []
            seen: set[tuple[int, int]] = set()

            def _collect_ready(lvl: int, idx: int) -> None:
                if len(ready) >= limit or lvl < 1 or (lvl, idx) in seen:
                    return
                seen.add((lvl, idx))
                node = self.get_node(lvl, idx)
                if node is None or node.nap_summary is not None:
                    return
                if lvl == 1:
                    ready.append(node)
                    return
                left = self.get_node(lvl - 1, 2 * idx)
                right = self.get_node(lvl - 1, 2 * idx + 1)
                if left is None or right is None:
                    return
                if left.nap_summary is not None and right.nap_summary is not None:
                    ready.append(node)
                    return
                if left.nap_summary is None:
                    _collect_ready(lvl - 1, 2 * idx)
                if right.nap_summary is None:
                    _collect_ready(lvl - 1, 2 * idx + 1)

            for r_lvl, r_idx in folded_roots:
                _collect_ready(r_lvl, r_idx)
                if len(ready) >= limit:
                    break
            return ready

    def list_frontier_nap_due(self, *, limit: int = 8) -> list[TreeNode]:
        """Return folded branch nodes currently on the active frontier awaiting a semantic nap."""
        return self.list_ready_naps_bottom_up(limit=limit)

    def list_nap_due(self, *, limit: int = 8) -> list[TreeNode]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT level, idx, lo_leaf, hi_leaf, session_id, lo_msg_id, hi_msg_id,
                       ts_start, ts_end, vcc_text, vcc_index_json, nap_summary, nap_source, nap_due
                FROM nodes
                WHERE nap_due = 1 AND level >= 1 AND nap_summary IS NULL
                ORDER BY level DESC, idx ASC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [self._row_to_node(r) for r in rows]

    def apply_nap(self, level: int, idx: int, summary: str, *, source: str = "main") -> dict[str, Any]:
        """Attach or upgrade a node's ``nap_summary`` while keeping deterministic ``vcc_index`` immutable."""
        if level < 1:
            return {"ok": False, "error": "aura_nap applies only to merged nodes (level >= 1); leaves are deterministic."}
        if source not in {"main", "aux"}:
            return {"ok": False, "error": f"invalid nap source: {source!r}"}
        cfg = self.config()
        cleaned = one_line(clean_text(summary), cfg.node_max_bytes)
        if not cleaned:
            return {"ok": False, "error": "summary cannot be empty"}

        with self._lock:
            node = self.get_node(level, idx)
            if node is None:
                node = self.ensure_parent_node(level, idx, mark_nap_due=False)
            if node is None:
                return {"ok": False, "error": f"node L{level}:{idx} does not exist"}
            # Precedence invariant: main > aux > det
            if source == "aux" and node.nap_source == "main":
                return {
                    "ok": False,
                    "skipped": True,
                    "reason": "main-model summary already present; aux never overwrites main",
                }
            self._conn.execute(
                "UPDATE nodes SET nap_summary = ?, nap_source = ?, nap_due = 0 WHERE level = ? AND idx = ?",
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

    # -- Progressive-disclosure zoom (V_ui -> V_full) -------------------------

    def zoom(
        self,
        level: int,
        idx: int,
        *,
        persistence: Any = None,
        msg_id: Optional[int] = None,
        full: bool = False,
    ) -> dict[str, Any]:
        """Zoom into ``(level, idx)``:
        - ``level > 0``: return the two children ``(level-1, 2*idx)`` and ``(level-1, 2*idx+1)``.
        - ``level == 0``, ``msg_id is None and not full``: return bounded VCC ``V_ui`` turn view.
        - ``level == 0``, ``msg_id`` or ``full=True``: resolve verbatim ``V_full`` from ``persistence.messages``.
        """
        cfg = self.config()
        with self._lock:
            node = self.get_node(level, idx)
            if node is None and level > 0:
                node = self.ensure_parent_node(level, idx, mark_nap_due=False)
            if node is None:
                return {"ok": False, "error": f"node L{level}:{idx} not found"}

            if level > 0:
                left = self.ensure_parent_node(level - 1, 2 * idx, mark_nap_due=False)
                right = self.ensure_parent_node(level - 1, 2 * idx + 1, mark_nap_due=False)
                children = []
                for child in (left, right):
                    if child is not None:
                        children.append({
                            "level": child.level,
                            "idx": child.idx,
                            "span": [child.lo_leaf, child.hi_leaf],
                            "date": format_date(child.ts_start),
                            "rendered": child.render_line(),
                            "vcc_index": child.vcc_index,
                        })
                return {
                    "ok": True,
                    "mode": "children",
                    "node": f"L{level}:{idx}",
                    "span": [node.lo_leaf, node.hi_leaf],
                    "rendered": node.render_line(),
                    "vcc_index": node.vcc_index,
                    "children": children,
                }

            # Leaf level (level == 0)
            if msg_id is not None:
                raw_text = self._read_full_message(persistence, node.session_id, int(msg_id))
                if raw_text is not None:
                    return {
                        "ok": True,
                        "mode": "v_full",
                        "node": f"L0:{idx}",
                        "session_id": node.session_id,
                        "msg_id": int(msg_id),
                        "content": raw_text,
                    }
                # Fallback to stored segment if persistence unavailable
                seg_rows = self._conn.execute(
                    "SELECT role, text, timestamp FROM segments WHERE leaf_idx = ? AND msg_id = ?",
                    (idx, int(msg_id)),
                ).fetchall()
                if seg_rows:
                    return {
                        "ok": True,
                        "mode": "v_full_cached_segment",
                        "node": f"L0:{idx}",
                        "session_id": node.session_id,
                        "msg_id": int(msg_id),
                        "segments": [{"role": r[0], "text": r[1], "date": format_date(r[2])} for r in seg_rows],
                    }
                return {"ok": False, "error": f"message #{msg_id} not found in turn L0:{idx}"}

            # Try live public persistence.messages.read_prompt_page first (V_ui or V_full)
            rows = self._read_turn_rows(
                persistence,
                node.session_id,
                node.lo_msg_id,
                hi_msg_id=node.hi_msg_id,
                tool_preview_chars=None if full else cfg.tool_preview_chars,
            )
            if rows:
                view_text = render_v_ui_rows(
                    rows,
                    tool_preview_chars=(64_000 if full else cfg.tool_preview_chars),
                )
                return {
                    "ok": True,
                    "mode": "v_full" if full else "v_ui",
                    "node": f"L0:{idx}",
                    "session_id": node.session_id,
                    "msg_range": [node.lo_msg_id, node.hi_msg_id],
                    "date": format_date(node.ts_start),
                    "vcc_index": node.vcc_index,
                    "trajectory": view_text,
                    "hint": "Call aura_zoom(level=0, idx=..., msg_id=<N>) to inspect one exact raw message.",
                }

            # Fallback to stored role segments when persistence handle is absent
            segs = self._conn.execute(
                "SELECT msg_id, role, text FROM segments WHERE leaf_idx = ? ORDER BY seg_id ASC",
                (idx,),
            ).fetchall()
            lines = [f"[#{r[0]} {r[1]}] {r[2]}" for r in segs]
            return {
                "ok": True,
                "mode": "v_ui_cached",
                "node": f"L0:{idx}",
                "session_id": node.session_id,
                "msg_range": [node.lo_msg_id, node.hi_msg_id],
                "date": format_date(node.ts_start),
                "vcc_index": node.vcc_index,
                "trajectory": "\n".join(lines) if lines else node.vcc_text,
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
            if page is not None:
                raw_rows = getattr(page, "messages", None)
                if raw_rows is None:
                    raw_rows = getattr(page, "rows", None)
                if raw_rows:
                    out = list(raw_rows)
                    if hi_msg_id > 0:
                        bounded = [r for r in out if int(getattr(r, "id", 0) or 0) <= hi_msg_id]
                        if bounded:
                            return bounded
                    return out
            # Fallback for compaction-archived turns: read_around covers EVERY visibility
            read_around = getattr(msgs_repo, "read_around", None)
            if callable(read_around):
                span_est = max(12, min(80, (hi_msg_id - lo_msg_id + 1) if hi_msg_id >= lo_msg_id else 20))
                win = read_around(session_id, lo_msg_id, window=span_est)
                win_rows = getattr(win, "messages", None) or getattr(win, "rows", None)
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
        """Search Aura's Porter-FTS5 or regex index with optional subtree scope & role filter.

        Returns hits grouped/tagged with their covering frontier node ``L<fl>:<fi>``,
        exact leaf coordinate ``L0:<leaf>``, semantic role, date, and ``(session_id, msg_id)``.
        """
        q = (query or "").strip()
        if not q:
            return {"ok": False, "error": "query cannot be empty"}
        lim = max(1, min(int(limit or 10), 50))
        norm_mode = (mode or "fts").strip().lower()
        if norm_mode not in {"fts", "regex"}:
            return {"ok": False, "error": f"mode must be 'fts' or 'regex' (got {mode!r})"}

        scope_lo: Optional[int] = None
        scope_hi: Optional[int] = None
        if level is not None or idx is not None:
            if level is None or idx is None:
                return {"ok": False, "error": "subtree scoping requires both level and idx"}
            scope_span = 1 << int(level)
            scope_lo = int(idx) * scope_span
            scope_hi = scope_lo + scope_span - 1

        norm_role = (role or "").strip().lower() or None
        if norm_role is not None and norm_role not in {"user", "assistant", "tool_call", "tool_result"}:
            return {"ok": False, "error": f"invalid role filter: {role!r}"}

        with self._lock:
            cover_map = self._covering_frontier_map()
            hits: list[dict[str, Any]] = []

            if norm_mode == "regex":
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
        if not fts_expr:
            return []

        def _run_seg_query(expr: str) -> list[tuple[Any, ...]]:
            where = ["segments_fts MATCH ?"]
            params: list[Any] = [expr]
            if scope_lo is not None and scope_hi is not None:
                where.append("s.leaf_idx BETWEEN ? AND ?")
                params.extend([scope_lo, scope_hi])
            if role is not None:
                where.append("s.role = ?")
                params.append(role)
            params.append(limit * 2)
            sql = f"""
                SELECT s.leaf_idx, s.session_id, s.msg_id, s.role, s.text, s.timestamp, bm25(segments_fts) AS rank
                FROM segments_fts
                JOIN segments s ON s.seg_id = segments_fts.rowid
                WHERE {' AND '.join(where)}
                ORDER BY rank ASC, s.leaf_idx DESC
                LIMIT ?
            """
            try:
                return self._conn.execute(sql, params).fetchall()
            except sqlite3.DatabaseError:
                return []

        seg_rows = _run_seg_query(fts_expr)
        if not seg_rows:
            or_expr = _fts_or_query(query)
            if or_expr and or_expr != fts_expr:
                seg_rows = _run_seg_query(or_expr)

        hits: list[dict[str, Any]] = []
        seen_keys: set[tuple[int, int, str]] = set()
        for r in seg_rows:
            leaf_idx, sid, mid, seg_role, txt, ts, _rank = r
            key = (int(leaf_idx), int(mid), str(seg_role))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            hits.append({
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
            })
            if len(hits) >= limit:
                break

        # Also query high-level synthesized node summaries / anchors when no role filter excludes them
        if role is None and len(hits) < limit:
            remaining = limit - len(hits)
            node_rows = self._run_node_fts(fts_expr, scope_lo, scope_hi, remaining)
            if not node_rows:
                or_expr = _fts_or_query(query)
                if or_expr and or_expr != fts_expr:
                    node_rows = self._run_node_fts(or_expr, scope_lo, scope_hi, remaining)
            for nr in node_rows:
                lvl, i, lo_l, hi_l, sid, lo_m, ts_s, vcc_t, nap_s = nr
                hits.append({
                    "kind": "node",
                    "frontier_node": self._find_covering(int(lo_l), cover_map),
                    "node": f"L{int(lvl)}:{int(i)}",
                    "span": [int(lo_l), int(hi_l)],
                    "role": "summary",
                    "date": format_date(float(ts_s or 0.0)),
                    "session_id": str(sid),
                    "msg_id": int(lo_m),
                    "snippet": one_line(str(nap_s or vcc_t), 260),
                    "zoom_hint": f"aura_zoom(level={int(lvl)}, idx={int(i)})",
                })
        return hits

    def _run_node_fts(
        self,
        expr: str,
        scope_lo: Optional[int],
        scope_hi: Optional[int],
        limit: int,
    ) -> list[tuple[Any, ...]]:
        where = ["nodes_fts MATCH ?"]
        params: list[Any] = [expr]
        if scope_lo is not None and scope_hi is not None:
            where.append("n.hi_leaf >= ? AND n.lo_leaf <= ?")
            params.extend([scope_lo, scope_hi])
        params.append(limit)
        sql = f"""
            SELECT n.level, n.idx, n.lo_leaf, n.hi_leaf, n.session_id, n.lo_msg_id,
                   n.ts_start, n.vcc_text, n.nap_summary
            FROM nodes_fts
            JOIN nodes n ON (n.level || ':' || n.idx) = nodes_fts.node_key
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
        where: list[str] = []
        params: list[Any] = []
        if scope_lo is not None and scope_hi is not None:
            where.append("leaf_idx BETWEEN ? AND ?")
            params.extend([scope_lo, scope_hi])
        if role is not None:
            where.append("role = ?")
            params.append(role)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        sql = f"SELECT leaf_idx, session_id, msg_id, role, text, timestamp FROM segments {clause} ORDER BY leaf_idx DESC, seg_id DESC"
        hits: list[dict[str, Any]] = []
        for leaf_idx, sid, mid, seg_role, txt, ts in self._conn.execute(sql, params):
            if rx.search(txt):
                hits.append({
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
                })
                if len(hits) >= limit:
                    break
        return hits

    # -- Deterministic replay over Hermes persistence -------------------------

    def catch_up_session(self, persistence: Any, session_id: str) -> int:
        """Ingest any newly committed turns of ``session_id`` via public ``persistence.messages``.

        Uses a single chronological ``read_transcript(DISPLAY)`` pass when available
        (O(1) query per session instead of O(turns) ``read_prompt_page`` scans),
        falling back cleanly to ``read_session_timeline`` + ``read_prompt_page``.
        """
        if persistence is None or not session_id:
            return 0
        msgs_repo = getattr(persistence, "messages", None)
        if msgs_repo is None:
            return 0
        cursor = self.get_session_cursor(session_id)

        # Fast single-pass path over Hermes's public TranscriptRead(view=DISPLAY)
        read_transcript = getattr(msgs_repo, "read_transcript", None)
        if callable(read_transcript):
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
                # Group chronologically by human user turn (excluding synthetic compaction carriers)
                turns: list[list[Any]] = []
                current: list[Any] = []
                for row in all_rows:
                    if getattr(row, "compressed_summary", False):
                        continue
                    role = str(getattr(row, "role", "") or "").strip().lower()
                    if role == "system":
                        continue
                    if role == "user":
                        if current:
                            turns.append(current)
                        current = [row]
                    elif current:
                        current.append(row)
                if current:
                    turns.append(current)
                ingested = 0
                with self._lock:
                    for turn_rows in turns:
                        hi_id = max(int(getattr(r, "id", 0) or 0) for r in turn_rows)
                        if hi_id <= cursor:
                            continue
                        if self.ingest_turn(session_id, turn_rows, commit=False) is not None:
                            ingested += 1
                    if ingested > 0:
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
    ) -> dict[str, Any]:
        """Deterministically replay all interactive sessions from ``persistence`` chronologically."""
        if persistence is None:
            return {"ok": False, "error": "persistence handle unavailable"}
        sessions_repo = getattr(persistence, "sessions", None)
        msgs_repo = getattr(persistence, "messages", None)
        if sessions_repo is None or msgs_repo is None:
            return {"ok": False, "error": "persistence missing sessions/messages repositories"}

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
            if not sid:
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
            node_count = int(self._conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
            seg_count = int(self._conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0])
            napped_count = int(
                self._conn.execute("SELECT COUNT(*) FROM nodes WHERE nap_summary IS NOT NULL").fetchone()[0]
            )
            due_count = int(
                self._conn.execute("SELECT COUNT(*) FROM nodes WHERE nap_due = 1 AND nap_summary IS NULL").fetchone()[0]
            )
            sess_count = int(self._conn.execute("SELECT COUNT(*) FROM session_cursors").fetchone()[0])
            parts = self.get_frontier_parts()
            f_bytes = sum(
                n.line_bytes()
                for lvl, i in parts
                if (n := self.get_node(lvl, i)) is not None
            )
            return {
                "db_path": str(self.db_path),
                "schema_version": SCHEMA_VERSION,
                "fts_porter": self._fts_enabled,
                "leaves": self.leaf_count,
                "nodes": node_count,
                "segments": seg_count,
                "sessions_indexed": sess_count,
                "frontier_nodes": len(parts),
                "frontier_bytes": f_bytes,
                "napped_nodes": napped_count,
                "nap_due_nodes": due_count,
            }

    def export_memory_notes(self) -> str:
        """Read-only digest for Hermes's ``MemoryProvider.read_memory_notes()`` (memory-wiki bridge)."""
        frontier = self.render_frontier(include_nap_hint=False)
        if not frontier:
            return ""
        return f"# Aura Memory Tree Frontier\n\n{frontier}\n"
