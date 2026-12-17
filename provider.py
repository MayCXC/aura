"""Aura MemoryProvider — cross-session binary-tree memory and v2 pre-compress checkpoint.

Owns the static cross-session half of Aura:
- ``system_prompt_block()``: renders the byte-stable ``[0..S)`` historical tree
  frontier once per session (surviving even mid-session compaction in cache).
- ``on_pre_compress()``: API v2 fail-closed checkpoint that commits any
  un-indexed turns into ``aura.db`` before ``ContextEngine.compress()`` folds.
- ``read_memory_notes()``: read-only Markdown digest of the active frontier.
- ``read_config_fields()`` / ``write_config_fields()`` / ``get_status_config()``:
  native Hermes CLI & Dashboard settings integration (``STORAGE_PROVIDER``).
- Exposes ``aura_zoom``, ``aura_recall``, ``aura_reduce``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from agent.memory_provider import MemoryProvider, PRE_COMPRESS_CHECKPOINT_API_VERSION

from .aux import AuxSummarizer
from .config import AuraConfig, EDITABLE_KEYS, PLUGIN_NAME
from .store import AuraStore
from .tools import dispatch_tool_call, get_tool_schemas as _aura_tool_schemas

logger = logging.getLogger(__name__)

_NON_PRIMARY_CONTEXTS = frozenset({"cron", "subagent", "flush"})

_FRONTIER_HEADER = (
    "## Aura Memory Tree (cross-session history before this session)\n"
    "Lines are oldest-first binary-tree nodes `L<level>:<idx> (<lo>+<span_turns> <date>) | <summary> [anchors]`.\n"
    "The latest mention wins. Call `aura_zoom(level, idx, depth?)` to drill down (level=0 returns a bounded preview "
    "with [#msg_id] pointers; pass msg_id or full=true for raw messages), `aura_recall(query)` for role-tagged "
    "Porter-FTS5/regex/anchor lookup, and `aura_reduce(level, idx, summary)` to add/refine reduced summaries on branch nodes."
)


def _split_turns_from_openai_messages(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Partition an OpenAI-format message list into logical user turns (fallback when persistence is absent)."""
    turns: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip().lower()
        if role == "system":
            continue
        if role == "user":
            if current:
                turns.append(current)
            raw_content = str(msg.get("content") or "")
            if raw_content.lstrip().startswith("[CONTEXT COMPACTION"):
                current = []
                continue
            enriched = dict(msg)
            enriched.setdefault("id", idx + 1)
            current = [enriched]
        else:
            if current:
                enriched = dict(msg)
                enriched.setdefault("id", idx + 1)
                current.append(enriched)
    if current:
        turns.append(current)
    return turns


class AuraMemoryProvider(MemoryProvider):
    """Per-profile MemoryProvider half of Aura over ``plugin_db("aura")``."""

    pre_compress_checkpoint_api_version = PRE_COMPRESS_CHECKPOINT_API_VERSION

    def __init__(self, *, llm_facade: Any = None) -> None:
        self._llm_facade = llm_facade
        self._aux = AuxSummarizer(llm_facade=llm_facade)
        self._hermes_home: Optional[Path] = None
        self._session_id: str = ""
        self._agent_context: str = "primary"
        self._store: Optional[AuraStore] = None
        self._persistence: Any = None
        self._system_block_snapshot: str = ""
        self._session_start_leaf: int = 0

    @property
    def name(self) -> str:
        return PLUGIN_NAME

    def is_available(self) -> bool:
        return True

    def _open_store(self, hermes_home: Optional[str | Path] = None) -> AuraStore:
        # Multiplexing contract: once bound at initialize(), keep the instance pinned to its owning profile
        if self._store is not None:
            return self._store
        home = self._hermes_home if self._hermes_home is not None else (Path(hermes_home) if hermes_home is not None else None)
        self._store = AuraStore(hermes_home=home)
        return self._store

    def _open_persistence_reader(self) -> Any:
        if self._persistence is not None:
            return self._persistence
        try:
            from persistence_assembly import open_persistence, profile_scope, store_exists

            scope = profile_scope(home=self._hermes_home) if self._hermes_home is not None else profile_scope()
            if not store_exists(scope):
                return None
            self._persistence = open_persistence(scope)
            return self._persistence
        except Exception:
            return None

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        """Bind profile home, replay any unseen prior turns, and snapshot ``[0..S)`` once."""
        raw_home = kwargs.get("hermes_home")
        if raw_home:
            self._hermes_home = Path(str(raw_home))
        self._session_id = str(session_id or "")
        self._agent_context = str(kwargs.get("agent_context") or "primary").strip().lower()
        store = self._open_store(self._hermes_home)

        # Deterministic catch-up from state.db on first boot / session start (primary sessions only)
        if self._agent_context not in _NON_PRIMARY_CONTEXTS:
            reader = self._open_persistence_reader()
            if reader is not None and store.leaf_count == 0:
                try:
                    store.replay_from_persistence(reader)
                except Exception as exc:
                    logger.debug("Aura initial state.db replay skipped: %s", exc)

        # Snapshot [0..S) frontier ONCE per session for byte-stable system_prompt_block().
        # Coupled (start_leaf, snapshot) preserves identical prefix bytes across restarts/resumes/branches.
        is_primary = self._agent_context not in _NON_PRIMARY_CONTEXTS
        resumed = kwargs.get("resumed")
        force_fresh = bool(kwargs.get("_force_fresh", False)) or (resumed is False)
        parent_sid = str(kwargs.get("parent_session_id") or "")
        if is_primary and self._session_id and parent_sid and parent_sid != self._session_id and not force_fresh:
            store.inherit_session_state(parent_sid, self._session_id)

        existing_state = (
            None
            if (force_fresh or not self._session_id or not is_primary)
            else store.get_session_state(self._session_id)
        )
        if existing_state is not None and existing_state.get("snapshot") is not None:
            self._session_start_leaf = int(existing_state["start_leaf"])
            self._system_block_snapshot = str(existing_state["snapshot"])
        else:
            self._session_start_leaf = (
                int(existing_state["start_leaf"]) if existing_state is not None else store.leaf_count
            )
            frontier = store.render_frontier(
                lo_leaf=0,
                hi_leaf=(self._session_start_leaf - 1) if self._session_start_leaf > 0 else -1,
                include_reduce_hint=True,
            )
            self._system_block_snapshot = f"{_FRONTIER_HEADER}\n\n{frontier}" if frontier else ""
            if self._session_id and is_primary:
                store.set_session_state(
                    self._session_id,
                    self._session_start_leaf,
                    self._system_block_snapshot,
                    overwrite=force_fresh,
                )

        # Level-triggered background catch-up when aux_summary is enabled (never mutates active snapshot)
        if self._agent_context not in _NON_PRIMARY_CONTEXTS:
            self._aux.drain(store, limit=8)

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: Optional[list[dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> None:
        """Idempotent turn sync + level-triggered aux drain (works in both dual-slot and memory-only mode)."""
        if self._agent_context in _NON_PRIMARY_CONTEXTS:
            return
        try:
            store = self._open_store()
            sid = str(session_id or self._session_id)
            if sid:
                reader = self._open_persistence_reader()
                ingested = store.catch_up_session(reader, sid) if reader is not None else 0
                if ingested == 0 and messages:
                    turns = _split_turns_from_openai_messages(messages)
                    if turns:
                        last_turn = turns[-1]
                        if not store.find_session_leaf_by_user_text(
                            sid,
                            str(next((m.get("content") or "" for m in last_turn if str(m.get("role") or "").lower() == "user"), "")),
                        ):
                            store.ingest_turn(sid, last_turn)
                            ingested = 1
                if ingested > 0:
                    store.fold_frontier()
            self._aux.drain(store, limit=4)
        except Exception as exc:
            logger.debug("Aura sync_turn skipped: %s", exc)

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        """Flush any un-indexed turns and drain ready reductions at real session boundaries."""
        if self._agent_context in _NON_PRIMARY_CONTEXTS:
            return
        try:
            store = self._open_store()
            if self._session_id:
                reader = self._open_persistence_reader()
                if reader is not None:
                    store.catch_up_session(reader, self._session_id)
            store.fold_frontier()
            self._aux.drain(store, limit=4)
        except Exception as exc:
            logger.debug("Aura provider on_session_end skipped: %s", exc)

    def system_prompt_block(self) -> str:
        """Return the session-snapshotted ``[0..S)`` frontier (100% cache-stable)."""
        return self._system_block_snapshot

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        rewound: bool = False,
        **kwargs: Any,
    ) -> None:
        """Handle mid-process session transitions (/new, /reset, /resume, /branch, /undo, compression).

        - ``reset=True`` (/new, /reset): discard stale snapshot so the fresh conversation sees all prior turns.
        - ``parent_session_id`` with ``reset=False`` (/branch, rotated compression): inherit parent's exact
          ``(start_leaf, snapshot)`` so the child preserves KV prefix-cache parity and disjoint ``[0..S)``.
        - ``rewound=True`` (/undo) or same-id compression: keep existing ``(start_leaf, snapshot)`` untouched.
        """
        home = kwargs.get("hermes_home") or self._hermes_home
        store = self._open_store(home)
        is_primary = self._agent_context not in _NON_PRIMARY_CONTEXTS
        if is_primary and new_session_id:
            if reset:
                store.clear_session_state(new_session_id)
            elif parent_session_id and parent_session_id != new_session_id:
                store.inherit_session_state(parent_session_id, new_session_id)
        self.initialize(
            new_session_id,
            hermes_home=home,
            agent_context=kwargs.get("agent_context") or self._agent_context,
            resumed=(not reset),
            _force_fresh=bool(reset),
        )

    def on_pre_compress(
        self,
        messages: list[dict[str, Any]],
        *,
        require_checkpoint: bool = False,
        **kwargs: Any,
    ) -> str:
        """API v2 fail-closed pre-compression checkpoint.

        Commits any un-indexed turns up to the compaction boundary into ``aura.db``
        before ``ContextEngine.compress()`` rewrites active messages. When
        ``require_checkpoint=True``, any persistence failure propagates so Hermes
        blocks lossy compaction rather than losing turns.
        """
        if self._agent_context in _NON_PRIMARY_CONTEXTS:
            return ""
        try:
            store = self._open_store()
            ingested = 0
            reader = self._open_persistence_reader()
            if reader is not None and self._session_id:
                ingested = store.catch_up_session(reader, self._session_id)
            if ingested == 0 and messages:
                # Fallback when running against synthetic/in-memory messages not yet in persistence
                turns = _split_turns_from_openai_messages(messages)
                existing_cursor = store.get_session_cursor(self._session_id) if self._session_id else 0
                for turn_rows in turns:
                    hi_id = max(int(r.get("id", 0) or 0) for r in turn_rows)
                    if hi_id > existing_cursor:
                        created = store.ingest_turn(self._session_id or "memory", turn_rows)
                        if created is not None:
                            ingested += 1
            store.fold_frontier()
            self._aux.drain(store, limit=4)
            total = store.leaf_count
            return (
                f"aura_checkpoint: leaves=0..{max(0, total - 1)} "
                f"(session_start={self._session_start_leaf}, newly_indexed={ingested})"
            )
        except Exception:
            if require_checkpoint:
                raise
            logger.debug("Aura best-effort on_pre_compress failed", exc_info=True)
            return ""

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return _aura_tool_schemas()

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        home = kwargs.get("hermes_home") or self._hermes_home
        store = self._open_store(home)
        return dispatch_tool_call(
            tool_name,
            args,
            store=store,
            persistence_getter=self._open_persistence_reader,
        )

    def read_memory_notes(self) -> str:
        """Return a read-only Markdown digest of the active Aura frontier."""
        try:
            store = self._open_store()
            return store.export_memory_notes()
        except Exception:
            return ""

    # -- Dashboard / CLI config & status surfaces (STORAGE_PROVIDER) ----------

    def read_config_fields(self, hermes_home: str) -> dict[str, Any]:
        store = AuraStore(hermes_home=hermes_home)
        try:
            cfg = store.config()
            return {"values": cfg.to_field_dict(), "placeholders": {}}
        finally:
            store.close()

    def write_config_fields(self, values: dict[str, Any], hermes_home: str) -> None:
        store = AuraStore(hermes_home=hermes_home)
        try:
            store.write_config_overrides(values)
        finally:
            store.close()

    def get_config_schema(self) -> list[dict[str, Any]]:
        defaults = AuraConfig().to_field_dict()
        return [
            {
                "key": key,
                "default": defaults[key],
                "type": "bool" if isinstance(defaults[key], bool) else ("float" if isinstance(defaults[key], float) else "int"),
            }
            for key in EDITABLE_KEYS
        ]

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        self.write_config_fields(values, hermes_home)

    def get_status_config(self) -> dict[str, Any]:
        try:
            store = self._open_store()
            st = store.stats()
            cfg = store.config()
            return {
                "provider": PLUGIN_NAME,
                "db_path": st["db_path"],
                "leaves": st["leaves"],
                "frontier_nodes": st["frontier_nodes"],
                "frontier_bytes": st["frontier_bytes"],
                "fts_porter": st["fts_porter"],
                "aux_summary": cfg.aux_summary,
                "reduced_nodes": st["reduced_nodes"],
                "reduce_due_nodes": st["reduce_due_nodes"],
            }
        except Exception as exc:
            return {"provider": PLUGIN_NAME, "error": str(exc)}

    def shutdown(self) -> None:
        if self._persistence is not None:
            try:
                self._persistence.close()
            except Exception:
                pass
            self._persistence = None
        if self._store is not None:
            self._store.close()
            self._store = None
