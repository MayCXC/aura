"""Aura ContextEngine — binary-tree folding compaction over Hermes ``state.db``.

Owns the active-session half of Aura:
- Reads Hermes's standard ``compression.*`` block for *when* compaction fires
  (zero duplicate threshold knobs).
- ``bind_session_state(session_db, session_id, persistence=None)``: holds Hermes's
  public ``persistence`` handle for live turn reads and ``aura_zoom`` preview/full.
- ``on_turn_complete(messages, usage, **kwargs)``: incrementally ingests newly
  committed turns from ``persistence.messages`` into ``aura.db`` using the exact
  same ``ingest_turn()`` function as historical replay.
- ``compress(messages, ...)``: folds compacted ``[S..C)`` turns into the binary
  tree (never duplicating ``[0..S)`` already snapshotted in ``system_prompt_block()``)
  and emits a strict-alternation OpenAI message sequence.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from agent.context_engine import ContextEngine

from .aux import AuxSummarizer
from .config import AuraConfig, PLUGIN_NAME, resolve_config
from .extract import _is_tool_error, clean_text, extract_anchors, one_line
from .provider import _split_turns_from_openai_messages
from .store import AuraStore
from .tools import dispatch_tool_call, get_tool_schemas as _aura_tool_schemas

logger = logging.getLogger(__name__)


def _resolve_model_threshold(
    model: str, model_thresholds: dict[str, float], base: float, provider: str = ""
) -> float:
    """Resolve per-model compaction threshold (longest case-insensitive substring match, provider-scoped aware)."""
    m = (model or "").strip().lower()
    prov = (provider or "").strip().lower()
    best_len = -1
    best_val = base
    for raw_key, val in (model_thresholds or {}).items():
        key = raw_key.strip().lower()
        if not key:
            continue
        if ":" in key:
            p_scope, pat = key.split(":", 1)
            if prov and p_scope.strip() != prov:
                continue
            key = pat.strip()
        if key and key in m and len(key) > best_len:
            best_len = len(key)
            best_val = float(val)
    return best_val


def _strip_leading_orphan_tools(tail: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop leading ``tool`` messages whose matching assistant ``tool_calls`` were compacted away."""
    idx = 0
    while idx < len(tail) and str(tail[idx].get("role") or "").strip().lower() == "tool":
        idx += 1
    return tail[idx:]


def _collect_working_state(compacted_messages: list[dict[str, Any]]) -> str:
    """Summarize immediate working-state signals (recent errors) across compacted ``[S..C)``."""
    recent_errors: list[str] = []
    for msg in reversed(compacted_messages):
        if str(msg.get("role") or "").strip().lower() != "tool":
            continue
        text = clean_text(msg.get("content", ""))
        if not text:
            continue
        if _is_tool_error(text):
            tname = str(msg.get("name") or msg.get("tool_name") or "tool")
            recent_errors.append(f"- {tname}: {one_line(text, 140)}")
            if len(recent_errors) >= 3:
                break
    if not recent_errors:
        return ""
    return "Recent errors in compacted span:\n" + "\n".join(reversed(recent_errors))


class AuraContextEngine(ContextEngine):
    """ContextEngine half of Aura backed by ``plugin_db("aura")`` and ``persistence.messages``."""

    def __init__(
        self,
        *,
        context_length: int = 200_000,
        hermes_home: Optional[str | Path] = None,
        db_path: Optional[Path] = None,
        config: Optional[AuraConfig] = None,
        llm_facade: Any = None,
    ) -> None:
        self._llm_facade = llm_facade
        self._aux = AuxSummarizer(llm_facade=llm_facade)
        self._hermes_home = Path(hermes_home) if hermes_home is not None else None
        self._db_path = Path(db_path) if db_path is not None else None
        self._config_override = config

        resolved = config if config is not None else resolve_config(hermes_home=self._hermes_home)
        self.context_length = int(context_length or 200_000)
        self._config_threshold_percent = resolved.threshold_percent
        self.threshold_percent = resolved.threshold_percent
        self.model_thresholds: dict[str, float] = dict(resolved.model_thresholds)
        self._threshold_tokens_cap: Optional[int] = resolved.threshold_tokens_cap
        self.protect_first_n = resolved.protect_first_n
        self.protect_last_n = resolved.protect_last_n
        self._provider: str = ""
        self._recompute_threshold("")

        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.compression_count = 0

        self._session_id: str = ""
        self._session_db: Any = None
        self._persistence: Any = None
        self._store: Optional[AuraStore] = None
        self._model: str = ""

    @property
    def name(self) -> str:
        return PLUGIN_NAME

    def _get_store(self) -> AuraStore:
        if self._store is None:
            self._store = AuraStore(
                db_path=self._db_path,
                hermes_home=self._hermes_home,
                config=self._config_override,
            )
        return self._store

    def _recompute_threshold(self, model: str, provider: str = "") -> None:
        eff_provider = provider or self._provider
        effective_pct = _resolve_model_threshold(
            model, self.model_thresholds, self._config_threshold_percent, eff_provider
        )
        self.threshold_percent = effective_pct
        computed = max(1, int(self.context_length * effective_pct))
        if self._threshold_tokens_cap is not None and self._threshold_tokens_cap > 0:
            computed = min(computed, self._threshold_tokens_cap)
        self.threshold_tokens = computed

    def clone_for_agent(self) -> "AuraContextEngine":
        """Return a fresh per-agent instance sharing durable SQLite storage without deep-copying locks."""
        clone = AuraContextEngine(
            context_length=self.context_length,
            hermes_home=self._hermes_home,
            db_path=self._db_path,
            config=self._config_override,
            llm_facade=self._llm_facade,
        )
        clone._config_threshold_percent = self._config_threshold_percent
        clone.threshold_percent = self.threshold_percent
        clone.model_thresholds = dict(self.model_thresholds)
        clone._threshold_tokens_cap = self._threshold_tokens_cap
        clone.protect_first_n = self.protect_first_n
        clone.protect_last_n = self.protect_last_n
        clone._provider = self._provider
        clone._recompute_threshold(self._model, self._provider)
        return clone

    def bind_session_state(self, session_db: Any = None, session_id: str = "", *, persistence: Any = None) -> None:
        """Receive Hermes's public ``persistence`` handle and sync any committed turns."""
        self._session_db = session_db
        self._session_id = str(session_id or "")
        if persistence is not None:
            self._persistence = persistence

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        if session_id:
            self._session_id = str(session_id)
        if kwargs.get("persistence") is not None:
            self._persistence = kwargs["persistence"]
        raw_home = kwargs.get("hermes_home")
        if raw_home and self._db_path is None:
            new_home = Path(str(raw_home))
            if self._hermes_home != new_home:
                if self._store is not None:
                    self._store.close()
                    self._store = None
                self._hermes_home = new_home
        if kwargs.get("context_length"):
            self.context_length = int(kwargs["context_length"])
        if kwargs.get("model"):
            self._model = str(kwargs["model"])
        self._recompute_threshold(self._model)

    def on_session_reset(self) -> None:
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.compression_count = 0
        if self._session_id:
            try:
                self._get_store().clear_session_state(self._session_id)
            except Exception as exc:
                logger.debug("Aura on_session_reset state clear skipped: %s", exc)

    def on_session_end(self, session_id: str = "", messages: Optional[list[dict[str, Any]]] = None) -> None:
        try:
            store = self._get_store()
            if self._persistence is not None and (session_id or self._session_id):
                store.catch_up_session(self._persistence, session_id or self._session_id)
            store.fold_frontier(context_length=self.context_length)
            self._aux.drain(store, limit=4)
        except Exception as exc:
            logger.debug("Aura on_session_end flush skipped: %s", exc)
        if self._store is not None:
            self._store.close()
            self._store = None

    def update_model(
        self,
        model: str = "",
        context_length: int = 0,
        base_url: str = "",
        api_key: str = "",
        provider: str = "",
        api_mode: str = "",
        **kwargs: Any,
    ) -> None:
        if model:
            self._model = str(model)
        if provider:
            self._provider = str(provider)
        eff_ctx = int(context_length) if context_length and int(context_length) > 0 else self.context_length
        try:
            super().update_model(self._model, eff_ctx, base_url, api_key, self._provider, api_mode)
            if self._threshold_tokens_cap is not None and self._threshold_tokens_cap > 0:
                self.threshold_tokens = min(max(1, self.threshold_tokens), self._threshold_tokens_cap)
        except Exception:
            self.context_length = eff_ctx
            self._recompute_threshold(self._model, self._provider)

    def has_content_to_compress(self, messages: list[dict[str, Any]]) -> bool:
        non_system = sum(
            1 for m in messages if isinstance(m, dict) and str(m.get("role") or "").strip().lower() != "system"
        )
        return non_system > (self.protect_first_n + self.protect_last_n)

    def update_from_response(self, usage: dict[str, Any]) -> None:
        if not isinstance(usage, dict):
            return
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        tt = usage.get("total_tokens")
        if isinstance(pt, int):
            self.last_prompt_tokens = pt
        if isinstance(ct, int):
            self.last_completion_tokens = ct
        if isinstance(tt, int):
            self.last_total_tokens = tt
        elif isinstance(pt, int) and isinstance(ct, int):
            self.last_total_tokens = pt + ct

    def should_compress(self, prompt_tokens: Optional[int] = None) -> bool:
        tokens = prompt_tokens if prompt_tokens is not None else self.last_prompt_tokens
        return self.threshold_tokens > 0 and tokens >= self.threshold_tokens

    def should_compress_info(self, prompt_tokens: Optional[int] = None) -> tuple[bool, Optional[str]]:
        return self.should_compress(prompt_tokens), None

    def on_turn_complete(
        self,
        messages: list[dict[str, Any]],
        usage: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Incrementally ingest the just-committed turn from ``persistence.messages`` into ``aura.db``.

        Hermes flushes ``state.db`` in ``turn_final_response.py`` BEFORE calling
        ``on_turn_complete``, so reading new turns via ``catch_up_session`` sees
        exact committed ``(session_id, lo_msg_id..hi_msg_id)`` rows identically to replay.
        """
        if usage:
            self.update_from_response(usage)
        if kwargs.get("interrupted") or kwargs.get("failed"):
            return
        # Skip detached/background review agents (no bound session_id) so skill/memory reviewers never pollute the tree
        if not self._session_id:
            return
        try:
            store = self._get_store()
            ingested = 0
            if self._persistence is not None:
                ingested = store.catch_up_session(self._persistence, self._session_id)
            elif messages:
                turns = _split_turns_from_openai_messages(messages)
                if turns:
                    last_turn = turns[-1]
                    first_user = next(
                        (str(m.get("content") or "") for m in last_turn if str(m.get("role") or "").lower() == "user"),
                        "",
                    )
                    if first_user.lstrip().startswith("Review the conversation above and update"):
                        return
                    created = store.ingest_turn(self._session_id, last_turn)
                    if created is not None:
                        ingested = 1
            if ingested > 0:
                store.fold_frontier(context_length=self.context_length)
            # Level-triggered drain: retries failed reductions or backlog even on non-folding turns
            self._aux.drain(store, limit=4)
        except Exception as exc:
            logger.debug("Aura on_turn_complete ingest failed: %s", exc)

    def compress(
        self,
        messages: list[dict[str, Any]],
        current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None,
        force: bool = False,
        memory_context: str = "",
    ) -> list[dict[str, Any]]:
        """Fold compacted ``[S..C)`` turns into Aura's binary tree and return strict-alternation messages."""
        if not messages:
            return []

        system_msgs: list[dict[str, Any]] = []
        non_system: list[dict[str, Any]] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            if str(msg.get("role") or "").strip().lower() == "system":
                system_msgs.append(msg)
            else:
                non_system.append(msg)

        if len(non_system) <= self.protect_last_n:
            return messages

        head_end = min(self.protect_first_n, max(0, len(non_system) - self.protect_last_n))
        tail_start = max(head_end, len(non_system) - self.protect_last_n)

        head = non_system[:head_end]
        to_compact = non_system[head_end:tail_start]
        tail = _strip_leading_orphan_tools(non_system[tail_start:])

        if not to_compact:
            return messages

        store = self._get_store()
        # Ensure turns in the compacted prefix are indexed in aura.db (idempotent if on_pre_compress ran)
        ingested = 0
        if self._persistence is not None and self._session_id:
            ingested = store.catch_up_session(self._persistence, self._session_id)
        if ingested == 0:
            for turn_rows in _split_turns_from_openai_messages(to_compact):
                store.ingest_turn(self._session_id or "memory", turn_rows)

        store.fold_frontier(context_length=self.context_length)
        self._aux.drain(store, limit=4)

        # Disjoint span [S..C): compute exact hi_leaf from compacted boundary rather than subtracting tail length
        session_start = store.get_session_start_leaf(self._session_id) if self._session_id else None
        lo_leaf = session_start if session_start is not None else 0

        hi_leaf: Optional[int] = None
        if self._session_id:
            tail_ids = [
                int(m["id"])
                for m in tail
                if isinstance(m.get("id"), int) and int(m["id"]) > 0
            ]
            if tail_ids:
                hi_leaf = store.highest_leaf_before_msg_id(self._session_id, min(tail_ids))
            if hi_leaf is None:
                # Match the first genuine user turn in `tail` against ingested leaves of this session
                for m in tail:
                    if str(m.get("role") or "").strip().lower() == "user":
                        u_txt = str(m.get("content") or "")
                        if u_txt.lstrip().startswith("[CONTEXT COMPACTION"):
                            continue
                        tail_first_leaf = store.find_session_leaf_by_user_text(
                            self._session_id,
                            u_txt,
                            min_leaf=lo_leaf,
                        )
                        if tail_first_leaf is not None:
                            hi_leaf = tail_first_leaf - 1
                        break
            if hi_leaf is None:
                hi_leaf = store.highest_leaf_for_session(self._session_id)

        if hi_leaf is None:
            hi_leaf = store.leaf_count - 1 if store.leaf_count > 0 else -1

        cfg = store.config()
        frontier_budget = cfg.effective_frontier_high(self.context_length)
        has_in_session_span = hi_leaf >= lo_leaf and store.leaf_count > 0
        frontier_text = (
            store.render_frontier(
                lo_leaf=lo_leaf,
                hi_leaf=hi_leaf,
                max_bytes=frontier_budget,
                context_length=self.context_length,
                include_reduce_hint=True,
            )
            if has_in_session_span
            else ""
        )

        # Zero-cache-cost compaction-boundary foveation: surface 1-2 deep prior nodes matching focus_topic / tail anchors
        foveate_query = (focus_topic or "").strip()
        if not foveate_query and tail:
            tail_blob = "\n".join(clean_text(m.get("content", ""))[:600] for m in tail[-4:])
            tail_anchors = extract_anchors(tail_blob, limit=4)
            if tail_anchors:
                foveate_query = " ".join(tail_anchors)
        prior_focus_nodes = (
            store.find_focus_nodes(foveate_query, before_leaf=lo_leaf, limit=2)
            if foveate_query and lo_leaf > 0
            else []
        )

        # Build compact deterministic handoff block
        if has_in_session_span:
            span_note = (
                f"Compacted {len(to_compact)} message(s) into Aura binary tree "
                f"(leaves {lo_leaf}..{hi_leaf} of {store.leaf_count} total). "
                "Use aura_zoom(level, idx, depth?) or aura_recall(query) to inspect any node."
            )
        else:
            span_note = (
                f"Compacted {len(to_compact)} message(s); all compacted turns are already covered "
                f"in the Aura Memory Tree system prompt (total leaves: {store.leaf_count}). "
                "Use aura_zoom(level, idx, depth?) or aura_recall(query) to inspect any node."
            )

        sections: list[str] = [
            "[CONTEXT COMPACTION — AURA MEMORY FRONTIER]",
            span_note,
        ]
        if focus_topic and focus_topic.strip():
            sections.append(f"Focus topic: {focus_topic.strip()}")
        if frontier_text:
            sections.append(f"## In-Session Aura Tree Frontier\n{frontier_text}")
        if prior_focus_nodes:
            focus_lines = "\n".join(n.render_line() for n in prior_focus_nodes)
            sections.append(f"## Relevant Prior Context\n{focus_lines}")
        working_state = _collect_working_state(to_compact)
        if working_state:
            sections.append(f"## Working State\n{working_state}")
        if memory_context and memory_context.strip() and "aura_checkpoint:" not in memory_context:
            sections.append(f"## Provider Context\n{one_line(clean_text(memory_context), 1_500)}")

        summary_msg = {"role": "user", "content": "\n\n".join(sections)}

        out: list[dict[str, Any]] = list(system_msgs)
        out.extend(head)
        # Preserve strict role alternation between head / summary_msg / tail
        if out and str(out[-1].get("role") or "").strip().lower() == "user":
            out.append({"role": "assistant", "content": "Noted."})
        out.append(summary_msg)
        if tail and str(tail[0].get("role") or "").strip().lower() == "user":
            out.append(
                {
                    "role": "assistant",
                    "content": "Aura memory frontier loaded. Continuing from the active working tail.",
                }
            )
        out.extend(tail)

        self.compression_count += 1
        return out

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return _aura_tool_schemas()

    def handle_tool_call(self, name: str, args: dict[str, Any], **kwargs: Any) -> str:
        store = self._get_store()
        return dispatch_tool_call(
            name,
            args,
            store=store,
            persistence_getter=lambda: self._persistence,
        )
