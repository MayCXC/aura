"""Optional background auxiliary summarization for folded Aura tree nodes.

Disabled by default (``aux_summary: false``). When enabled, dispatches newly
folded binary-tree pairs via Hermes's ``spawn_context_thread`` and ``ctx.llm``
(task ``aura_summary``) using Voltropy LCM §2.3 Three-Level Convergence
Escalation (normal <=512B -> stricter <=320B retry -> deterministic fallback)
while preserving immutable ``vcc_index`` anchors and ``main > aux`` precedence.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional, Sequence

from .config import AUX_TASK_DESCRIPTION, AUX_TASK_DISPLAY_NAME, AUX_TASK_NAME, PLUGIN_NAME
from .extract import one_line
from .store import AuraStore, TreeNode

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You compress two adjacent nodes of an agent's binary memory tree into ONE line. "
    "Prioritize: (1) user orders, decisions, corrections, and reasons; "
    "(2) lasting outcomes and what failed/why; (3) key findings and open questions. "
    "Exact paths, SHAs, PRs, and message IDs are preserved separately in vcc_index — "
    "do not waste space copying raw IDs unless needed to disambiguate. "
    "Output ONLY the single summary line, no prefix, no markdown bullets."
)


def register_aux_task(ctx: Any) -> bool:
    """Register the native ``aura_summary`` auxiliary routing slot on Hermes."""
    try:
        register = getattr(ctx, "register_auxiliary_task", None)
    except Exception:
        return False
    if not callable(register):
        return False
    try:
        register(
            AUX_TASK_NAME,
            display_name=AUX_TASK_DISPLAY_NAME,
            description=AUX_TASK_DESCRIPTION,
            defaults={"provider": "auto", "model": ""},
        )
        return True
    except Exception as exc:
        logger.debug("Aura auxiliary task registration skipped (%s)", type(exc).__name__)
        return False


def capture_llm_facade(ctx: Any) -> Any:
    """Fall-forward capture of Hermes's ``ctx.llm`` facade.

    Prefers public ``getattr(ctx, "llm", None)`` so future Hermes releases that
    expose ``llm`` on ``_ProviderCollector`` / ``_EngineCollector`` work directly;
    falls back to the identity-checked ``_plugin_context().llm`` bridge on current
    Hermes (matching ``optmem-hermes``) and returns ``None`` cleanly elsewhere.
    """
    try:
        facade = getattr(ctx, "llm", None)
        if facade is not None:
            return facade
    except Exception:
        pass
    try:
        bridge = getattr(ctx, "_plugin_context", None)
        name = getattr(ctx, "name", None)
        if not callable(bridge) or name != PLUGIN_NAME:
            return None
        real_ctx = bridge()
        if getattr(real_ctx, "plugin_id", None) != PLUGIN_NAME:
            return None
        return getattr(real_ctx, "llm", None)
    except Exception:
        return None


def _spawn_thread(target: Any, *, name: str) -> threading.Thread:
    """Spawn a profile-scoped daemon thread using Hermes's ``spawn_context_thread``."""
    try:
        from agent.memory_provider import spawn_context_thread

        t = spawn_context_thread(target, name=name, daemon=True)
        t.start()
        return t
    except Exception:
        t = threading.Thread(target=target, name=name, daemon=True)
        t.start()
        return t


def _extract_response_text(result: Any) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()
    for attr in ("text", "content", "output_text"):
        val = getattr(result, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if isinstance(result, dict):
        for key in ("text", "content", "output_text"):
            val = result.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


class AuxSummarizer:
    """Bounded, non-blocking background summarizer for folded Aura tree nodes."""

    def __init__(self, llm_facade: Any = None, *, max_concurrent: int = 2) -> None:
        self._llm = llm_facade
        self._inflight: set[tuple[str, int, int]] = set()
        self._lock = threading.Lock()
        self._sem = threading.Semaphore(max(1, int(max_concurrent)))

    @property
    def available(self) -> bool:
        return self._llm is not None and callable(getattr(self._llm, "complete", None))

    def schedule(self, store: AuraStore, nodes: Sequence[TreeNode]) -> int:
        """Dispatch background merges for folded nodes when ``aux_summary`` is enabled."""
        cfg = store.config()
        if not cfg.aux_summary or not self.available:
            return 0
        scheduled = 0
        db_path = store.db_path
        hermes_home = store._hermes_home
        cfg_override = store._config_override
        db_key = str(db_path)
        for node in nodes:
            if node.level < 1 or node.nap_summary is not None:
                continue
            slot = (db_key, node.level, node.idx)
            with self._lock:
                if slot in self._inflight:
                    continue
                self._inflight.add(slot)
            _spawn_thread(
                lambda n=node, s=slot, p=db_path, h=hermes_home, co=cfg_override: self._run_one(
                    p, h, co, n, s
                ),
                name=f"aura-aux-L{node.level}-{node.idx}",
            )
            scheduled += 1
        return scheduled

    def summarize_node_sync(self, store: AuraStore, node: TreeNode) -> bool:
        """Execute Three-Level Convergence Escalation (LCM §2.3) for one folded node."""
        if not self.available or node.level < 1:
            return False
        cfg = store.config()
        left = store.get_node(node.level - 1, 2 * node.idx)
        right = store.get_node(node.level - 1, 2 * node.idx + 1)
        if left is None or right is None:
            return False

        surrounding = store.render_frontier(
            max_bytes=cfg.aux_context_bytes,
            include_nap_hint=False,
        )
        max_b = cfg.node_max_bytes
        stricter_b = max(160, min(320, int(max_b * 0.65)))

        # Level 1 -> normal merge prompt; Level 2 -> stricter retry if oversized/empty
        for attempt_idx, byte_cap in enumerate((max_b, stricter_b), start=1):
            user_prompt = (
                f"Surrounding frontier context (for resolving references only):\n"
                f"<frontier>\n{surrounding}\n</frontier>\n\n"
                f"Merge these two adjacent nodes into ONE line of at most {byte_cap} UTF-8 bytes:\n"
                f"A: {left.render_line()}\n"
                f"B: {right.render_line()}\n"
            )
            if attempt_idx == 2:
                user_prompt += f"\nPrevious output exceeded {max_b} bytes or was empty. Be strictly under {byte_cap} bytes."
            try:
                res = self._llm.complete(
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    task=AUX_TASK_NAME,
                    max_tokens=220,
                    temperature=0.2,
                )
            except Exception as exc:
                logger.debug("Aura aux_summary L%d:%d failed on attempt %d: %s", node.level, node.idx, attempt_idx, exc)
                return False  # Level 3: deterministic vcc_index fallback remains active

            raw = _extract_response_text(res)
            line = " ".join(raw.splitlines()).strip()
            if line and len(line.encode("utf-8")) <= max_b:
                applied = store.apply_nap(node.level, node.idx, line, source="aux")
                return bool(applied.get("ok"))
            if attempt_idx == 2 and line:
                # Truncate gracefully after second attempt only if non-empty
                applied = store.apply_nap(node.level, node.idx, one_line(line, max_b), source="aux")
                return bool(applied.get("ok"))

        # Level 3: deterministic vcc_index rollup remains live (nap_due stays 1)
        return False

    def _run_one(
        self,
        db_path: Any,
        hermes_home: Any,
        config_override: Any,
        node: TreeNode,
        slot: tuple[str, int, int],
    ) -> None:
        worker_store: Optional[AuraStore] = None
        succeeded = False
        try:
            with self._sem:
                worker_store = AuraStore(
                    db_path=db_path,
                    hermes_home=hermes_home,
                    config=config_override,
                )
                succeeded = self.summarize_node_sync(worker_store, node)
                if succeeded:
                    # Bottom-up wave: schedule newly ready parents/siblings under the active frontier
                    next_ready = worker_store.list_ready_naps_bottom_up(limit=4)
                    if next_ready:
                        self.schedule(worker_store, next_ready)
        except Exception as exc:
            logger.debug("Aura aux worker error on L%d:%d: %s", node.level, node.idx, exc)
        finally:
            if worker_store is not None:
                try:
                    worker_store.close()
                except Exception:
                    pass
            with self._lock:
                self._inflight.discard(slot)
