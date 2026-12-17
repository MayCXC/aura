"""Aura's three model-facing tools: ``aura_zoom``, ``aura_recall``, ``aura_reduce``.

Exposed through both ``AuraMemoryProvider.get_tool_schemas()`` and
``AuraContextEngine.get_tool_schemas()`` (Hermes's ``agent_init`` deduplicates
identical tool names automatically when both slots are active, so Aura works
cleanly whether both slots or only one slot is enabled).
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from .store import AuraStore

TOOL_ZOOM = "aura_zoom"
TOOL_RECALL = "aura_recall"
TOOL_REDUCE = "aura_reduce"

TOOL_NAMES: tuple[str, ...] = (TOOL_ZOOM, TOOL_RECALL, TOOL_REDUCE)


def get_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "name": TOOL_ZOOM,
            "description": (
                "Open a node in the Aura binary memory tree. "
                "For level > 0, expands L<level>:<idx> by `depth` levels (default 1 -> 2 children; up to depth=3 -> 8 descendants). "
                "For level == 0, returns the bounded turn preview with exact [#msg_id] pointers; "
                "pass msg_id or full=true to inspect raw full message content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "level": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Tree height (0 = single user turn leaf; >= 1 = merged branch node).",
                    },
                    "idx": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "0-based node index at that level (from L<level>:<idx> in the frontier).",
                    },
                    "depth": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 3,
                        "default": 1,
                        "description": "Levels to expand on level > 0 (1 = 2 children, 2 = 4 grandchildren, 3 = 8 descendants).",
                    },
                    "msg_id": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional state.db message ID (when level=0) to fetch one exact raw full message.",
                    },
                    "full": {
                        "type": "boolean",
                        "description": "When level=0 and true, return full untruncated turn messages instead of bounded previews.",
                    },
                },
                "required": ["level", "idx"],
            },
        },
        {
            "name": TOOL_RECALL,
            "description": (
                "Search Aura's Porter-stemmed FTS5, regex, or exact anchor_index across turns, reduced summaries, "
                "and extracted anchors. Returns role-tagged hits ([user]/[assistant]/[tool_call]/[tool_result]/[summary]) "
                "annotated with their covering frontier node, date, and aura_zoom coordinates. "
                "Optionally pass level and idx to scope search to one subtree."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords (mode='fts'), regex pattern (mode='regex'), or exact identifier like #PR/SHA/path (mode='anchor').",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["fts", "regex", "anchor"],
                        "default": "fts",
                        "description": "Search mode: 'fts' (Porter BM25 + anchor boost + chapter summaries, default), 'regex', or 'anchor' (exact anchor_index match).",
                    },
                    "level": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Optional subtree scope level (must be paired with idx).",
                    },
                    "idx": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Optional subtree scope index (must be paired with level).",
                    },
                    "role": {
                        "type": "string",
                        "enum": ["user", "assistant", "tool_call", "tool_result", "summary"],
                        "description": "Optional message role filter (or 'summary' to search only reduced chapter nodes).",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 10,
                        "description": "Maximum number of hits to return.",
                    },
                },
                "required": ["query"],
            },
        },
        {
            "name": TOOL_REDUCE,
            "description": (
                "Write or refine the concise reduced summary line for a merged Aura tree node (level >= 1). "
                "Focus on decisions, outcomes, corrections, and why; exact paths, SHAs, PRs, and message IDs "
                "remain preserved automatically in the node's immutable anchor_index."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "level": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Merged node level (>= 1).",
                    },
                    "idx": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "0-based node index at that level.",
                    },
                    "summary": {
                        "type": "string",
                        "description": "One-line reduced summary (<= 512 UTF-8 bytes).",
                    },
                },
                "required": ["level", "idx", "summary"],
            },
        },
    ]


def dispatch_tool_call(
    name: str,
    args: dict[str, Any],
    *,
    store: AuraStore,
    persistence_getter: Optional[Callable[[], Any]] = None,
) -> str:
    """Execute one Aura tool call and return a JSON string."""
    if not isinstance(args, dict):
        return json.dumps({"ok": False, "error": "tool arguments must be a JSON object"})

    try:
        if name == TOOL_ZOOM:
            if "level" not in args or "idx" not in args:
                return json.dumps({"ok": False, "error": "aura_zoom requires integer 'level' and 'idx'"})
            level = int(args["level"])
            idx = int(args["idx"])
            depth = int(args["depth"]) if args.get("depth") is not None else 1
            msg_id = int(args["msg_id"]) if args.get("msg_id") is not None else None
            full = bool(args.get("full", False))
            persistence = persistence_getter() if callable(persistence_getter) else None
            res = store.zoom(level, idx, depth=depth, persistence=persistence, msg_id=msg_id, full=full)
            return json.dumps(res, ensure_ascii=False)

        if name == TOOL_RECALL:
            query = str(args.get("query") or "")
            mode = str(args.get("mode") or "fts")
            level = int(args["level"]) if args.get("level") is not None else None
            idx = int(args["idx"]) if args.get("idx") is not None else None
            role = str(args["role"]) if args.get("role") is not None else None
            limit = int(args.get("limit") or 10)
            res = store.recall(query, mode=mode, level=level, idx=idx, role=role, limit=limit)
            return json.dumps(res, ensure_ascii=False)

        if name == TOOL_REDUCE:
            if "level" not in args or "idx" not in args or "summary" not in args:
                return json.dumps({"ok": False, "error": "aura_reduce requires 'level', 'idx', and 'summary'"})
            level = int(args["level"])
            idx = int(args["idx"])
            summary = str(args["summary"])
            res = store.apply_reduction(level, idx, summary, source="main")
            return json.dumps(res, ensure_ascii=False)

        return json.dumps({"ok": False, "error": f"Unknown Aura tool: {name}"})
    except (TypeError, ValueError) as exc:
        return json.dumps({"ok": False, "error": str(exc)})
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
