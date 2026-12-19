"""Deterministic turn projection and anchor extraction over Hermes TranscriptRows.

Uses Hermes's structured ``TranscriptRow`` fields (``role``, ``content``,
``tool_calls``, ``tool_name``) and public sanitizers (``agent.memory_manager.sanitize_context``,
``agent.redact.redact_sensitive_text``) so Aura never needs a fragile flat-JSONL
compiler frontend. Only defensive ANSI/control/base64 stripping runs on raw text.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable, Mapping, Optional, Sequence


class ToolEffect(str, Enum):
    """Algebraic effect class separating endogenous views from exogenous world events.

    - ``ENDOGENOUS_VIEW``: projections of the memory/session store itself (``aura_zoom``,
      ``aura_recall``, ``session_search``, ``tool_search``, ``tool_describe``), plus
      ``aura_reduce`` (a state transition whose semantic payload is already indexed directly
      on its target branch node in ``nodes_fts``). They lie in the kernel of leaf content,
      anchor, action, and file extraction so recalled history and state-write echoes never
      re-enter FTS5, ``node_anchors``, or newest-biased merges.
    - ``MUTABLE_LOCAL_READ``: versioned reads of local workspace/skill stores
      (``read_file``, ``search_files``, ``skill_view``). Their address is captured via
      ``tool_call``/``files`` without scraping arbitrary file body lines into ``anchors``.
    - ``EXOGENOUS_OBSERVATION``: external, stateful, or side-effecting tool outputs
      (``terminal``, ``execute_code``, web/browser/MCP/writes) indexed as primary events.
    """

    ENDOGENOUS_VIEW = "endogenous_view"
    MUTABLE_LOCAL_READ = "mutable_local_read"
    EXOGENOUS_OBSERVATION = "exogenous_observation"


_ENDOGENOUS_VIEW_TOOLS: frozenset[str] = frozenset({
    "aura_zoom",
    "aura_recall",
    "aura_reduce",
    "session_search",
    "tool_search",
    "tool_describe",
})
_MUTABLE_LOCAL_READ_TOOLS: frozenset[str] = frozenset({
    "read_file",
    "search_files",
    "skill_view",
    "skills_list",
})
_INDIRECTION_PREFIXES: tuple[str, ...] = (
    "[aura_zoom ",
    "[aura_recall ",
    "[aura_reduce ",
    "[session_search ",
    "[tool_search ",
    "[tool_describe ",
    "[tool_call(",
    "[read_file ",
    "[search_files ",
    "[skill_view ",
    "[skills_list ",
)
# Hermes's untrusted-result wrapper (agent/tool_dispatch_helpers._maybe_wrap_untrusted)
_UNTRUSTED_OPEN_RE = re.compile(
    r'^\s*<untrusted_tool_result source="[^"\n]*">\n'
    r"(?:The following content was retrieved from an external source\.[^\n]*\n\n)?"
)
_UNTRUSTED_CLOSE = "\n</untrusted_tool_result>"
_NOT_AN_ERROR_MARKER = "not an error"


def _unwrap_untrusted_result(content: str) -> str:
    """Strip Hermes's ``<untrusted_tool_result>`` envelope so JSON/error inspection sees the inner payload."""
    s = content or ""
    m = _UNTRUSTED_OPEN_RE.match(s)
    if not m:
        return s
    inner = s[m.end():]
    end = inner.rfind(_UNTRUSTED_CLOSE)
    return inner[:end] if end >= 0 else inner


def _nested_deferred_calls(args: Optional[Mapping[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Unwrap Hermes's deferred ``tool_call(calls=[{name, arguments}, ...])`` bridge (session_search_tool.py)."""
    if not isinstance(args, Mapping):
        return []
    raw_calls = args.get("calls")
    if isinstance(raw_calls, str):
        try:
            raw_calls = json.loads(raw_calls)
        except (ValueError, TypeError):
            return []
    if not isinstance(raw_calls, list) or not raw_calls:
        return []
    out: list[tuple[str, dict[str, Any]]] = []
    for item in raw_calls:
        if not isinstance(item, Mapping):
            return []
        inner_name = item.get("name")
        if not isinstance(inner_name, str) or not inner_name.strip():
            return []
        inner_args = item.get("arguments")
        if isinstance(inner_args, str):
            try:
                parsed = json.loads(inner_args)
                inner_dict = parsed if isinstance(parsed, dict) else {}
            except (ValueError, TypeError):
                inner_dict = {}
        elif isinstance(inner_args, Mapping):
            inner_dict = dict(inner_args)
        else:
            inner_dict = {}
        out.append((inner_name.strip(), inner_dict))
    return out


def classify_tool(name: str) -> ToolEffect:
    """Map a tool name onto its canonical ``ToolEffect`` class."""
    norm = (name or "").strip().lower()
    if norm in _ENDOGENOUS_VIEW_TOOLS:
        return ToolEffect.ENDOGENOUS_VIEW
    if norm in _MUTABLE_LOCAL_READ_TOOLS:
        return ToolEffect.MUTABLE_LOCAL_READ
    return ToolEffect.EXOGENOUS_OBSERVATION


def classify_tool_call(name: str, args: Optional[Mapping[str, Any]] = None) -> ToolEffect:
    """Classify a tool call, unwrapping Hermes's deferred ``tool_call`` bridge (``calls=[...]``)."""
    norm = (name or "").strip().lower()
    if norm == "tool_call":
        nested = _nested_deferred_calls(args)
        if nested:
            effects = {classify_tool(inner_name) for inner_name, _ in nested}
            if effects == {ToolEffect.ENDOGENOUS_VIEW}:
                return ToolEffect.ENDOGENOUS_VIEW
            if effects <= {ToolEffect.ENDOGENOUS_VIEW, ToolEffect.MUTABLE_LOCAL_READ}:
                return ToolEffect.MUTABLE_LOCAL_READ
        return ToolEffect.EXOGENOUS_OBSERVATION
    return classify_tool(norm)


def is_indirection_stub(content: str) -> bool:
    """True when ``content`` is already an Aura canonical tool-indirection pointer."""
    return (content or "").lstrip().startswith(_INDIRECTION_PREFIXES)


def is_endogenous_tool_failure(content: str) -> bool:
    """True only when an endogenous view tool call itself failed (never on recalled error text)."""
    stripped = _unwrap_untrusted_result(content).lstrip()
    if not stripped:
        return False
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                if obj.get("ok") is False or obj.get("success") is False:
                    return True
                err_val = obj.get("error")
                if err_val not in (None, False, "", 0):
                    return True
                return False
        except (ValueError, TypeError):
            pass
    return stripped[:16].lower().startswith("error")


def format_tool_indirection(
    name: str,
    args: Optional[Mapping[str, Any]],
    content: str,
) -> str:
    """Build a compact canonical coordinate pointer stub for a completed tool result."""
    tname = (name or "tool").strip()
    low = tname.lower()
    targs: Mapping[str, Any] = args if isinstance(args, Mapping) else {}
    unwrapped = _unwrap_untrusted_result(content)
    stripped = unwrapped.lstrip()
    parsed: Optional[dict[str, Any]] = None
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                parsed = obj
        except (ValueError, TypeError):
            parsed = None

    if low == "aura_zoom":
        if parsed and parsed.get("ok") is True:
            node = str(parsed.get("node") or "")
            mode = str(parsed.get("mode") or "")
            if mode in ("children", "descendants"):
                kids = [
                    f"L{c['level']}:{c['idx']}"
                    for c in (parsed.get("children") or [])
                    if isinstance(c, Mapping) and "level" in c and "idx" in c
                ]
                kids_txt = ", ".join(kids[:8]) if kids else "none"
                return f"[aura_zoom {node} -> {kids_txt}; call aura_zoom to reopen]"
            if parsed.get("msg_id") is not None:
                mid = parsed["msg_id"]
                return f"[aura_zoom {node}#{mid} ({mode}); call aura_zoom to reopen]"
            return f"[aura_zoom {node} ({mode}); call aura_zoom to reopen]"
        lvl, idx = targs.get("level"), targs.get("idx")
        coord = f"L{lvl}:{idx}" if lvl is not None and idx is not None else "node"
        return f"[aura_zoom {coord} ({len(content)} chars); call aura_zoom to reopen]"

    if low == "aura_recall":
        if parsed and parsed.get("ok") is True:
            q = one_line(str(parsed.get("query") or targs.get("query") or ""), 48)
            mode = str(parsed.get("mode") or targs.get("mode") or "fts")
            hits = parsed.get("hits") or []
            coords: list[str] = []
            for h in hits[:6]:
                if not isinstance(h, Mapping):
                    continue
                leaf = h.get("leaf") or h.get("node")
                mid = h.get("msg_id")
                if leaf and mid is not None:
                    coords.append(f"{leaf}#{mid}")
                elif leaf:
                    coords.append(str(leaf))
            count = parsed.get("count", len(hits))
            coord_txt = f" ({', '.join(coords)})" if coords else ""
            return f'[aura_recall "{q}" mode={mode} -> {count} hits{coord_txt}; call aura_recall to reopen]'
        q = one_line(str(targs.get("query") or ""), 48)
        return f'[aura_recall "{q}" ({len(content)} chars); call aura_recall to reopen]'

    if low == "aura_reduce":
        if parsed and parsed.get("ok") is True:
            node = str(parsed.get("node") or "")
            return f"[aura_reduce {node} -> updated]"
        lvl, idx = targs.get("level"), targs.get("idx")
        coord = f"L{lvl}:{idx}" if lvl is not None and idx is not None else "node"
        return f"[aura_reduce {coord}]"

    if low == "session_search":
        q = one_line(str(targs.get("query") or (parsed.get("query") if parsed else "") or ""), 48)
        if parsed:
            results = parsed.get("results") or parsed.get("sessions") or []
            if isinstance(results, list):
                sids = [
                    str(r.get("session_id") or r.get("id"))
                    for r in results[:5]
                    if isinstance(r, Mapping) and (r.get("session_id") or r.get("id"))
                ]
                sid_txt = f" ({', '.join(sids)})" if sids else ""
                return f'[session_search "{q}" -> {len(results)} matches{sid_txt}; call session_search to reopen]'
        return f'[session_search "{q}" ({len(content)} chars); call session_search to reopen]'

    if low == "tool_search":
        qs = targs.get("queries")
        q_txt = ", ".join(str(x)[:32] for x in qs[:3]) if isinstance(qs, list) else str(targs.get("query") or "")[:48]
        return f"[tool_search ({q_txt}) ({len(content)} chars); call tool_search to reopen]"

    if low == "tool_describe":
        names = targs.get("names")
        n_txt = ", ".join(str(x)[:32] for x in names[:4]) if isinstance(names, list) else str(names or "")[:48]
        return f"[tool_describe ({n_txt}) ({len(content)} chars); call tool_describe to reopen]"

    if low == "tool_call":
        nested = _nested_deferred_calls(targs)
        if nested:
            inner_names = ", ".join(n for n, _ in nested[:4])
            return f"[tool_call({inner_names}) ({len(content)} chars); re-call to reopen]"

    if low == "read_file":
        path = str(targs.get("path") or targs.get("file_path") or "")
        off = targs.get("offset")
        lim = targs.get("limit")
        span = f" offset={off} limit={lim}" if off is not None or lim is not None else ""
        target = path or "file"
        return f"[read_file {target}{span} ({len(content)} chars)]"

    if low == "search_files":
        pat = one_line(str(targs.get("pattern") or ""), 40)
        path = str(targs.get("path") or ".")
        return f"[search_files /{pat}/ in {path} ({len(content)} chars)]"

    if low == "skill_view":
        sname = str(targs.get("name") or "")
        fpath = str(targs.get("file_path") or "")
        suffix = f":{fpath}" if fpath else ""
        return f"[skill_view {sname}{suffix} ({len(content)} chars)]"

    if low == "skills_list":
        cat = str(targs.get("category") or "")
        suffix = f" category={cat}" if cat else ""
        return f"[skills_list{suffix} ({len(content)} chars)]"

    if low == "terminal":
        cmd = one_line(str(targs.get("command") or ""), 72)
        rc = parsed.get("exit_code") if parsed and isinstance(parsed.get("exit_code"), int) else "?"
        return f"[terminal `{cmd}` -> exit {rc} ({len(content)} chars)]" if cmd else f"[terminal -> exit {rc} ({len(content)} chars)]"

    if low == "process_manage":
        act = str(targs.get("action") or "")
        sid = str(targs.get("session_id") or "")
        detail = " ".join(p for p in (act, sid) if p)
        return f"[process_manage {detail} ({len(content)} chars)]" if detail else f"[process_manage ({len(content)} chars)]"

    summary, _ = _summarize_tool_call(tname, targs)
    return f"[{summary} ({len(content)} chars)]"

# Single-grapheme orthogonal emoji pool (zero ZWJ/variation selectors, zero English W_E overlap)
_ORTHOGONAL_EMOJI_POOL: tuple[str, ...] = (
    "🧭", "🦊", "🫐", "🪁", "🫧", "🧲", "🪘", "🪷", "🧷", "🪩", "🌵", "🐙", "🥨", "🎻", "🧊", "🦜",
    "🧿", "🍄", "🪨", "🪶", "🦔", "🍋", "🛸", "🧬", "🦚", "🏮", "🪸", "🪻", "🦉", "🐢", "🐝", "🦋",
    "🌻", "🍁", "🌰", "🍒", "🥝", "🥑", "🧀", "🥐", "🫖", "🏺", "🧱", "🪜", "🪣", "🪚", "🔩", "🔬",
    "🔭", "📡", "🔋", "🔌", "💡", "🔦", "🧯", "🧰", "🧪", "🧫", "⚓", "⛵", "🛶", "🚂", "🚲", "🎯",
)


def derive_archive_tag(seed: str, *, length: int = 6) -> str:
    """Derive a deterministic orthogonal emoji boundary tag from a local store/span seed."""
    n = max(3, min(10, int(length)))
    digest = hashlib.sha256(f"aura-archive-v1:{seed}".encode("utf-8")).digest()
    return "".join(_ORTHOGONAL_EMOJI_POOL[digest[i] % len(_ORTHOGONAL_EMOJI_POOL)] for i in range(n))

# Defensive text hygiene (ANSI escapes, control chars, inline <think> / harness wrappers, base64 blobs)
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_THINK_RE = re.compile(r"<\s*think\s*>[\s\S]*?</\s*think\s*>", re.IGNORECASE)
_WRAPPER_BLOCK_RE = re.compile(
    r"<\s*(?:memory-context|system-reminder|environment_context)\s*>[\s\S]*?</\s*(?:memory-context|system-reminder|environment_context)\s*>",
    re.IGNORECASE,
)
_DATA_URI_RE = re.compile(r"data:[a-zA-Z0-9/+.-]+;base64,[A-Za-z0-9+/=\s]{64,}")
_LONG_B64_RE = re.compile(r"(?<![A-Za-z0-9_/-])[A-Za-z0-9+/]{160,}={0,2}(?![A-Za-z0-9_/-])")
_WS_RE = re.compile(r"\s+")

# Hermes pruned-output / spillover / web-cache archive reference
_SPILL_PATH_RE = re.compile(
    r"(?:full result|saved to|full text|archive)[:\s]+((?:~|\.\.?|/)[^\s\"'`)\],;]*(?:cache/pruned|cache/web|spillover|terminal-output)[^\s\"'`)\],;]*)",
    re.IGNORECASE,
)

# Exact deterministic anchors (bounded O(1) per node, propagated upward across binary merges)
_URL_RE = re.compile(r"https?://[^\s<>\"'`)\]]+", re.IGNORECASE)
_PR_REF_RE = re.compile(r"(?<![A-Za-z0-9_/#])(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#[1-9][0-9]{0,6}\b")
_COMMIT_SHA_RE = re.compile(r"(?<![A-Za-z0-9_/-])(?:[0-9a-f]{7,12}|[0-9a-f]{40})(?![A-Za-z0-9_/-])")
_BRANCH_RE = re.compile(
    r"(?<![A-Za-z0-9_/-])(?:feat|fix|chore|docs|refactor|test|perf|ci|local)/[A-Za-z0-9._/-]{2,64}"
)
_ERROR_NAME_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:Error|Exception|Warning|Failure|Fault)\b")
# Extension-bearing file paths (aligned with Hermes Core _ANCHOR_PATTERNS, generalized across languages + POSIX ~/)
_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:/~.-])"
    r"(?:~?/(?:[A-Za-z0-9._-]+/)+|(?:\.\.?/)?(?:[A-Za-z0-9._-]+/)+)"
    r"[A-Za-z0-9._-]+\.[A-Za-z][A-Za-z0-9]{0,7}"
    r"(?::\d+)?"
)
_EXIT_ERR_RE = re.compile(r"\bexit(?:_code| code)?[=:\s]+([1-9][0-9]*)\b", re.IGNORECASE)
_JSON_NONNULL_ERR_RE = re.compile(r'"error"\s*:\s*(?=\S)(?!null\b|false\b|""\s*(?:[,}]|$))', re.IGNORECASE)


def _token_safe_prefix(text: str, max_chars: int) -> str:
    """Return a prefix of at most ``max_chars`` cut strictly on a whitespace boundary (never mid-token)."""
    if not text or max_chars <= 0 or len(text) <= max_chars:
        return text
    cut = max_chars
    while cut > 0 and not text[cut - 1].isspace():
        cut -= 1
    if cut > 0:
        return text[:cut].rstrip()
    return ""


def _is_tool_error(content: str) -> bool:
    """Deterministically classify a tool result as an error respecting Hermes wire contracts.

    Unwraps ``<untrusted_tool_result>`` envelopes and treats Hermes's benign ``exit_code_meaning``
    (``"not an error"``) and ``guardrail_refusal: true`` stop signals as non-errors.
    """
    unwrapped = _unwrap_untrusted_result(content)
    stripped = unwrapped.lstrip()
    if not stripped:
        return False
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                if obj.get("guardrail_refusal") is True:
                    return False
                meaning = str(obj.get("exit_code_meaning") or "").lower()
                rc = obj.get("exit_code")
                if isinstance(rc, int) and rc != 0:
                    if _NOT_AN_ERROR_MARKER in meaning:
                        return False
                    return True
                err_val = obj.get("error")
                if err_val not in (None, False, "", 0):
                    return True
                if obj.get("ok") is False or obj.get("success") is False:
                    return True
                return False
        except (ValueError, TypeError):
            pass
    head800 = unwrapped[:800]
    head400 = unwrapped[:400]
    return (
        bool(_EXIT_ERR_RE.search(head800))
        or "traceback (most recent call last)" in head800.lower()
        or bool(_JSON_NONNULL_ERR_RE.search(head400))
        or stripped[:16].lower().startswith("error")
    )
_SYNTHETIC_USER_PREFIXES = (
    "[async delegation",
    "[important:",
    "[out-of-band user message",
    "[context compaction",
    "[still in progress",
    "[internal notification",
)


def _is_synthetic_user_notice(text: str) -> bool:
    low = (text or "").lstrip().lower()
    return any(low.startswith(prefix) for prefix in _SYNTHETIC_USER_PREFIXES)

_NON_TEXT_PART_TYPES = frozenset({"image", "image_url", "input_image", "audio", "input_audio"})
_PATH_ARG_KEYS = ("path", "file_path", "target_path", "filename", "workdir")


def _sanitize_via_hermes(text: str) -> str:
    """Apply Hermes's public context sanitizer and secret redactor when available."""
    try:
        from agent.memory_manager import sanitize_context

        text = sanitize_context(text)
    except Exception:
        pass
    try:
        from agent.redact import redact_sensitive_text

        text = redact_sensitive_text(text, force=True, redact_url_credentials=True)
    except Exception:
        pass
    return text


def clean_text(raw: Any, *, max_chars: int = 0) -> str:
    """Normalize any Hermes message content shape into clean, redacted single-stream text."""
    text = flatten_content(raw)
    if not text:
        return ""
    text = _WRAPPER_BLOCK_RE.sub(" ", text)
    text = _THINK_RE.sub(" ", text)
    text = _sanitize_via_hermes(text)
    text = _ANSI_RE.sub("", text)
    text = _CTRL_RE.sub(" ", text)
    text = _DATA_URI_RE.sub("[inline-media]", text)
    text = _LONG_B64_RE.sub("[base64-blob]", text)
    text = text.strip()
    if max_chars > 0 and len(text) > max_chars:
        head = max(16, int(max_chars * 0.7))
        tail = max(8, max_chars - head - 5)
        text = text[:head].rstrip() + " ... " + text[-tail:].lstrip()
    return text


def one_line(text: str, max_bytes: int) -> str:
    """Collapse whitespace and fit cleanly within ``max_bytes`` UTF-8 bytes."""
    s = _WS_RE.sub(" ", text).strip()
    raw = s.encode("utf-8")
    if len(raw) <= max_bytes:
        return s
    if max_bytes <= 4:
        return raw[:max_bytes].decode("utf-8", errors="ignore")
    budget = max_bytes - 3
    cut = raw[:budget].decode("utf-8", errors="ignore").rstrip()
    return cut + "..."


def flatten_content(content: Any) -> str:
    """Extract plain text from string or OpenAI-style multimodal content blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item:
                    parts.append(item)
            elif isinstance(item, Mapping):
                ptype = str(item.get("type") or "").strip().lower()
                if ptype in _NON_TEXT_PART_TYPES:
                    parts.append(f"[{ptype}]")
                    continue
                for key in ("text", "content", "input_text", "output_text", "summary_text"):
                    val = item.get(key)
                    if isinstance(val, str) and val:
                        parts.append(val)
                        break
        return "\n".join(parts)
    if isinstance(content, Mapping):
        for key in ("text", "content"):
            val = content.get(key)
            if isinstance(val, str):
                return val
    return str(content)


def _row_attr(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def _parse_tool_calls_with_ids(raw_calls: Any) -> list[tuple[str, str, dict[str, Any]]]:
    """Decode structured tool_calls as ``(call_id, name, args_dict)`` tuples."""
    if not raw_calls:
        return []
    if isinstance(raw_calls, str):
        try:
            raw_calls = json.loads(raw_calls)
        except Exception:
            return []
    if not isinstance(raw_calls, list):
        return []
    out: list[tuple[str, str, dict[str, Any]]] = []
    for tc in raw_calls:
        if not isinstance(tc, Mapping):
            continue
        call_id = str(tc.get("id") or "").strip()
        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
        name = str(fn.get("name") or tc.get("name") or "").strip()
        if not name:
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
                args_dict = parsed if isinstance(parsed, dict) else {"raw": args[:160]}
            except Exception:
                args_dict = {"raw": args[:160]}
        elif isinstance(args, Mapping):
            args_dict = dict(args)
        else:
            args_dict = {}
        out.append((call_id, name, args_dict))
    return out


def _parse_tool_calls(raw_calls: Any) -> list[tuple[str, dict[str, Any]]]:
    """Decode structured tool_calls from a TranscriptRow or OpenAI assistant message."""
    return [(name, args) for _, name, args in _parse_tool_calls_with_ids(raw_calls)]


def _dedupe_bounded(items: Iterable[str], limit: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = item.strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
        if len(out) >= limit:
            break
    return out


def _is_path_anchor(item: str) -> bool:
    return "/" in item and not item.startswith(("feat/", "fix/", "chore/", "docs/", "refactor/", "test/", "perf/", "ci/", "local/")) and "#" not in item


def _path_antichain_dedupe(items: Iterable[str], limit: int) -> list[str]:
    """Deduplicate items while enforcing a strict maximal antichain over filesystem path prefixes.

    If a node already contains ``/a/b/file.py``, keeping its subsumed directory prefix ``/a/b``
    adds zero substring-search coverage (``H(p_short | p_long) = 0``) while consuming finite
    ``anchor_budget`` slots. Runs in ``O(total path segments)`` linear time via a strict
    ancestor-directory set before applying ``limit`` so redundant prefixes never evict distinct anchors.
    """
    unique: list[str] = []
    seen: set[str] = set()
    subsumed_prefixes: set[str] = set()
    for item in items:
        s = item.strip()
        if not s or s in seen:
            continue
        seen.add(s)
        unique.append(s)
        if _is_path_anchor(s):
            norm = s.rstrip("/")
            pos = norm.rfind("/")
            while pos > 0:
                parent = norm[:pos]
                if parent in subsumed_prefixes:
                    break
                subsumed_prefixes.add(parent)
                pos = norm.rfind("/", 0, pos)

    out: list[str] = []
    for s in unique:
        if _is_path_anchor(s) and s.rstrip("/") in subsumed_prefixes:
            continue
        out.append(s)
        if len(out) >= limit:
            break
    return out


def extract_anchors(text: str, *, limit: int = 12) -> list[str]:
    """Extract exact high-signal identifiers (PRs, branches, SHAs, error classes, paths).

    Strips full URLs before path/SHA matching so URL tails and hyphenated URL hashes never
    leak into filesystem paths or commit SHAs, skips externally ellipsized tokens (``...``/``…``),
    and returns a maximal path-prefix antichain bounded by ``limit``.
    """
    if not text:
        return []
    found: list[str] = []
    for m in _PR_REF_RE.finditer(text):
        found.append(m.group(0))
    for m in _ERROR_NAME_RE.finditer(text):
        found.append(m.group(0))

    # Strip full URLs before branch/SHA/file-path matching so https://domain/path never leaks as /domain/path
    no_urls = _URL_RE.sub(" ", text)
    for m in _BRANCH_RE.finditer(no_urls):
        raw = m.group(0)
        if raw.endswith("..") or no_urls[m.end() : m.end() + 1] == "…":
            continue
        cleaned = raw.rstrip(".,;:/")
        if cleaned:
            found.append(cleaned)
    for m in _COMMIT_SHA_RE.finditer(no_urls):
        tok = m.group(0)
        if any(c in "abcdef" for c in tok) and any(c.isdigit() for c in tok):
            found.append(tok)
    for m in _FILE_PATH_RE.finditer(no_urls):
        raw = m.group(0)
        if raw.endswith("..") or no_urls[m.end() : m.end() + 1] == "…":
            continue
        p = raw.rstrip(".,;:/")
        if p and not p.startswith("http"):
            found.append(p)
    return _path_antichain_dedupe(found, limit)


def _extract_tool_call_anchor_text(name: str, args: Mapping[str, Any]) -> str:
    """Return untruncated structured text from a tool call for lossless anchor extraction.

    Separated from ``_summarize_tool_call`` so lossy display truncation (e.g. 96-char terminal
    command previews) can never slice a path or SHA in half before ``extract_anchors`` sees it.
    """
    parts: list[str] = []
    for key in _PATH_ARG_KEYS:
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    if name == "terminal":
        cmd = args.get("command")
        if isinstance(cmd, str) and cmd.strip():
            parts.append(_token_safe_prefix(cmd.strip(), 2_000))
    return "\n".join(parts)


def _summarize_tool_call(name: str, args: Mapping[str, Any]) -> tuple[str, list[str]]:
    """Produce a 1-line preview summary of one tool call + structured file paths touched."""
    files: list[str] = []
    for k in _PATH_ARG_KEYS:
        v = args.get(k)
        if isinstance(v, str) and v.strip():
            files.append(v.strip())
    if name == "terminal":
        cmd = _WS_RE.sub(" ", str(args.get("command") or "")).strip()
        if len(cmd) > 96:
            cmd = cmd[:93] + "..."
        return f"{name} `{cmd}`" if cmd else name, files
    if name in {"read_file", "write_file", "patch"} and files:
        return f"{name} {files[0]}", files
    if name == "search_files":
        pat = str(args.get("pattern") or "")[:48]
        p = str(args.get("path") or ".")
        return f"{name} /{pat}/ in {p}", files
    if name == "aura_reduce":
        lvl, idx = args.get("level"), args.get("idx")
        coord = f"L{lvl}:{idx}" if lvl is not None and idx is not None else "node"
        return f"aura_reduce({coord})", files
    if name == "aura_zoom":
        lvl, idx = args.get("level"), args.get("idx")
        coord = f"L{lvl}:{idx}" if lvl is not None and idx is not None else "node"
        mid = args.get("msg_id")
        return (f"aura_zoom({coord}#{mid})" if mid is not None else f"aura_zoom({coord})"), files
    if name == "web_extract":
        urls = args.get("urls")
        if isinstance(urls, list) and urls:
            return f"{name} {str(urls[0])[:80]}", files
    if files:
        return f"{name} {files[0]}", files
    # Compact key=val preview
    kv = []
    for k, v in list(args.items())[:2]:
        sv = _WS_RE.sub(" ", str(v)).strip()
        if sv:
            kv.append(f"{k}={sv[:40]}")
    return (f"{name}({', '.join(kv)})" if kv else name), files


@dataclass(frozen=True)
class RoleSegment:
    """One typed segment extracted from a turn for role-tagged FTS5 retrieval."""

    msg_id: int
    role: str  # "user" | "assistant" | "tool_call" | "tool_result"
    text: str
    timestamp: float


@dataclass(frozen=True)
class TurnProjection:
    """Deterministic projection of one logical user turn (L0 leaf)."""

    session_id: str
    lo_msg_id: int
    hi_msg_id: int
    ts_start: float
    ts_end: float
    digest: str
    anchor_index: dict[str, Any]
    segments: tuple[RoleSegment, ...] = field(default_factory=tuple)
    anchor_uid: Optional[str] = None
    row_uids: tuple[tuple[str, int], ...] = field(default_factory=tuple)


def _row_msg_id(row: Any, fallback: int) -> int:
    for key in ("id", "_row_id"):
        raw_id = _row_attr(row, key, None)
        if raw_id is not None and not isinstance(raw_id, bool):
            try:
                return int(raw_id)
            except (TypeError, ValueError):
                continue
    return fallback


def _row_message_uid(row: Any) -> Optional[str]:
    uid = _row_attr(row, "message_uid", None)
    if isinstance(uid, str):
        s = uid.strip()
        if s:
            return s
    return None


def is_pushed_endogenous_row(row: Any) -> bool:
    """True for pushed endogenous scaffolding rows (compaction frontiers, hidden/model_only bridges).

    Unifies the pushed half of the Endogenous Kernel (``im(pi_q_push) <= ker(phi)``) across
    ``extract.py``, ``store.py``, and ``engine.py`` so pushed frontier/compaction blocks never
    re-enter leaves, ``node_anchors``, or ``segments_fts`` even without ``compressed_summary``.
    """
    if bool(_row_attr(row, "compressed_summary", False)) or bool(_row_attr(row, "_compressed_summary", False)):
        return True
    dk = str(_row_attr(row, "display_kind", "") or "").strip().lower()
    if dk == "hidden":
        return True
    dm = _row_attr(row, "display_metadata", None)
    if isinstance(dm, Mapping) and bool(dm.get("model_only")):
        return True
    raw_content = _row_attr(row, "content", None)
    text = raw_content if isinstance(raw_content, str) else flatten_content(raw_content)
    if text and text.lstrip().startswith(("[CONTEXT COMPACTION", "[CONTEXT SUMMARY]:")):
        return True
    return False


def format_date(ts: float) -> str:
    if not ts or ts <= 0:
        return "unknown"
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d")
    except (OSError, OverflowError, ValueError):
        return "unknown"


def project_turn(
    session_id: str,
    rows: Sequence[Any],
    *,
    node_max_bytes: int = 512,
    anchor_budget: int = 12,
    tool_preview_chars: int = 300,
) -> TurnProjection:
    """Deterministically compile one Hermes user turn (PromptPage rows) into a leaf projection."""
    user_asks: list[str] = []
    assistant_texts: list[str] = []
    actions: list[str] = []
    errors: list[str] = []
    files: list[str] = []
    spill_refs: list[str] = []
    raw_anchor_pool: list[str] = []
    segments: list[RoleSegment] = []

    msg_ids: list[int] = []
    timestamps: list[float] = []
    anchor_uid: Optional[str] = None
    row_uids: list[tuple[str, int]] = []
    seen_uids: set[str] = set()
    call_id_to_meta: dict[str, tuple[str, dict[str, Any]]] = {}

    for idx, row in enumerate(rows):
        if is_pushed_endogenous_row(row):
            continue
        msg_id = _row_msg_id(row, idx)
        msg_ids.append(msg_id)
        uid = _row_message_uid(row)
        if uid and uid not in seen_uids:
            seen_uids.add(uid)
            row_uids.append((uid, msg_id))

        raw_ts = _row_attr(row, "timestamp", 0.0)
        try:
            ts = float(raw_ts or 0.0)
        except (TypeError, ValueError):
            ts = 0.0
        if ts > 0:
            timestamps.append(ts)

        role = str(_row_attr(row, "role", "") or "").strip().lower()
        content = clean_text(_row_attr(row, "content", ""))

        if role == "user":
            if anchor_uid is None and uid:
                anchor_uid = uid
            if content:
                user_asks.append(content)
                raw_anchor_pool.append(content)
                segments.append(
                    RoleSegment(msg_id=msg_id, role="user", text=_token_safe_prefix(content, 16_000), timestamp=ts)
                )
        elif role == "assistant":
            tcalls = _parse_tool_calls_with_ids(_row_attr(row, "tool_calls", None))
            for tc_id, tc_name, tc_args in tcalls:
                if tc_id:
                    call_id_to_meta[tc_id] = (tc_name, tc_args)
                if classify_tool_call(tc_name, tc_args) != ToolEffect.ENDOGENOUS_VIEW:
                    line, tc_files = _summarize_tool_call(tc_name, tc_args)
                    actions.append(line)
                    files.extend(tc_files)
                    # Extract anchors strictly from untruncated args (never from 96-char display preview `line`)
                    tc_anchor_text = _extract_tool_call_anchor_text(tc_name, tc_args)
                    if tc_anchor_text:
                        raw_anchor_pool.append(tc_anchor_text)
                    segments.append(RoleSegment(msg_id=msg_id, role="tool_call", text=line, timestamp=ts))
            if content:
                assistant_texts.append(content)
                raw_anchor_pool.append(content)
                segments.append(
                    RoleSegment(msg_id=msg_id, role="assistant", text=_token_safe_prefix(content, 16_000), timestamp=ts)
                )
        elif role == "tool":
            tc_id = str(_row_attr(row, "tool_call_id", "") or "").strip()
            meta = call_id_to_meta.get(tc_id) if tc_id else None
            raw_tname = str(_row_attr(row, "tool_name", "") or _row_attr(row, "name", "") or "").strip()
            tname = raw_tname or (meta[0] if meta else "tool")
            targs = meta[1] if meta else {}
            effect = classify_tool_call(tname, targs)

            if effect == ToolEffect.ENDOGENOUS_VIEW:
                # Endogenous kernel: never re-index recalled history into FTS5 or raw_anchor_pool.
                if is_endogenous_tool_failure(content):
                    preview = one_line(content, tool_preview_chars)
                    if preview:
                        errors.append(f"{tname}: {preview[:140]}")
                        segments.append(
                            RoleSegment(msg_id=msg_id, role="tool_result", text=f"{tname}: {preview}", timestamp=ts)
                        )
                continue

            for m in _SPILL_PATH_RE.finditer(content):
                spill_refs.append(m.group(1).rstrip(".,;:"))

            is_err = _is_tool_error(content)
            if effect == ToolEffect.MUTABLE_LOCAL_READ:
                # Local reads already record paths via tool_call/files; avoid scraping arbitrary file bodies into anchors.
                if is_err:
                    preview = one_line(content, tool_preview_chars) if content else ""
                    if preview:
                        errors.append(f"{tname}: {preview[:140]}")
                        segments.append(
                            RoleSegment(msg_id=msg_id, role="tool_result", text=f"{tname}: {preview}", timestamp=ts)
                        )
                elif content:
                    stub = format_tool_indirection(tname, targs, content)
                    segments.append(RoleSegment(msg_id=msg_id, role="tool_result", text=stub, timestamp=ts))
                continue

            raw_anchor_pool.append(_token_safe_prefix(content, max(1_500, tool_preview_chars * 5)))
            preview = one_line(content, tool_preview_chars) if content else ""
            if is_err and preview:
                errors.append(f"{tname}: {preview[:140]}")
            if preview:
                segments.append(
                    RoleSegment(msg_id=msg_id, role="tool_result", text=f"{tname}: {preview}", timestamp=ts)
                )

    lo_id = min(msg_ids) if msg_ids else 0
    hi_id = max(msg_ids) if msg_ids else 0
    ts_start = min(timestamps) if timestamps else 0.0
    ts_end = max(timestamps) if timestamps else ts_start

    dedup_files = _path_antichain_dedupe(files, anchor_budget)
    dedup_spills = _dedupe_bounded(spill_refs, max(4, anchor_budget // 2))
    dedup_errors = _dedupe_bounded(errors, max(4, anchor_budget // 3))
    dedup_actions = _dedupe_bounded(actions, max(6, (anchor_budget * 2) // 3))
    anchors = extract_anchors("\n".join(raw_anchor_pool), limit=anchor_budget)

    ask_budget = max(64, int(node_max_bytes * 0.35))
    reply_budget = max(64, int(node_max_bytes * (0.35 if len(user_asks[0]) <= 24 else 0.31))) if user_asks else ask_budget
    primary_ask = one_line(user_asks[0], ask_budget) if user_asks else "(no user text)"
    raw_reply = assistant_texts[-1] if assistant_texts else ""
    final_reply = one_line(raw_reply, reply_budget) if raw_reply else ""

    parts: list[str] = [f"user: {primary_ask}"]
    if final_reply:
        parts.append(f"reply: {final_reply}")
        # When user prompt is very terse ("boop", "go", "ok"), surface key tool actions alongside reply
        if len(primary_ask) <= 24 and dedup_actions:
            parts.append(f"tools: {', '.join(dedup_actions[:2])}")
    elif dedup_actions:
        parts.append(f"tools: {', '.join(dedup_actions[:3])}")
    if dedup_errors:
        parts.append(f"err: {dedup_errors[0][:96]}")

    digest = one_line(" | ".join(parts), node_max_bytes)

    anchor_index: dict[str, Any] = {
        "user_asks": [one_line(a, 140) for a in user_asks[:2]],
        "files": dedup_files,
        "spills": dedup_spills,
        "errors": [one_line(e, 140) for e in dedup_errors],
        "actions": dedup_actions[:6],
        "anchors": anchors,
        "sessions": [session_id],
        "turn_count": 1,
    }

    return TurnProjection(
        session_id=session_id,
        lo_msg_id=lo_id,
        hi_msg_id=hi_id,
        ts_start=ts_start,
        ts_end=ts_end,
        digest=digest,
        anchor_index=anchor_index,
        segments=tuple(segments),
        anchor_uid=anchor_uid,
        row_uids=tuple(row_uids),
    )


def merge_nodes(
    left_text: str,
    left_index: Mapping[str, Any],
    right_text: str,
    right_index: Mapping[str, Any],
    *,
    node_max_bytes: int = 512,
    anchor_budget: int = 12,
) -> tuple[str, dict[str, Any]]:
    """Deterministically merge two adjacent binary-tree nodes (newest-biased recency + exact anchors)."""
    # Prefer newer (right) items first when bounding, maintaining strict maximal path-prefix antichains.
    r_files = list(right_index.get("files") or [])
    l_files = list(left_index.get("files") or [])
    files = _path_antichain_dedupe(r_files + l_files, anchor_budget)

    r_spills = list(right_index.get("spills") or [])
    l_spills = list(left_index.get("spills") or [])
    spills = _dedupe_bounded(r_spills + l_spills, max(4, anchor_budget // 2))

    r_anchors = list(right_index.get("anchors") or [])
    l_anchors = list(left_index.get("anchors") or [])
    anchors = _path_antichain_dedupe(r_anchors + l_anchors, anchor_budget)

    r_errors = list(right_index.get("errors") or [])
    l_errors = list(left_index.get("errors") or [])
    errors = _dedupe_bounded(r_errors + l_errors, 4)

    r_asks = list(right_index.get("user_asks") or [])
    l_asks = list(left_index.get("user_asks") or [])
    # Prefer genuine human asks over synthetic gateway/delegation banners when summarizing multi-turn trajectories
    l_human = [a for a in l_asks if not _is_synthetic_user_notice(a)]
    r_human = [a for a in r_asks if not _is_synthetic_user_notice(a)]
    opening_ask = (l_human[0] if l_human else (r_human[0] if r_human else (l_asks[0] if l_asks else (r_asks[0] if r_asks else ""))))
    closing_ask = (r_human[-1] if r_human else (l_human[-1] if l_human else (r_asks[-1] if r_asks else (l_asks[-1] if l_asks else ""))))
    user_asks = _dedupe_bounded(
        [a for a in (opening_ask, closing_ask) if a] + r_human[-2:] + l_human[1:] + r_asks[-1:],
        3,
    )

    sessions = _dedupe_bounded(
        list(left_index.get("sessions") or []) + list(right_index.get("sessions") or []),
        8,
    )
    turn_count = int(left_index.get("turn_count") or 1) + int(right_index.get("turn_count") or 1)

    summary_parts: list[str] = []
    if opening_ask and closing_ask and opening_ask != closing_ask:
        summary_parts.append(
            f"{turn_count} turns: {one_line(opening_ask, 120)} -> {one_line(closing_ask, 140)}"
        )
    elif opening_ask:
        summary_parts.append(f"{turn_count} turns: {one_line(opening_ask, 200)}")
    else:
        half_budget = max(80, (node_max_bytes - 10) // 2)
        summary_parts.append(f"{one_line(left_text, half_budget)} ; {one_line(right_text, half_budget)}")
    if files:
        summary_parts.append(f"files: {', '.join(files[:4])}")
    if errors:
        summary_parts.append(f"err: {one_line(errors[0], 96)}")
    merged_text = one_line(" | ".join(summary_parts), node_max_bytes)

    merged_index: dict[str, Any] = {
        "user_asks": user_asks,
        "files": files,
        "spills": spills,
        "errors": errors,
        "actions": [],
        "anchors": anchors,
        "sessions": sessions,
        "turn_count": turn_count,
    }
    return merged_text, merged_index


def render_preview_rows(rows: Sequence[Any], *, tool_preview_chars: int = 300) -> str:
    """Render a leaf's raw TranscriptRows as a bounded preview (user/assistant + 1-line tool pointers)."""
    lines: list[str] = []
    call_id_to_meta: dict[str, tuple[str, dict[str, Any]]] = {}
    for idx, row in enumerate(rows):
        if is_pushed_endogenous_row(row):
            continue
        raw_id = _row_msg_id(row, idx)
        role = str(_row_attr(row, "role", "") or "").strip().lower()
        content = clean_text(_row_attr(row, "content", ""))
        if role == "user":
            lines.append(f"[#{raw_id} user] {content}")
        elif role == "assistant":
            tcalls = _parse_tool_calls_with_ids(_row_attr(row, "tool_calls", None))
            for tc_id, tc_name, tc_args in tcalls:
                if tc_id:
                    call_id_to_meta[tc_id] = (tc_name, tc_args)
                summary, _ = _summarize_tool_call(tc_name, tc_args)
                lines.append(f"[#{raw_id} tool_call] {summary}")
            if content:
                lines.append(f"[#{raw_id} assistant] {content}")
        elif role == "tool":
            tc_id = str(_row_attr(row, "tool_call_id", "") or "").strip()
            meta = call_id_to_meta.get(tc_id) if tc_id else None
            raw_tname = str(_row_attr(row, "tool_name", "") or _row_attr(row, "name", "") or "").strip()
            tname = raw_tname or (meta[0] if meta else "tool")
            targs = meta[1] if meta else {}
            if classify_tool_call(tname, targs) == ToolEffect.ENDOGENOUS_VIEW and not is_endogenous_tool_failure(content):
                lines.append(f"[#{raw_id} tool_result:{tname}] {format_tool_indirection(tname, targs, content)}")
            else:
                preview = clean_text(content, max_chars=tool_preview_chars)
                lines.append(f"[#{raw_id} tool_result:{tname}] {one_line(preview, tool_preview_chars + 16)}")
    return "\n".join(lines) if lines else "(empty turn)"
