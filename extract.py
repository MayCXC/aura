"""Deterministic turn projection and anchor extraction over Hermes TranscriptRows.

Uses Hermes's structured ``TranscriptRow`` fields (``role``, ``content``,
``tool_calls``, ``tool_name``) and public sanitizers (``agent.memory_manager.sanitize_context``,
``agent.redact.redact_sensitive_text``) so Aura never needs a fragile flat-JSONL
compiler frontend. Only defensive ANSI/control/base64 stripping runs on raw text.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional, Sequence

# Defensive text hygiene (ANSI escapes, control chars, inline <think> / harness tags, base64 blobs)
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

# Hermes pruned-output spill reference (from agent/context_compressor_prune.py)
_SPILL_PATH_RE = re.compile(
    r"(?:full result|saved to|full text|archive)[:\s]+((?:~|\.\.?|/)[^\s\"'`)\],;]*(?:cache/pruned|spillover|terminal-output)[^\s\"'`)\],;]*)",
    re.IGNORECASE,
)

# Exact deterministic anchors (bounded O(1) per node, propagated upward across binary merges)
_PR_REF_RE = re.compile(r"(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#[1-9][0-9]{0,6}\b")
_COMMIT_SHA_RE = re.compile(r"\b(?:[0-9a-f]{7,12}|[0-9a-f]{40})\b")
_BRANCH_RE = re.compile(r"\b(?:feat|fix|chore|docs|refactor|test|perf|ci|local)/[A-Za-z0-9._/-]{2,64}\b")
_ERROR_NAME_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:Error|Exception|Warning|Failure|Fault)\b")
_FILE_PATH_RE = re.compile(
    r"(?:(?:/[A-Za-z0-9._-]+){2,}|(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8})(?::\d+)?"
)
_EXIT_ERR_RE = re.compile(r"\bexit(?:_code| code)?[=:\s]+([1-9][0-9]*)\b", re.IGNORECASE)
_JSON_NONNULL_ERR_RE = re.compile(r'"error"\s*:\s*(?=\S)(?!null\b|false\b|""\s*(?:[,}]|$))', re.IGNORECASE)


def _is_tool_error(content: str) -> bool:
    """Deterministically classify a tool result as an error without tripping on JSON ``error: null``."""
    stripped = content.lstrip()
    if not stripped:
        return False
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                rc = obj.get("exit_code")
                if isinstance(rc, int) and rc != 0:
                    return True
                err_val = obj.get("error")
                if err_val not in (None, False, "", 0):
                    return True
                if obj.get("ok") is False or obj.get("success") is False:
                    return True
                return False
        except (ValueError, TypeError):
            pass
    head800 = content[:800]
    head400 = content[:400]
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


def _parse_tool_calls(raw_calls: Any) -> list[tuple[str, dict[str, Any]]]:
    """Decode structured tool_calls from a TranscriptRow or OpenAI assistant message."""
    if not raw_calls:
        return []
    if isinstance(raw_calls, str):
        try:
            raw_calls = json.loads(raw_calls)
        except Exception:
            return []
    if not isinstance(raw_calls, list):
        return []
    out: list[tuple[str, dict[str, Any]]] = []
    for tc in raw_calls:
        if not isinstance(tc, Mapping):
            continue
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
        out.append((name, args_dict))
    return out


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


_FILLER_OPENER_RE = re.compile(
    r"^(?:"
    r"(?:fair|good|great|nice|solid|valid)\s+(?:call-?outs?|catches?|catch|point|points|question|check|checks)"
    r"|(?:got\s+it|gotcha|makes\s+sense|understood|sure(?:\s+thing)?|yes|yep|yeah|right|agreed|copy\s+that|done|all\s+set|my\s+bad)"
    r")(?:\s*[!.,:;—–-]+\s*)+",
    re.IGNORECASE,
)


def _strip_filler_opener(text: str) -> str:
    """Trim leading conversational pleasantries from a reply so L0 digests lead with signal."""
    s = _WS_RE.sub(" ", (text or "")).strip()
    if not s:
        return ""
    for _ in range(2):
        nxt = _FILLER_OPENER_RE.sub("", s, count=1).strip()
        if nxt and nxt != s and len(nxt) >= 16:
            s = nxt
        else:
            break
    return s


def extract_anchors(text: str, *, limit: int = 12) -> list[str]:
    """Extract exact high-signal identifiers (PRs, branches, SHAs, error classes, paths)."""
    if not text:
        return []
    found: list[str] = []
    for m in _PR_REF_RE.finditer(text):
        found.append(m.group(0))
    for m in _BRANCH_RE.finditer(text):
        found.append(m.group(0))
    for m in _ERROR_NAME_RE.finditer(text):
        found.append(m.group(0))
    for m in _COMMIT_SHA_RE.finditer(text):
        tok = m.group(0)
        # Filter purely decimal numbers (ports, timestamps, counts) so only real hex SHAs survive.
        if any(c in "abcdef" for c in tok) and any(c.isdigit() for c in tok):
            found.append(tok)
    for m in _FILE_PATH_RE.finditer(text):
        p = m.group(0).rstrip(".,;:")
        if not p.startswith("http"):
            found.append(p)
    return _dedupe_bounded(found, limit)


_extract_anchors = extract_anchors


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


def _is_model_only_or_hidden_row(row: Any) -> bool:
    if bool(_row_attr(row, "compressed_summary", False)) or bool(_row_attr(row, "_compressed_summary", False)):
        return True
    dk = str(_row_attr(row, "display_kind", "") or "").strip().lower()
    if dk == "hidden":
        return True
    dm = _row_attr(row, "display_metadata", None)
    if isinstance(dm, Mapping) and bool(dm.get("model_only")):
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

    for idx, row in enumerate(rows):
        if _is_model_only_or_hidden_row(row):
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
                segments.append(RoleSegment(msg_id=msg_id, role="user", text=content[:16_000], timestamp=ts))
        elif role == "assistant":
            tcalls = _parse_tool_calls(_row_attr(row, "tool_calls", None))
            for tc_name, tc_args in tcalls:
                line, tc_files = _summarize_tool_call(tc_name, tc_args)
                actions.append(line)
                files.extend(tc_files)
                raw_anchor_pool.append(line)
                segments.append(RoleSegment(msg_id=msg_id, role="tool_call", text=line, timestamp=ts))
            if content:
                assistant_texts.append(content)
                raw_anchor_pool.append(content)
                segments.append(RoleSegment(msg_id=msg_id, role="assistant", text=content[:16_000], timestamp=ts))
        elif role == "tool":
            tname = str(_row_attr(row, "tool_name", "") or "tool").strip()
            for m in _SPILL_PATH_RE.finditer(content):
                spill_refs.append(m.group(1).rstrip(".,;:"))
            raw_anchor_pool.append(content[:1500])
            # Detect errors/non-zero exits deterministically (never treat JSON "error": null / false / "" as an error)
            is_err = _is_tool_error(content)
            preview = one_line(content, 240) if content else ""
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

    dedup_files = _dedupe_bounded(files, anchor_budget)
    dedup_spills = _dedupe_bounded(spill_refs, max(4, anchor_budget // 2))
    dedup_errors = _dedupe_bounded(errors, 4)
    dedup_actions = _dedupe_bounded(actions, 8)
    anchors = _extract_anchors("\n".join(raw_anchor_pool), limit=anchor_budget)

    primary_ask = one_line(user_asks[0], 180) if user_asks else "(no user text)"
    raw_reply = _strip_filler_opener(assistant_texts[-1]) if assistant_texts else ""
    final_reply = one_line(raw_reply, 180 if len(primary_ask) <= 24 else 160) if raw_reply else ""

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
    # Prefer newer (right) items first when bounding, while keeping older unique anchors up to cap.
    r_files = list(right_index.get("files") or [])
    l_files = list(left_index.get("files") or [])
    files = _dedupe_bounded(r_files + l_files, anchor_budget)

    r_spills = list(right_index.get("spills") or [])
    l_spills = list(left_index.get("spills") or [])
    spills = _dedupe_bounded(r_spills + l_spills, max(4, anchor_budget // 2))

    r_anchors = list(right_index.get("anchors") or [])
    l_anchors = list(left_index.get("anchors") or [])
    anchors = _dedupe_bounded(r_anchors + l_anchors, anchor_budget)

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
    for idx, row in enumerate(rows):
        if _is_model_only_or_hidden_row(row):
            continue
        raw_id = _row_msg_id(row, idx)
        role = str(_row_attr(row, "role", "") or "").strip().lower()
        content = clean_text(_row_attr(row, "content", ""))
        if role == "user":
            lines.append(f"[#{raw_id} user] {content}")
        elif role == "assistant":
            tcalls = _parse_tool_calls(_row_attr(row, "tool_calls", None))
            for tc_name, tc_args in tcalls:
                summary, _ = _summarize_tool_call(tc_name, tc_args)
                lines.append(f"[#{raw_id} tool_call] {summary}")
            if content:
                lines.append(f"[#{raw_id} assistant] {content}")
        elif role == "tool":
            tname = str(_row_attr(row, "tool_name", "") or "tool").strip()
            preview = clean_text(content, max_chars=tool_preview_chars)
            lines.append(f"[#{raw_id} tool_result:{tname}] {one_line(preview, tool_preview_chars + 16)}")
    return "\n".join(lines) if lines else "(empty turn)"
