"""Configuration resolution for Aura.

Reads Hermes's standard ``compression.*`` settings for *when* compaction fires
(single source of truth, no duplicate threshold knobs) and Aura's own tree /
frontier settings from ``aura:`` in ``config.yaml`` plus optional provider-owned
overrides stored inside ``aura.db`` (``STORAGE_PROVIDER``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

PLUGIN_NAME = "aura"
AUX_TASK_NAME = "aura_summary"
AUX_TASK_DISPLAY_NAME = "Aura tree merges"
AUX_TASK_DESCRIPTION = (
    "Optional background semantic summaries for folded Aura binary-tree memory nodes."
)

# Defaults: ~8K-token working frontier (32 KB -> 16 KB fold) with <= 512B variable-length nodes.
DEFAULT_FRONTIER_HIGH_BYTES = 32_000
DEFAULT_FRONTIER_LOW_RATIO = 0.5
DEFAULT_FRONTIER_WINDOW_RATIO = 0.06
DEFAULT_NODE_MAX_BYTES = 512
DEFAULT_ANCHOR_BUDGET = 12
DEFAULT_AUX_SUMMARY = False
DEFAULT_AUX_CONTEXT_BYTES = 16_000
DEFAULT_TOOL_PREVIEW_CHARS = 300
DEFAULT_ARCHIVE_TAG_LENGTH = 6
DEFAULT_COLD_PRUNE_MIN_RECLAIM_BYTES = 512

DEFAULT_COMPRESSION_THRESHOLD = 0.75
DEFAULT_PROTECT_FIRST_N = 0
DEFAULT_PROTECT_LAST_N = 6

EDITABLE_KEYS: tuple[str, ...] = (
    "frontier_high_bytes",
    "frontier_low_ratio",
    "frontier_window_ratio",
    "node_max_bytes",
    "anchor_budget",
    "aux_summary",
    "aux_context_bytes",
    "tool_preview_chars",
    "archive_tag_length",
    "cold_prune_min_reclaim_bytes",
)


def _parse_archive_tag_length(val: Any, default: int = DEFAULT_ARCHIVE_TAG_LENGTH) -> int:
    """0 disables XML emoji tags (e.g. pure SSMs); positive values clamp to [3, 10]."""
    if isinstance(val, bool) or val is None:
        return default
    try:
        n = int(float(val))
    except (TypeError, ValueError):
        return default
    if n <= 0:
        return 0
    return max(3, min(10, n))


def _clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    if isinstance(val, bool):
        return default
    try:
        n = int(float(val))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


def _clamp_float(val: Any, default: float, lo: float, hi: float) -> float:
    if isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if f != f:  # NaN
        return default
    return max(lo, min(hi, f))


def _to_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s in {"1", "true", "yes", "on"}:
            return True
        if s in {"0", "false", "no", "off", ""}:
            return False
    return default


@dataclass(frozen=True)
class AuraConfig:
    """Resolved runtime configuration for one profile's Aura instance."""

    # Aura tree, frontier, & boundary knobs
    frontier_high_bytes: int = DEFAULT_FRONTIER_HIGH_BYTES
    frontier_low_ratio: float = DEFAULT_FRONTIER_LOW_RATIO
    frontier_window_ratio: float = DEFAULT_FRONTIER_WINDOW_RATIO
    node_max_bytes: int = DEFAULT_NODE_MAX_BYTES
    anchor_budget: int = DEFAULT_ANCHOR_BUDGET
    aux_summary: bool = DEFAULT_AUX_SUMMARY
    aux_context_bytes: int = DEFAULT_AUX_CONTEXT_BYTES
    tool_preview_chars: int = DEFAULT_TOOL_PREVIEW_CHARS
    archive_tag_length: int = DEFAULT_ARCHIVE_TAG_LENGTH
    cold_prune_min_reclaim_bytes: int = DEFAULT_COLD_PRUNE_MIN_RECLAIM_BYTES

    # Inherited from Hermes core's ``compression:`` config section
    threshold_percent: float = DEFAULT_COMPRESSION_THRESHOLD
    threshold_tokens_cap: Optional[int] = None
    model_thresholds: dict[str, float] = field(default_factory=dict)
    protect_first_n: int = DEFAULT_PROTECT_FIRST_N
    protect_last_n: int = DEFAULT_PROTECT_LAST_N

    def effective_frontier_high(self, context_length: int = 0) -> int:
        """Bound frontier ceiling to ``frontier_window_ratio`` of context window (~bytes), floored at 4 nodes."""
        if context_length and context_length > 0:
            min_floor = max(4 * self.node_max_bytes, 2_048)
            window_cap = max(min_floor, int(context_length * self.frontier_window_ratio * 4))
            return min(self.frontier_high_bytes, window_cap)
        return self.frontier_high_bytes

    def to_field_dict(self) -> dict[str, Any]:
        return {
            "frontier_high_bytes": self.frontier_high_bytes,
            "frontier_low_ratio": self.frontier_low_ratio,
            "frontier_window_ratio": self.frontier_window_ratio,
            "node_max_bytes": self.node_max_bytes,
            "anchor_budget": self.anchor_budget,
            "aux_summary": self.aux_summary,
            "aux_context_bytes": self.aux_context_bytes,
            "tool_preview_chars": self.tool_preview_chars,
            "archive_tag_length": self.archive_tag_length,
            "cold_prune_min_reclaim_bytes": self.cold_prune_min_reclaim_bytes,
        }


def _parse_yaml_file(cfg_path: Path) -> dict[str, Any]:
    """Parse a YAML config file using Hermes's public ``hermes_yaml.safe_load`` (with standalone fallback)."""
    text = cfg_path.read_text(encoding="utf-8")
    try:
        from hermes_yaml import safe_load as hermes_safe_load

        loaded = hermes_safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        pass
    try:
        import yaml  # type: ignore[import-not-found]

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        pass
    try:
        from ruamel.yaml import YAML  # type: ignore[import-not-found]

        loaded = YAML(typ="safe").load(text)
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def hermes_config_path(hermes_home: Optional[str | Path] = None) -> Optional[Path]:
    """Return the profile-scoped Hermes ``config.yaml`` path without reading it."""
    if hermes_home is not None:
        return Path(hermes_home) / "config.yaml"
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home()) / "config.yaml"
    except Exception:
        return None


def load_hermes_config_dict(hermes_home: Optional[str | Path] = None) -> dict[str, Any]:
    """Read the profile's Hermes ``config.yaml`` strictly scoped to ``hermes_home`` (or active profile)."""
    cfg_path = hermes_config_path(hermes_home)
    if cfg_path is not None:
        if not cfg_path.is_file():
            return {}
        try:
            return _parse_yaml_file(cfg_path)
        except Exception:
            return {}
    try:
        from hermes_cli.config import load_config_readonly

        data = load_config_readonly()
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def resolve_config(
    hermes_config: Optional[Mapping[str, Any]] = None,
    *,
    db_overrides: Optional[Mapping[str, Any]] = None,
    hermes_home: Optional[str | Path] = None,
) -> AuraConfig:
    """Merge Hermes ``compression:`` + ``aura:`` YAML + ``aura.db`` UI overrides."""
    root: dict[str, Any] = (
        dict(hermes_config) if isinstance(hermes_config, Mapping) else load_hermes_config_dict(hermes_home)
    )

    raw_comp = root.get("compression")
    comp: dict[str, Any] = dict(raw_comp) if isinstance(raw_comp, Mapping) else {}
    raw_aura = root.get("aura")
    merged_aura: dict[str, Any] = dict(raw_aura) if isinstance(raw_aura, Mapping) else {}
    if isinstance(db_overrides, Mapping):
        for k, v in db_overrides.items():
            if k in EDITABLE_KEYS and v is not None:
                merged_aura[k] = v

    raw_mt = comp.get("model_thresholds")
    mt_map: dict[str, Any] = dict(raw_mt) if isinstance(raw_mt, Mapping) else {}
    model_thresholds: dict[str, float] = {}
    for k, v in mt_map.items():
        try:
            f = float(v)
            if 0.05 <= f <= 0.98:
                model_thresholds[str(k)] = f
        except (TypeError, ValueError):
            continue

    raw_cap = comp.get("threshold_tokens")
    cap: Optional[int] = None
    if raw_cap is not None and not isinstance(raw_cap, bool):
        try:
            c = int(raw_cap)
            if c > 0:
                cap = c
        except (TypeError, ValueError):
            pass

    return AuraConfig(
        frontier_high_bytes=_clamp_int(
            merged_aura.get("frontier_high_bytes"), DEFAULT_FRONTIER_HIGH_BYTES, 4_000, 512_000
        ),
        frontier_low_ratio=_clamp_float(
            merged_aura.get("frontier_low_ratio"), DEFAULT_FRONTIER_LOW_RATIO, 0.25, 0.85
        ),
        frontier_window_ratio=_clamp_float(
            merged_aura.get("frontier_window_ratio"), DEFAULT_FRONTIER_WINDOW_RATIO, 0.01, 0.50
        ),
        node_max_bytes=_clamp_int(
            merged_aura.get("node_max_bytes"), DEFAULT_NODE_MAX_BYTES, 160, 2_048
        ),
        anchor_budget=_clamp_int(
            merged_aura.get("anchor_budget"), DEFAULT_ANCHOR_BUDGET, 2, 64
        ),
        aux_summary=_to_bool(merged_aura.get("aux_summary"), DEFAULT_AUX_SUMMARY),
        aux_context_bytes=_clamp_int(
            merged_aura.get("aux_context_bytes"), DEFAULT_AUX_CONTEXT_BYTES, 2_000, 128_000
        ),
        tool_preview_chars=_clamp_int(
            merged_aura.get("tool_preview_chars"), DEFAULT_TOOL_PREVIEW_CHARS, 80, 4_000
        ),
        archive_tag_length=_parse_archive_tag_length(
            merged_aura.get("archive_tag_length"), DEFAULT_ARCHIVE_TAG_LENGTH
        ),
        cold_prune_min_reclaim_bytes=_clamp_int(
            merged_aura.get("cold_prune_min_reclaim_bytes"), DEFAULT_COLD_PRUNE_MIN_RECLAIM_BYTES, 0, 512_000
        ),
        threshold_percent=_clamp_float(
            comp.get("threshold"), DEFAULT_COMPRESSION_THRESHOLD, 0.05, 0.98
        ),
        threshold_tokens_cap=cap,
        model_thresholds=model_thresholds,
        protect_first_n=_clamp_int(comp.get("protect_first_n"), DEFAULT_PROTECT_FIRST_N, 0, 20),
        protect_last_n=_clamp_int(comp.get("protect_last_n"), DEFAULT_PROTECT_LAST_N, 1, 50),
    )


def parse_editable_overrides(values: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize dashboard/CLI field updates for persistence in ``aura.db``."""
    out: dict[str, Any] = {}
    if "frontier_high_bytes" in values:
        out["frontier_high_bytes"] = _clamp_int(
            values["frontier_high_bytes"], DEFAULT_FRONTIER_HIGH_BYTES, 4_000, 512_000
        )
    if "frontier_low_ratio" in values:
        out["frontier_low_ratio"] = _clamp_float(
            values["frontier_low_ratio"], DEFAULT_FRONTIER_LOW_RATIO, 0.25, 0.85
        )
    if "frontier_window_ratio" in values:
        out["frontier_window_ratio"] = _clamp_float(
            values["frontier_window_ratio"], DEFAULT_FRONTIER_WINDOW_RATIO, 0.01, 0.50
        )
    if "node_max_bytes" in values:
        out["node_max_bytes"] = _clamp_int(
            values["node_max_bytes"], DEFAULT_NODE_MAX_BYTES, 160, 2_048
        )
    if "anchor_budget" in values:
        out["anchor_budget"] = _clamp_int(
            values["anchor_budget"], DEFAULT_ANCHOR_BUDGET, 2, 64
        )
    if "aux_summary" in values:
        out["aux_summary"] = _to_bool(values["aux_summary"], DEFAULT_AUX_SUMMARY)
    if "aux_context_bytes" in values:
        out["aux_context_bytes"] = _clamp_int(
            values["aux_context_bytes"], DEFAULT_AUX_CONTEXT_BYTES, 2_000, 128_000
        )
    if "tool_preview_chars" in values:
        out["tool_preview_chars"] = _clamp_int(
            values["tool_preview_chars"], DEFAULT_TOOL_PREVIEW_CHARS, 80, 4_000
        )
    if "archive_tag_length" in values:
        out["archive_tag_length"] = _parse_archive_tag_length(
            values["archive_tag_length"], DEFAULT_ARCHIVE_TAG_LENGTH
        )
    if "cold_prune_min_reclaim_bytes" in values:
        out["cold_prune_min_reclaim_bytes"] = _clamp_int(
            values["cold_prune_min_reclaim_bytes"], DEFAULT_COLD_PRUNE_MIN_RECLAIM_BYTES, 0, 512_000
        )
    return out
