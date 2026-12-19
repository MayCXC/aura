"""Declarative config schema for Aura's Hermes Dashboard / Memory Settings panel.

Loaded BY PATH by Hermes (``plugins/memory/config_schema.py``) without importing
``aura/__init__.py`` so discovering the settings UI never pulls runtime state.
Uses ``STORAGE_PROVIDER`` so edits persist directly inside Aura's SQLite store
(zero extra JSON config files on disk).
"""

from __future__ import annotations

try:  # pragma: no cover - host branch
    from plugins.memory.config_schema import (
        KIND_BOOL,
        KIND_NUMBER,
        STORAGE_PROVIDER,
        ProviderConfigSchema,
        ProviderField,
    )
except Exception:  # pragma: no cover - standalone test shim
    KIND_BOOL = "bool"
    KIND_NUMBER = "number"
    STORAGE_PROVIDER = "provider"

    class ProviderField:  # type: ignore[no-redef]
        __slots__ = ("key", "label", "kind", "default", "description", "inline", "group", "info")

        def __init__(
            self,
            *,
            key: str,
            label: str,
            kind: str = KIND_NUMBER,
            default: str = "",
            description: str = "",
            inline: bool = False,
            group: str = "",
            info: str = "",
        ) -> None:
            self.key = key
            self.label = label
            self.kind = kind
            self.default = default
            self.description = description
            self.inline = inline
            self.group = group
            self.info = info

    class ProviderConfigSchema:  # type: ignore[no-redef]
        __slots__ = ("name", "label", "storage", "docs_url", "fields")

        def __init__(
            self,
            *,
            name: str,
            label: str,
            storage: str = STORAGE_PROVIDER,
            docs_url: str = "",
            fields: tuple = (),
        ) -> None:
            self.name = name
            self.label = label
            self.storage = storage
            self.docs_url = docs_url
            self.fields = fields


CONFIG_SCHEMA = ProviderConfigSchema(
    name="aura",
    label="Aura Memory Tree",
    storage=STORAGE_PROVIDER,
    docs_url="",
    fields=(
        ProviderField(
            key="aux_summary",
            label="Background Auxiliary Summaries",
            kind=KIND_BOOL,
            default="false",
            inline=True,
            group="Summarization",
            description=(
                "When enabled, folded binary-tree pairs are reduced in the background "
                "using Hermes's auxiliary.aura_summary task; otherwise the main model uses aura_reduce."
            ),
        ),
        ProviderField(
            key="frontier_high_bytes",
            label="Frontier Ceiling (bytes)",
            kind=KIND_NUMBER,
            default="32000",
            inline=True,
            group="Budgets",
            description="Upper byte ceiling (~8K tokens) before most-due sibling pairs fold in the frontier.",
        ),
        ProviderField(
            key="frontier_low_ratio",
            label="Frontier Fold Ratio",
            kind=KIND_NUMBER,
            default="0.5",
            inline=False,
            group="Budgets",
            description="Fraction of frontier ceiling folded down to when over budget (default 0.5).",
        ),
        ProviderField(
            key="frontier_window_ratio",
            label="Max Context Window Share",
            kind=KIND_NUMBER,
            default="0.06",
            inline=False,
            group="Budgets",
            description="Upper share of the model context window allocated to the frontier ceiling (default 0.06).",
        ),
        ProviderField(
            key="node_max_bytes",
            label="Max Node Bytes",
            kind=KIND_NUMBER,
            default="512",
            inline=False,
            group="Budgets",
            description="Maximum UTF-8 bytes per tree node line (variable-length up to cap).",
        ),
        ProviderField(
            key="anchor_budget",
            label="Anchors Per Node",
            kind=KIND_NUMBER,
            default="12",
            inline=False,
            group="Indexing",
            description="Maximum exact deterministic identifiers (PRs, SHAs, paths, symbols, errors) kept per node.",
        ),
        ProviderField(
            key="aux_context_bytes",
            label="Aux Context Budget (bytes)",
            kind=KIND_NUMBER,
            default="16000",
            inline=False,
            group="Summarization",
            description="Maximum surrounding frontier bytes sent to background aux_summary merges.",
        ),
        ProviderField(
            key="tool_preview_chars",
            label="Tool Preview Width (chars)",
            kind=KIND_NUMBER,
            default="300",
            inline=False,
            group="Indexing",
            description="Bounded tool-result preview width returned by aura_zoom(0, i) before full msg_id drill-down.",
        ),
        ProviderField(
            key="archive_tag_length",
            label="Archive Tag Length (emoji)",
            kind=KIND_NUMBER,
            default="6",
            inline=False,
            group="Boundaries",
            description="Orthogonal emoji count inside <K>...</K> archive boundaries (3-10; 0 disables tags for pure SSMs).",
        ),
        ProviderField(
            key="cold_prune_min_reclaim_bytes",
            label="Cold-Prune Min Reclaim (bytes)",
            kind=KIND_NUMBER,
            default="512",
            inline=False,
            group="Budgets",
            description="Minimum byte savings required before cold-cache tool indirection commits a state.db rewrite (0 = any shrink).",
        ),
    ),
)
