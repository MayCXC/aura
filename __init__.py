"""Aura — Unified binary-tree memory and context engine plugin for Hermes Agent.

Dual-slot plugin implementing BOTH ``MemoryProvider`` (``memory.provider: aura``)
and ``ContextEngine`` (``context.engine: aura``) over a single profile-scoped
WAL SQLite store (``plugin_db("aura")``) and Hermes's public ``persistence.messages``
repository.

Slot isolation guard:
- ``plugins/memory/__init__.py`` loads ``register(ctx)`` with ``_ProviderCollector``,
  which forwards any other ``register_*`` call to ``PluginManager``. Therefore,
  when invoked under ``_ProviderCollector``, ``register()`` registers ONLY
  ``AuraMemoryProvider`` + the native ``aura_summary`` auxiliary task (never
  side-effecting ``register_context_engine``).
- ``plugins/context_engine/__init__.py`` loads ``register(ctx)`` with
  ``_EngineCollector`` (no ``register_memory_provider``); ``register()`` registers
  ONLY ``AuraContextEngine``.
- ``hermes plugins validate`` probes with ``RecordingContext`` (which exposes
  ``register_memory_provider``); registering ``AuraMemoryProvider`` reports Aura's
  3 declared tools (``aura_zoom``, ``aura_recall``, ``aura_reduce``) cleanly.
"""

from __future__ import annotations

from typing import Any

from .aux import capture_llm_facade, register_aux_task
from .engine import AuraContextEngine
from .provider import AuraMemoryProvider

__all__ = [
    "AuraContextEngine",
    "AuraMemoryProvider",
    "register",
    "register_context_engine",
    "register_memory_provider",
]


def _is_engine_collector(ctx: Any) -> bool:
    cls_name = type(ctx).__name__
    if cls_name == "_EngineCollector":
        return True
    # Context-engine host capture exposes register_context_engine without register_memory_provider
    has_ce = callable(getattr(ctx, "register_context_engine", None))
    has_mp = callable(getattr(ctx, "register_memory_provider", None))
    return has_ce and not has_mp


def _is_provider_collector(ctx: Any) -> bool:
    cls_name = type(ctx).__name__
    return cls_name in {"_ProviderCollector", "RecordingContext"}


def register_memory_provider(ctx: Any) -> None:
    """Memory-provider discovery entry point (``memory.provider: aura``)."""
    register_aux_task(ctx)
    llm_facade = capture_llm_facade(ctx)
    ctx.register_memory_provider(AuraMemoryProvider(llm_facade=llm_facade))


def register_context_engine(ctx: Any) -> None:
    """Context-engine discovery entry point (``context.engine: aura``)."""
    llm_facade = capture_llm_facade(ctx)
    ctx.register_context_engine(AuraContextEngine(llm_facade=llm_facade))


def register(ctx: Any) -> None:
    """Unified entry point invoked cleanly by Hermes's memory, context-engine, and validator loaders."""
    if _is_engine_collector(ctx):
        register_context_engine(ctx)
        return
    if _is_provider_collector(ctx):
        register_memory_provider(ctx)
        return
    # Full PluginContext (e.g. host/general loader): register both cleanly
    register_aux_task(ctx)
    llm_facade = capture_llm_facade(ctx)
    if callable(getattr(ctx, "register_memory_provider", None)):
        ctx.register_memory_provider(AuraMemoryProvider(llm_facade=llm_facade))
    if callable(getattr(ctx, "register_context_engine", None)):
        ctx.register_context_engine(AuraContextEngine(llm_facade=llm_facade))
