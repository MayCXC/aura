"""Real Hermes loader integration tests for Aura (isolated temp HERMES_HOME)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest


def test_real_hermes_dual_slot_loaders_and_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Load Aura through Hermes's real MemoryProvider and ContextEngine loaders in an isolated HERMES_HOME."""
    try:
        from agent.context_engine import ContextEngine
        from agent.memory_provider import MemoryProvider
        from plugins.context_engine import discover_context_engines, load_context_engine
        from plugins.memory import discover_memory_providers, load_memory_provider
    except ImportError:
        pytest.skip("hermes-agent not on PYTHONPATH")

    home = tmp_path / "hermes_home"
    plugins_dir = home / "plugins"
    plugins_dir.mkdir(parents=True)
    plugin_root = Path(__file__).resolve().parent.parent
    os.symlink(plugin_root, plugins_dir / "aura")
    (home / "config.yaml").write_text(
        "memory:\n  provider: aura\ncontext:\n  engine: aura\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("HERMES_HOME", str(home))

    # Discovery finds Aura in BOTH provider categories cleanly
    mp_names = {name for name, _desc, _avail in discover_memory_providers()}
    ce_names = {name for name, _desc, _avail in discover_context_engines()}
    assert "aura" in mp_names
    assert "aura" in ce_names

    # Both real loaders instantiate the exact ABC subclasses cleanly
    mp = load_memory_provider("aura")
    ce = load_context_engine("aura")
    assert isinstance(mp, MemoryProvider)
    assert isinstance(ce, ContextEngine)
    assert mp.name == "aura"
    assert ce.name == "aura"

    # Tool schemas match cleanly across both slots (core agent_init deduplicates identical names)
    mp_tools = [s["name"] for s in mp.get_tool_schemas()]
    ce_tools = [s["name"] for s in ce.get_tool_schemas()]
    assert mp_tools == ["aura_zoom", "aura_recall", "aura_nap"]
    assert ce_tools == ["aura_zoom", "aura_recall", "aura_nap"]

    # Initialize both against isolated home, ingest via on_turn_complete, verify cross-session continuity
    mp.initialize("session-a", hermes_home=str(home))
    ce.on_session_start("session-a", hermes_home=str(home), context_length=1_048_576)
    ce.on_turn_complete([
        {"role": "user", "content": "Verify kayaking trip notes and PR #999"},
        {"role": "assistant", "content": "Saved kayaking notes for PR #999."},
    ])
    ce.on_session_end("session-a")
    mp.shutdown()

    # Fresh session-b sees session-a automatically in static system_prompt_block()!
    mp2 = load_memory_provider("aura")
    assert mp2 is not None
    mp2.initialize("session-b", hermes_home=str(home))
    spb = mp2.system_prompt_block()
    assert "PR #999" in spb
    rec = json.loads(mp2.handle_tool_call("aura_recall", {"query": "kayaks"}))
    assert rec["ok"] is True and rec["count"] >= 1

    # Verify ZERO files outside plugin-data/aura/data.db
    data_dir = home / "plugin-data" / "aura"
    non_wal = sorted(p.name for p in data_dir.iterdir() if not p.name.endswith(("-wal", "-shm")))
    assert non_wal == ["data.db"]
    mp2.shutdown()
