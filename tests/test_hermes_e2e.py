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
    assert mp_tools == ["aura_zoom", "aura_recall", "aura_reduce"]
    assert ce_tools == ["aura_zoom", "aura_recall", "aura_reduce"]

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


def test_real_hermes_dashboard_config_and_memory_manager_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise Aura through Hermes's REAL dashboard router and MemoryManager (zero mocked host shapes)."""
    try:
        from agent.memory_manager import MemoryManager
        from agent.plugin_llm import PluginLlmCompleteResult
        from hermes_cli.web_routers.memory_providers import _declared_provider_payload, _write_provider_own
        from plugins.memory import load_memory_provider
        from plugins.memory.config_schema import get_provider_config_schema
    except ImportError:
        pytest.skip("hermes-agent not on PYTHONPATH")

    home = tmp_path / "hermes_home"
    plugins_dir = home / "plugins"
    plugins_dir.mkdir(parents=True)
    plugin_root = Path(__file__).resolve().parent.parent
    os.symlink(plugin_root, plugins_dir / "aura")
    (home / "config.yaml").write_text(
        "memory:\n  provider: aura\ncontext:\n  engine: aura\ncompression:\n  threshold: 0.8\n  protect_first_n: 0\n  protect_last_n: 20\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))

    # 1. Real Hermes Web Dashboard STORAGE_PROVIDER contract round-trip
    schema = get_provider_config_schema("aura")
    assert schema is not None
    initial = {f["key"]: f for f in _declared_provider_payload(schema)["fields"]}
    assert initial["aux_summary"]["value"] == "false"

    _write_provider_own(schema, {"aux_summary": "true", "frontier_high_bytes": "40000"})
    after_save = {f["key"]: f for f in _declared_provider_payload(schema)["fields"]}
    assert after_save["aux_summary"]["value"] == "true"
    assert after_save["aux_summary"]["is_set"] is True
    assert after_save["frontier_high_bytes"]["value"] == "40000"

    # Empty submission clears override back to config.yaml/default
    _write_provider_own(schema, {"aux_summary": ""})
    after_clear = {f["key"]: f for f in _declared_provider_payload(schema)["fields"]}
    assert after_clear["aux_summary"]["value"] == "false"

    # 2. Real Hermes MemoryManager driving initialize_all, on_pre_compress(v2), tool dispatch, sync, shutdown
    mp = load_memory_provider("aura")
    assert mp is not None
    mgr = MemoryManager()
    mgr.add_provider(mp)
    mgr.initialize_all("sess-mgr", hermes_home=str(home))
    assert mgr.supports_pre_compress_checkpoint(2) is True
    cp = mgr.on_pre_compress(
        [
            {"role": "user", "content": "Investigate PR #420"},
            {"role": "assistant", "content": "Checked PR #420."},
        ],
        require_checkpoint=True,
        checkpoint_api_version=2,
    )
    assert "aura_checkpoint:" in cp
    mgr.shutdown_all()

    # 3. Verify extract.py error classifier & synthetic notice filtering against real Hermes JSON shapes
    from aura.extract import merge_nodes, project_turn
    from aura.aux import _extract_response_text

    res = PluginLlmCompleteResult(text="Merged summary line", provider="gemini", model="gemini-4-carbon", agent_id="default")
    assert _extract_response_text(res) == "Merged summary line"

    ok_turn = project_turn(
        "sess-err",
        [
            {"id": 1, "role": "user", "content": "Run status check", "timestamp": 1000.0},
            {"id": 2, "role": "tool", "tool_name": "terminal", "content": '{"output": "", "exit_code": 0, "error": null}', "timestamp": 1001.0},
        ],
    )
    assert ok_turn.anchor_index["errors"] == []

    err_turn = project_turn(
        "sess-err",
        [
            {"id": 3, "role": "user", "content": "Run broken check", "timestamp": 1002.0},
            {"id": 4, "role": "tool", "tool_name": "terminal", "content": '{"output": "", "exit_code": 1, "error": "boom"}', "timestamp": 1003.0},
        ],
    )
    assert len(err_turn.anchor_index["errors"]) == 1

    synth_turn = project_turn(
        "sess-err",
        [
            {"id": 5, "role": "user", "content": "[IMPORTANT: Background process proc_1 completed normally]", "timestamp": 1004.0},
        ],
    )
    merged_text, _ = merge_nodes(ok_turn.digest, ok_turn.anchor_index, synth_turn.digest, synth_turn.anchor_index)
    assert "[IMPORTANT:" not in merged_text
    assert "Run status check" in merged_text

    # 4. In-place upsert on growing mid-turn (same session_id, lo_msg_id) produces 1 leaf, not duplicates;
    #    detached review turns (empty session_id) never pollute the tree; bottom-up readiness waits for L1 before L2
    from aura.store import AuraStore
    from aura.config import AuraConfig
    from aura.engine import AuraContextEngine

    st = AuraStore(db_path=tmp_path / "upsert.db", config=AuraConfig(frontier_high_bytes=4000, node_max_bytes=400))
    st.ingest_turn("s1", [{"id": 10, "role": "user", "content": "Grow turn", "timestamp": 100.0}])
    st.ingest_turn(
        "s1",
        [
            {"id": 10, "role": "user", "content": "Grow turn", "timestamp": 100.0},
            {"id": 11, "role": "assistant", "content": "Finished grow turn", "timestamp": 101.0},
        ],
    )
    assert st.leaf_count == 1
    assert "Finished grow turn" in (st.get_node(0, 0).digest or "")

    # Detached engine (no session_id) skips background skill-review prompts
    eng = AuraContextEngine(db_path=tmp_path / "upsert.db")
    eng.on_turn_complete([{"role": "user", "content": "Review the conversation above and update the skill library."}])
    assert st.leaf_count == 1

    # Add 23 more turns (~8KB > 4000B high -> folds to <=2000B with L2+ roots) -> bottom-up MUST yield L1 first, NOT L2!
    for i in range(1, 24):
        st.ingest_turn(
            "s1",
            [
                {"id": 20 + 2 * i, "role": "user", "content": f"Turn {i} " + ("alpha beta gamma delta " * 10), "timestamp": 200.0 + i},
                {"id": 21 + 2 * i, "role": "assistant", "content": f"Reply {i} " + ("epsilon zeta eta theta " * 10), "timestamp": 200.5 + i},
            ],
        )
    st.fold_frontier()
    assert any(lvl >= 2 for lvl, _ in st.get_frontier_parts())
    ready_before = [(n.level, n.idx) for n in st.list_ready_reductions_bottom_up(limit=16)]
    assert ready_before and all(lvl == 1 for lvl, _ in ready_before)
    for lvl, idx in ready_before:
        st.apply_reduction(lvl, idx, f"Summary L{lvl}:{idx}", source="aux")
    ready_after = [(n.level, n.idx) for n in st.list_ready_reductions_bottom_up(limit=16)]
    assert any(lvl == 2 for lvl, _ in ready_after)
    st.close()

    # 5. Native plugin.yaml parses through Hermes's real parse_manifest_file with ZERO warnings
    import logging
    from hermes_cli.plugins_manifest import parse_manifest_file

    warn_records: list[str] = []

    class _WarnCapture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.WARNING:
                warn_records.append(record.getMessage())

    root_log = logging.getLogger()
    cap = _WarnCapture()
    root_log.addHandler(cap)
    try:
        manifest = parse_manifest_file(plugin_root / "plugin.yaml", plugin_root, "user", "")
        assert manifest is not None
        assert manifest.provides_tools == ["aura_zoom", "aura_recall", "aura_reduce"]
        assert "aura.aux_summary" in manifest.config_keys
        assert warn_records == [], f"Unexpected manifest warnings: {warn_records}"
    finally:
        root_log.removeHandler(cap)
