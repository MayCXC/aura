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

    # 6. Real Hermes ContextVar isolation (delegated child, detached fork, cron execution)
    from agent.delegation_context import delegated_child_context
    from agent.turn_facade import bind_detached_fork_origin
    from cron.execution_identity import enter_cron_execution, exit_cron_execution
    from aura.provider import AuraMemoryProvider
    from aura.store import is_non_primary_turn

    iso_home = tmp_path / "iso_home"
    iso_home.mkdir()
    assert is_non_primary_turn("primary") is False

    iso_eng = AuraContextEngine(hermes_home=iso_home)
    iso_eng.on_session_start("sess-live", hermes_home=str(iso_home))
    iso_mp = AuraMemoryProvider()
    iso_mp.initialize("sess-live", hermes_home=str(iso_home), resumed=False)

    sample = [{"role": "user", "content": "Ephemeral turn"}, {"role": "assistant", "content": "Ephemeral reply"}]

    with delegated_child_context():
        assert is_non_primary_turn("primary") is True
        iso_eng.on_turn_complete(sample)
        iso_mp.sync_turn("Ephemeral turn", "Ephemeral reply", session_id="sess-live", messages=sample)

    with bind_detached_fork_origin("background_review"):
        assert is_non_primary_turn("primary") is True
        iso_eng.on_turn_complete(sample)
        iso_mp.sync_turn("Ephemeral turn", "Ephemeral reply", session_id="sess-live", messages=sample)

    tok = enter_cron_execution({"id": "job-1", "name": "daily"}, "exec-1", {"source": "builtin"})
    try:
        assert is_non_primary_turn("primary") is True
        iso_eng.on_turn_complete(sample)
        iso_mp.sync_turn("Ephemeral turn", "Ephemeral reply", session_id="sess-live", messages=sample)
    finally:
        exit_cron_execution(tok)

    assert is_non_primary_turn("primary") is False
    iso_st = AuraStore(hermes_home=iso_home)
    assert iso_st.leaf_count == 0
    iso_st.close()
    iso_mp.shutdown()


def test_real_hermes_persistence_compaction_timeline_uid_and_branch_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end against real Hermes SQLite persistence (state.db):

    Verifies that AuraContextEngine.compress() output satisfies Hermes's real
    MessageRepository.compact() contract (_compressed_summary, _compaction_tail,
    _db_persisted strip, timestamp anchor, data_use, model_only bridges), leaves
    Hermes's read_session_timeline() clean, creates ZERO duplicate leaves across
    in-place compaction or /branch, refreshes mid-turn continuations in place,
    resolves exact hi_leaf via message_uid, inherits state on old_session_id,
    and resolves aura_zoom via resolve_active_row_id / AnchoredWindow.window.
    """
    try:
        from persistence_assembly import open_persistence, profile_scope
        from persistence.conversation.messages import ConversationRequest, NewMessage
        from persistence.conversation.sessions import NewSession
        from persistence.core.identity import SessionId
    except ImportError:
        pytest.skip("hermes-agent not on PYTHONPATH")

    from aura.engine import AuraContextEngine
    from aura.provider import AuraMemoryProvider
    from aura.store import AuraStore

    real_home = tmp_path / "real_state_home"
    real_home.mkdir()
    persistence = open_persistence(profile_scope(home=real_home))
    try:
        sid = SessionId("sess-real-1")
        persistence.sessions.create(NewSession(session_id=sid, source="cli", model="gemini-4-neon"))

        # Append 6 turns (including a synthetic notification user row that Hermes timeline filters out)
        raw_msgs = [
            {"role": "user", "content": "Turn 0: inspect src/alpha.py", "timestamp": 1700000001.0},
            {"role": "assistant", "content": "Inspected src/alpha.py", "timestamp": 1700000002.0},
            {"role": "user", "content": "[IMPORTANT: Background process completed]", "timestamp": 1700000002.5},
            {"role": "user", "content": "Turn 1: fix src/beta.py", "timestamp": 1700000003.0},
            {"role": "assistant", "content": "Fixed src/beta.py", "timestamp": 1700000004.0},
            {"role": "user", "content": "Turn 2: boop", "timestamp": 1700000005.0},
            {"role": "assistant", "content": "Boop 1 handled", "timestamp": 1700000006.0},
            {"role": "user", "content": "Turn 3: test src/gamma.py", "timestamp": 1700000007.0},
            {"role": "assistant", "content": "Tested src/gamma.py", "timestamp": 1700000008.0},
            {"role": "user", "content": "Turn 4: boop", "timestamp": 1700000009.0},
            {"role": "assistant", "content": "Boop 2 handled", "timestamp": 1700000010.0},
            {"role": "user", "content": "Turn 5: mid-turn start on src/delta.py", "timestamp": 1700000011.0},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/delta.py"}'}}],
                "timestamp": 1700000012.0,
            },
            {"role": "tool", "tool_call_id": "call_1", "tool_name": "read_file", "content": "delta body", "data_use": ["internal_only"], "timestamp": 1700000013.0},
        ]
        persistence.messages.append_batch(sid, [NewMessage.from_live(m) for m in raw_msgs])

        # Load real Hermes conversation dicts (with _db_persisted, message_uid, _row_id)
        live_msgs = [
            m.as_openai_message()
            for m in persistence.messages.read_conversation(sid, ConversationRequest(include_row_ids=True))
        ]
        assert all(m.get("_db_persisted") is True for m in live_msgs)
        assert all(isinstance(m.get("message_uid"), str) and m["message_uid"] for m in live_msgs)

        # Initialize Aura dual-slot on this session (S = 0)
        mp = AuraMemoryProvider()
        mp.initialize(str(sid), hermes_home=str(real_home), resumed=False)
        eng = AuraContextEngine(context_length=200_000, hermes_home=real_home)
        eng.protect_first_n = 0
        eng.protect_last_n = 4
        eng.bind_session_state(session_db=None, session_id=str(sid), persistence=persistence)
        eng.on_session_start(str(sid), hermes_home=str(real_home), context_length=200_000)

        # Ingest live turns via authoritative timeline + read_transcript(DISPLAY)
        eng.on_turn_complete(live_msgs, usage={"prompt_tokens": 1000, "completion_tokens": 100})
        st = AuraStore(hermes_home=real_home)
        # Exactly 6 human turns indexed (the [IMPORTANT: Background process ...] synthetic user row was excluded!)
        assert st.leaf_count == 6

        # Run AuraContextEngine.compress() on live Hermes dicts
        compacted = eng.compress(live_msgs, current_tokens=160_000)
        # Verify Hermes compaction contract on returned list:
        assert all("_db_persisted" not in m for m in compacted)
        summary_rows = [m for m in compacted if m.get("_compressed_summary") is True]
        assert len(summary_rows) == 1
        assert summary_rows[0]["timestamp"] <= 1700000013.0
        assert "leaves 0..3" in summary_rows[0]["content"]  # exact message_uid boundary before Turn 4 (leaf 4) & Turn 5 (leaf 5)
        assert summary_rows[0]["display_metadata"].get("model_only") is True
        tail_tagged = [m for m in compacted if m.get("_compaction_tail") is True]
        assert len(tail_tagged) == 4
        bridge_rows = [
            m
            for m in compacted
            if not m.get("_compressed_summary")
            and isinstance(m.get("display_metadata"), dict)
            and m["display_metadata"].get("model_only")
        ]
        for br in bridge_rows:
            assert br["role"] == "assistant"

        # Commit compacted list into REAL Hermes state.db via MessageRepository.compact()
        tail_count = sum(1 for m in compacted if m.pop("_compaction_tail", None))
        persistence.messages.compact(
            sid,
            [NewMessage.from_live(m) for m in compacted],
            carried_tail_count=tail_count,
        )

        # Hermes's OWN read_session_timeline AND chat UI display projection MUST NOT show compaction banners or bridges!
        from session_rules.turns import project_compaction_message_for_display

        tl_after = persistence.messages.read_session_timeline(sid, limit=100)
        previews = [e.preview for e in tl_after.entries]
        assert len(previews) == 6, f"Expected 6 real human prompts in timeline, got: {previews}"
        assert not any("CONTEXT COMPACTION" in p for p in previews)
        assert not any("Aura memory frontier loaded" in p for p in previews)

        resume = persistence.messages.read_resume_conversations(sid)
        model_dicts = [m.as_openai_message() for m in resume.model]
        display_dicts = [m.as_openai_message() for m in resume.display]
        ui_projected = [pm for m in display_dicts if (pm := project_compaction_message_for_display(m)) is not None]
        # Model replay keeps the compaction frontier; chat UI hides BOTH the banner and model_only bridges!
        assert any("AURA MEMORY FRONTIER" in str(m.get("content", "")) for m in model_dicts)
        assert not any("AURA MEMORY FRONTIER" in str(m.get("content", "")) for m in ui_projected)
        assert not any("Aura memory frontier loaded" in str(m.get("content", "")) for m in ui_projected)
        # /undo rewind plan targets real human Turn 5, never the compaction banner
        rewind_plan = persistence.messages.plan_user_turn_rewind(sid, -1)
        assert "Turn 5:" in str(rewind_plan.live_view.get("content", ""))

        # Re-running catch_up_session AFTER in-place compaction MUST create ZERO duplicate leaves!
        ingested_after_compact = st.catch_up_session(persistence, str(sid))
        assert ingested_after_compact == 0
        assert st.leaf_count == 6

        # Mid-turn continuation AFTER compaction: append final assistant reply to Turn 5
        persistence.messages.append_batch(
            sid,
            [NewMessage.from_live({"role": "assistant", "content": "Finished src/delta.py completely!", "timestamp": 1700000014.0})],
        )
        refreshed = st.catch_up_session(persistence, str(sid))
        assert refreshed == 1
        assert st.leaf_count == 6  # updated leaf 5 IN PLACE, ZERO duplicate leaf 6!
        leaf5 = st.get_node(0, 5)
        assert leaf5 is not None and "Finished src/delta.py completely!" in leaf5.digest

        # aura_zoom(0, 0) and aura_zoom(0, 4) after compaction both resolve raw rows from real persistence!
        z0 = st.zoom(0, 0, persistence=persistence)
        assert z0["ok"] is True and z0["mode"] == "preview" and "src/alpha.py" in z0["trajectory"]
        z4 = st.zoom(0, 4, persistence=persistence)
        assert z4["ok"] is True and z4["mode"] == "preview" and "Boop 2 handled" in z4["trajectory"]
        # Fetching a compaction-superseded pre-compaction msg_id via zoom(0, 4, msg_id=old_reply_id) follows resolve_active_row_id!
        leaf4 = st.get_node(0, 4)
        assert leaf4 is not None
        z4_msg = st.zoom(0, 4, persistence=persistence, msg_id=leaf4.hi_msg_id)
        assert z4_msg["ok"] is True and z4_msg["mode"] == "full" and "Boop 2 handled" in z4_msg["content"]

        # /branch copy: child session gets copied rows with parent's message_uids + 1 genuinely new turn
        child_sid = SessionId("sess-real-branch")
        persistence.sessions.create(
            NewSession(session_id=child_sid, source="cli", model="gemini-4-neon", parent_session_id=sid)
        )
        parent_live = [
            m.as_openai_message()
            for m in persistence.messages.read_conversation(sid, ConversationRequest(include_row_ids=False))
        ]
        # Strip _db_persisted / _row_id just like branch copy while preserving message_uid
        branch_rows = [{k: v for k, v in m.items() if k not in {"_db_persisted", "_row_id", "_db_row_snapshot"}} for m in parent_live]
        branch_rows.extend([
            {"role": "user", "content": "Turn 6 on branch: verify src/epsilon.py", "timestamp": 1700000020.0},
            {"role": "assistant", "content": "Verified src/epsilon.py on branch", "timestamp": 1700000021.0},
        ])
        persistence.messages.append_batch(child_sid, [NewMessage.from_live(m) for m in branch_rows])

        # Single-slot engine.on_session_start with Hermes's old_session_id kwarg inherits parent start_leaf
        eng_rot = AuraContextEngine(context_length=200_000, hermes_home=real_home)
        eng_rot.on_session_start(str(child_sid), boundary_reason="compression", old_session_id=str(sid), hermes_home=str(real_home))
        assert st.get_session_start_leaf(str(child_sid)) == st.get_session_start_leaf(str(sid))

        # Catching up child_sid MUST ingest ONLY the 1 new turn (zero duplicates of copied parent turns!)
        branch_ingested = st.catch_up_session(persistence, str(child_sid))
        assert branch_ingested == 1
        assert st.leaf_count == 7
        leaf6 = st.get_node(0, 6)
        assert leaf6 is not None and "src/epsilon.py" in leaf6.digest

        st.close()
        mp.shutdown()
    finally:
        persistence.close()
