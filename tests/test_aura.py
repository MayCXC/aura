"""End-to-end behavior and Hermes contract tests for Aura."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import aura
from aura.aux import AuxSummarizer, capture_llm_facade
from aura.cli import main as cli_main
from aura.config import AuraConfig, EDITABLE_KEYS
from aura.engine import AuraContextEngine
from aura.extract import clean_text
from aura.provider import AuraMemoryProvider
from aura.store import AuraStore


# ---------------------------------------------------------------------------
# Minimal fakes mirroring Hermes's public persistence.conversation protocols
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FakeRow:
    id: int
    session_id: str
    role: str
    content: Any
    timestamp: float = 1_700_000_000.0
    tool_calls: Any = None
    tool_name: Optional[str] = None


@dataclass(frozen=True)
class FakeTimelineEntry:
    row_id: int
    preview: str
    timestamp: float


@dataclass(frozen=True)
class FakeTimeline:
    entries: tuple[FakeTimelineEntry, ...]


@dataclass(frozen=True)
class FakePromptPage:
    rows: tuple[FakeRow, ...]


@dataclass(frozen=True)
class FakeSessionEntry:
    session_id: str
    source: str
    started_at: float


class FakeMessagesRepo:
    def __init__(self) -> None:
        self._turns: dict[str, list[list[FakeRow]]] = {}
        self._by_id: dict[tuple[str, int], FakeRow] = {}

    def add_turn(self, session_id: str, rows: list[FakeRow]) -> None:
        self._turns.setdefault(session_id, []).append(rows)
        for r in rows:
            self._by_id[(session_id, r.id)] = r

    def read_session_timeline(self, session_id: str, *, limit: int = 500, after_row_id: int = 0) -> FakeTimeline:
        out: list[FakeTimelineEntry] = []
        for turn in self._turns.get(session_id, []):
            first = turn[0]
            if first.id > after_row_id:
                out.append(FakeTimelineEntry(row_id=first.id, preview=str(first.content)[:80], timestamp=first.timestamp))
        return FakeTimeline(entries=tuple(out[:limit]))

    def read_prompt_page(
        self,
        session_id: str,
        row_id: int,
        *,
        limit: int = 120,
        tool_preview_chars: Optional[int] = None,
    ) -> Optional[FakePromptPage]:
        for turn in self._turns.get(session_id, []):
            if turn and turn[0].id == row_id:
                rows = []
                for r in turn[:limit]:
                    if tool_preview_chars is not None and r.role == "tool" and isinstance(r.content, str) and len(r.content) > tool_preview_chars:
                        rows.append(FakeRow(
                            id=r.id,
                            session_id=r.session_id,
                            role=r.role,
                            content=r.content[:tool_preview_chars],
                            timestamp=r.timestamp,
                            tool_calls=r.tool_calls,
                            tool_name=r.tool_name,
                        ))
                    else:
                        rows.append(r)
                return FakePromptPage(rows=tuple(rows))
        return None

    def read_display_message(self, session_id: str, message_id: int, *, include_lineage: bool = True) -> Optional[FakeRow]:
        return self._by_id.get((session_id, int(message_id)))


class FakeSessionsRepo:
    def __init__(self, entries: list[FakeSessionEntry]) -> None:
        self._entries = entries

    def search_sessions(self, *, window: Any = None, **kwargs: Any) -> tuple[FakeSessionEntry, ...]:
        return tuple(self._entries)


class FakePersistence:
    def __init__(self, sessions: list[FakeSessionEntry], messages: FakeMessagesRepo) -> None:
        self.sessions = FakeSessionsRepo(sessions)
        self.messages = messages

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 1. Extraction, hygiene, and binary-tree frontier folding
# ---------------------------------------------------------------------------


def test_clean_text_strips_harness_wrappers_and_base64() -> None:
    raw = (
        "Fix PR #168789 in /Volumes/muse/work/aura/store.py\n"
        "<memory-context>stale injected context</memory-context>\n"
        "<think>private chain of thought</think>\n"
        "\x1b[31mValueError\x1b[0m data:image/png;base64," + ("A" * 120)
    )
    cleaned = clean_text(raw)
    assert "Fix PR #168789" in cleaned
    assert "stale injected context" not in cleaned
    assert "private chain of thought" not in cleaned
    assert "\x1b[" not in cleaned
    assert "[inline-media]" in cleaned


def test_binary_tree_folding_and_file_anchor_propagation(tmp_path: Path) -> None:
    cfg = AuraConfig(frontier_high_bytes=4_000, frontier_low_ratio=0.5, node_max_bytes=512, anchor_budget=12)
    store = AuraStore(db_path=tmp_path / "aura.db", config=cfg)
    try:
        # Ingest 32 turns with distinct PRs, files, and pruned spill paths
        for i in range(32):
            rows = [
                FakeRow(
                    id=i * 3 + 1,
                    session_id="sess-1",
                    role="user",
                    content=f"Turn {i}: update module_{i}.py for PR #{100 + i} and check kayaking routes",
                    timestamp=1_700_000_000.0 + i * 60,
                ),
                FakeRow(
                    id=i * 3 + 2,
                    session_id="sess-1",
                    role="assistant",
                    content=f"Patched module_{i}.py (commit a1b2c{i:02x}f).",
                    timestamp=1_700_000_010.0 + i * 60,
                    tool_calls=[{
                        "function": {
                            "name": "patch",
                            "arguments": json.dumps({"path": f"/repo/src/module_{i}.py"}),
                        }
                    }],
                ),
                FakeRow(
                    id=i * 3 + 3,
                    session_id="sess-1",
                    role="tool",
                    content=f"ok — full result: ~/.hermes/cache/pruned/turn_{i}.json",
                    timestamp=1_700_000_020.0 + i * 60,
                    tool_name="patch",
                ),
            ]
            store.ingest_turn("sess-1", rows)

        folded = store.fold_frontier()
        assert folded, "Expected frontier over 4KB to fold oldest sibling pairs"

        # Frontier invariant: covers [0 .. 31] with zero gaps and zero overlaps
        parts = store.get_frontier_parts()
        covered: list[int] = []
        for lvl, idx in parts:
            node = store.get_node(lvl, idx)
            assert node is not None
            covered.extend(range(node.lo_leaf, node.hi_leaf + 1))
        assert covered == list(range(32))

        # High-level merged node preserves files, spill refs, and anchors deterministically
        high_nodes = [store.get_node(lvl, i) for lvl, i in parts if lvl >= 1]
        assert high_nodes
        top = high_nodes[0]
        assert top is not None
        assert top.vcc_index["files"]
        assert top.vcc_index["spills"]
        assert top.vcc_index["anchors"]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Porter FTS5, role-tagged retrieval, subtree scoping, and progressive zoom
# ---------------------------------------------------------------------------


def test_porter_fts_role_filter_subtree_scope_and_zoom(tmp_path: Path) -> None:
    store = AuraStore(db_path=tmp_path / "aura.db", config=AuraConfig(tool_preview_chars=80))
    msgs = FakeMessagesRepo()
    pers = FakePersistence([FakeSessionEntry("s1", "local", 1_700_000_000.0)], msgs)
    try:
        huge_stdout = "START_BIG_OUTPUT " + ("Z" * 5000) + " SECRET_NEEDLE_LINE_999"
        t0 = [
            FakeRow(id=1, session_id="s1", role="user", content="Compare kayaks for river expedition", timestamp=1_700_000_000.0),
            FakeRow(
                id=2,
                session_id="s1",
                role="assistant",
                content="Checked inventory.",
                timestamp=1_700_000_005.0,
                tool_calls=[{"function": {"name": "terminal", "arguments": json.dumps({"command": "pytest tests/river.py"})}}],
            ),
            FakeRow(id=3, session_id="s1", role="tool", content=huge_stdout, timestamp=1_700_000_010.0, tool_name="terminal"),
        ]
        t1 = [
            FakeRow(id=4, session_id="s1", role="user", content="Deploy compiler patch for Lean kernel", timestamp=1_700_000_100.0),
            FakeRow(id=5, session_id="s1", role="assistant", content="Lean kernel passed.", timestamp=1_700_000_110.0),
        ]
        t2 = [
            FakeRow(id=6, session_id="s1", role="user", content="Inspect kayaking paddles", timestamp=1_700_000_200.0),
            FakeRow(id=7, session_id="s1", role="assistant", content="Selected carbon paddle.", timestamp=1_700_000_210.0),
        ]
        t3 = [
            FakeRow(id=8, session_id="s1", role="user", content="Review final PR #42", timestamp=1_700_000_300.0),
            FakeRow(id=9, session_id="s1", role="assistant", content="PR #42 merged.", timestamp=1_700_000_310.0),
        ]
        for turn in (t0, t1, t2, t3):
            msgs.add_turn("s1", turn)

        rep = store.replay_from_persistence(pers)
        assert rep["ok"] is True
        assert rep["turns_ingested"] == 4
        # Second replay is idempotent (0 new turns)
        rep2 = store.replay_from_persistence(pers)
        assert rep2["turns_ingested"] == 0

        # Porter stemming: "kayaking" matches "kayaks" in turn 0 AND "kayaking" in turn 2
        res = store.recall("kayaking", mode="fts")
        assert res["ok"] is True
        leaf_ids = {h["leaf_idx"] for h in res["hits"] if h["kind"] == "segment"}
        assert {0, 2}.issubset(leaf_ids)

        # Subtree scope: L1:0 covers ONLY leaves 0..1 -> excludes leaf 2
        scoped = store.recall("kayaking", mode="fts", level=1, idx=0)
        scoped_leaves = {h["leaf_idx"] for h in scoped["hits"] if h["kind"] == "segment"}
        assert scoped_leaves == {0}

        # Role filter (VCC V_adapt): "pytest" only appears in tool_call, not user
        tc_hits = store.recall("pytest", mode="fts", role="tool_call")
        user_hits = store.recall("pytest", mode="fts", role="user")
        assert tc_hits["count"] >= 1 and tc_hits["hits"][0]["role"] == "tool_call"
        assert user_hits["count"] == 0

        # Regex mode works + invalid regex fails cleanly
        rx_ok = store.recall(r"PR\s+#42", mode="regex")
        assert rx_ok["ok"] is True and rx_ok["count"] >= 1
        rx_bad = store.recall("[unclosed", mode="regex")
        assert rx_bad["ok"] is False

        # Progressive-disclosure zoom:
        # L1:0 -> two children L0:0 and L0:1
        z_branch = store.zoom(1, 0, persistence=pers)
        assert z_branch["ok"] is True and z_branch["mode"] == "children"
        assert [(c["level"], c["idx"]) for c in z_branch["children"]] == [(0, 0), (0, 1)]

        # L0:0 default -> V_ui bounded (does NOT dump 5000-char stdout)
        z_ui = store.zoom(0, 0, persistence=pers)
        assert z_ui["ok"] is True and z_ui["mode"] == "v_ui"
        assert "SECRET_NEEDLE_LINE_999" not in z_ui["trajectory"]
        assert "[#3 tool_result:terminal]" in z_ui["trajectory"]

        # L0:0 with msg_id=3 -> V_full exact verbatim raw message
        z_full = store.zoom(0, 0, persistence=pers, msg_id=3)
        assert z_full["ok"] is True and z_full["mode"] == "v_full"
        assert "SECRET_NEEDLE_LINE_999" in z_full["content"]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Nap precedence (main > aux > det) & Three-Level Convergence Escalation
# ---------------------------------------------------------------------------


class _FakeLlm:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, **kwargs: Any) -> dict[str, str]:
        self.calls.append(kwargs)
        text = self._responses.pop(0) if self._responses else ""
        return {"text": text}


def test_nap_precedence_and_three_level_escalation(tmp_path: Path) -> None:
    store = AuraStore(db_path=tmp_path / "aura.db", config=AuraConfig(node_max_bytes=200, aux_summary=True))
    try:
        for i in range(2):
            store.ingest_turn("s1", [FakeRow(id=i + 1, session_id="s1", role="user", content=f"Task {i} on src/app.py")])
        parent = store.ensure_parent_node(1, 0, mark_nap_due=True)
        assert parent is not None and parent.nap_due is True

        # Level 1 oversized (>200B) -> Level 2 stricter retry succeeds
        llm = _FakeLlm(["X" * 260, "Completed Tasks 0 and 1 cleanly."])
        aux = AuxSummarizer(llm_facade=llm)
        assert aux.summarize_node_sync(store, parent) is True
        assert len(llm.calls) == 2
        updated = store.get_node(1, 0)
        assert updated is not None
        assert updated.nap_source == "aux"
        assert updated.nap_summary == "Completed Tasks 0 and 1 cleanly."
        assert updated.vcc_index["anchors"]  # immutable deterministic index preserved!

        # Main-model aura_nap overrides aux
        r_main = store.apply_nap(1, 0, "Main model curated summary for Tasks 0-1.", source="main")
        assert r_main["ok"] is True
        assert store.get_node(1, 0).nap_source == "main"  # type: ignore[union-attr]

        # Aux NEVER overwrites main
        r_aux_blocked = store.apply_nap(1, 0, "Stale aux text", source="aux")
        assert r_aux_blocked["ok"] is False and r_aux_blocked.get("skipped") is True
        assert store.get_node(1, 0).nap_summary == "Main model curated summary for Tasks 0-1."  # type: ignore[union-attr]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Disjoint [0..S) / [S..C) / [C..now], role alternation, clone, v2 checkpoint
# ---------------------------------------------------------------------------


def test_disjoint_system_prompt_and_compress_role_alternation(tmp_path: Path) -> None:
    home = tmp_path / "hermes_home"
    home.mkdir()

    # Seed historical turns 0..3 prior to session-2
    seed_store = AuraStore(hermes_home=home)
    for i in range(4):
        seed_store.ingest_turn("sess-1", [FakeRow(id=i + 1, session_id="sess-1", role="user", content=f"Old history turn {i}")])
    seed_store.close()

    # Start session-2 via AuraMemoryProvider -> snapshots [0..3] ONCE
    provider = AuraMemoryProvider()
    provider.initialize("sess-2", hermes_home=str(home))
    sys_block_before = provider.system_prompt_block()
    assert "Old history turn 0" in sys_block_before
    assert "Old history turn 3" in sys_block_before

    # Run ContextEngine on session-2 with new turns 4..11 and compress!
    engine = AuraContextEngine(context_length=200_000, hermes_home=home)
    engine.on_session_start("sess-2", hermes_home=str(home), context_length=200_000)

    # Verify clone_for_agent isolates budget mutations
    child = engine.clone_for_agent()
    child.update_model("small-model", context_length=32_000)
    assert engine.context_length == 200_000
    assert child.context_length == 32_000

    # Build a multi-turn OpenAI conversation for session-2
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "You are Hera."}]
    for k in range(8):
        msgs.append({"role": "user", "content": f"Session2 task {k} touching /repo/mod_{k}.py"})
        msgs.append({"role": "assistant", "content": f"Done task {k}."})

    # Pre-compress v2 checkpoint runs first
    cp = provider.on_pre_compress(msgs, require_checkpoint=True)
    assert "aura_checkpoint:" in cp

    # system_prompt_block MUST remain byte-identical mid-session (prompt-cache invariant!)
    assert provider.system_prompt_block() == sys_block_before

    # ContextEngine.compress emits ONLY disjoint [S..C) (never duplicates Old history turns 0..3!)
    compacted = engine.compress(msgs, memory_context=cp)
    assert engine.compression_count == 1
    assert compacted[0]["role"] == "system"
    summary_text = compacted[1]["content"]
    assert "Session2 task 0" in summary_text
    assert "Old history turn 0" not in summary_text

    # Strict role alternation check across all non-system messages
    non_sys = [m["role"] for m in compacted if m["role"] != "system"]
    for a, b in zip(non_sys, non_sys[1:]):
        assert not (a == b and a in {"user", "assistant"}), f"Consecutive {a} roles: {non_sys}"

    # read_memory_notes bridge works + STORAGE_PROVIDER config round-trip matches Hermes's
    # {"values": ..., "placeholders": ...} contract and writes NO files outside data.db
    notes = provider.read_memory_notes()
    assert "Aura Memory Tree Frontier" in notes
    provider.write_config_fields({"frontier_high_bytes": "48000", "aux_summary": "true"}, str(home))
    fields = provider.read_config_fields(str(home))
    assert isinstance(fields, dict) and set(fields.keys()) == {"values", "placeholders"}
    assert fields["values"]["frontier_high_bytes"] == 48000
    assert fields["values"]["aux_summary"] is True

    # Clearing a field with None reverts it cleanly to config/default
    provider.write_config_fields({"aux_summary": None}, str(home))
    fields_after_clear = provider.read_config_fields(str(home))
    assert fields_after_clear["values"]["aux_summary"] is False

    # Re-enable with native bool (exact type sent by Hermes Dashboard _write_provider_own)
    provider.write_config_fields({"aux_summary": True}, str(home))
    assert provider.read_config_fields(str(home))["values"]["aux_summary"] is True

    data_files = sorted(p.name for p in (home / "plugin-data" / "aura").iterdir() if not p.name.endswith(("-wal", "-shm")))
    assert data_files == ["data.db"]

    provider.shutdown()
    engine.on_session_end("sess-2")


# ---------------------------------------------------------------------------
# 5. Hermes real loader isolation, config_schema path load, CLI & fall-forward llm
# ---------------------------------------------------------------------------


def test_dual_slot_registration_and_config_schema_by_path(tmp_path: Path) -> None:
    # Verify _ProviderCollector does NOT receive register_context_engine side effect!
    class _ProviderCollector:
        name = "aura"

        def __init__(self) -> None:
            self.provider = None
            self.engine_called = False
            self.aux_tasks: list[str] = []

        def register_memory_provider(self, p: Any) -> None:
            self.provider = p

        def register_context_engine(self, e: Any) -> None:
            self.engine_called = True

        def register_auxiliary_task(self, name: str, **kw: Any) -> None:
            self.aux_tasks.append(name)

        def _plugin_context(self) -> Any:
            return type("FakeCtx", (), {"plugin_id": "aura", "llm": object()})()

    pc = _ProviderCollector()
    aura.register(pc)
    assert isinstance(pc.provider, AuraMemoryProvider)
    assert pc.engine_called is False
    assert pc.aux_tasks == ["aura_summary"]
    assert capture_llm_facade(pc) is not None

    # Verify _EngineCollector captures AuraContextEngine cleanly
    class _EngineCollector:
        def __init__(self) -> None:
            self.engine = None

        def register_context_engine(self, e: Any) -> None:
            self.engine = e

    ec = _EngineCollector()
    aura.register(ec)
    assert isinstance(ec.engine, AuraContextEngine)

    # Verify config_schema.py loads BY PATH (mirroring Hermes's dashboard loader)
    schema_path = Path(aura.__file__).parent / "config_schema.py"
    spec = importlib.util.spec_from_file_location("_aura_schema_probe", schema_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.CONFIG_SCHEMA.name == "aura"
    assert mod.CONFIG_SCHEMA.storage == "provider"
    schema_keys = tuple(f.key for f in mod.CONFIG_SCHEMA.fields)
    assert set(schema_keys) == set(EDITABLE_KEYS)

    # Verify CLI status & recall work standalone against temp HERMES_HOME
    home = tmp_path / "cli_home"
    home.mkdir()
    assert cli_main(["--hermes-home", str(home), "--json", "status"]) == 0
