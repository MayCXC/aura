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
        assert top.anchor_index["files"]
        assert top.anchor_index["spills"]
        assert top.anchor_index["anchors"]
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

        # Role filter: "pytest" only appears in tool_call, not user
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

        # L2:0 with depth=2 -> all 4 L0 leaves in one call
        z_deep = store.zoom(2, 0, depth=2, persistence=pers)
        assert z_deep["ok"] is True and z_deep["mode"] == "descendants" and z_deep["depth"] == 2
        assert [(c["level"], c["idx"]) for c in z_deep["children"]] == [(0, 0), (0, 1), (0, 2), (0, 3)]

        # L0:0 default -> bounded preview (does NOT dump 5000-char stdout)
        z_ui = store.zoom(0, 0, persistence=pers)
        assert z_ui["ok"] is True and z_ui["mode"] == "preview"
        assert "SECRET_NEEDLE_LINE_999" not in z_ui["trajectory"]
        assert "[#3 tool_result:terminal]" in z_ui["trajectory"]

        # L0:0 with msg_id=3 -> full raw message
        z_full = store.zoom(0, 0, persistence=pers, msg_id=3)
        assert z_full["ok"] is True and z_full["mode"] == "full"
        assert "SECRET_NEEDLE_LINE_999" in z_full["content"]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Reduction precedence (main > aux > det) & Three-Level Convergence Escalation
# ---------------------------------------------------------------------------


class _FakeLlm:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, **kwargs: Any) -> dict[str, str]:
        self.calls.append(kwargs)
        text = self._responses.pop(0) if self._responses else ""
        return {"text": text}


def test_reduction_precedence_and_three_level_escalation(tmp_path: Path) -> None:
    store = AuraStore(db_path=tmp_path / "aura.db", config=AuraConfig(node_max_bytes=200, aux_summary=True))
    try:
        for i in range(2):
            store.ingest_turn("s1", [FakeRow(id=i + 1, session_id="s1", role="user", content=f"Task {i} on src/app.py")])
        parent = store.ensure_parent_node(1, 0, mark_due=True)
        assert parent is not None and parent.reduce_due is True

        # Level 1 oversized (>200B) -> Level 2 stricter retry succeeds
        llm = _FakeLlm(["X" * 260, "Completed Tasks 0 and 1 cleanly."])
        aux = AuxSummarizer(llm_facade=llm)
        assert aux.summarize_node_sync(store, parent) is True
        assert len(llm.calls) == 2
        updated = store.get_node(1, 0)
        assert updated is not None
        assert updated.reduced_source == "aux"
        assert updated.reduced_summary == "Completed Tasks 0 and 1 cleanly."
        assert updated.anchor_index["anchors"]  # immutable deterministic index preserved!

        # Main-model aura_reduce overrides aux
        r_main = store.apply_reduction(1, 0, "Main model curated summary for Tasks 0-1.", source="main")
        assert r_main["ok"] is True
        assert store.get_node(1, 0).reduced_source == "main"  # type: ignore[union-attr]

        # Aux NEVER overwrites main
        r_aux_blocked = store.apply_reduction(1, 0, "Stale aux text", source="aux")
        assert r_aux_blocked["ok"] is False and r_aux_blocked.get("skipped") is True
        assert store.get_node(1, 0).reduced_summary == "Main model curated summary for Tasks 0-1."  # type: ignore[union-attr]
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


# ---------------------------------------------------------------------------
# 6. Regression tests for v2 migration, hybrid recall, compaction boundary & backoff
# ---------------------------------------------------------------------------


def test_v1_to_v2_migration_preserves_summaries_and_fts(tmp_path: Path) -> None:
    import sqlite3

    db_path = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE session_cursors (
            session_id TEXT PRIMARY KEY, last_row_id INTEGER NOT NULL DEFAULT 0,
            last_timestamp REAL NOT NULL DEFAULT 0.0, updated_at REAL NOT NULL DEFAULT 0.0
        );
        CREATE TABLE nodes (
            level INTEGER NOT NULL, idx INTEGER NOT NULL, lo_leaf INTEGER NOT NULL, hi_leaf INTEGER NOT NULL,
            session_id TEXT NOT NULL, lo_msg_id INTEGER NOT NULL, hi_msg_id INTEGER NOT NULL,
            ts_start REAL NOT NULL DEFAULT 0.0, ts_end REAL NOT NULL DEFAULT 0.0,
            vcc_text TEXT NOT NULL, vcc_index_json TEXT NOT NULL,
            nap_summary TEXT, nap_source TEXT, nap_due INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL DEFAULT 0.0, PRIMARY KEY (level, idx)
        );
        CREATE INDEX idx_nodes_nap_due ON nodes (nap_due, level, idx);
        CREATE TABLE segments (
            seg_id INTEGER PRIMARY KEY AUTOINCREMENT, leaf_idx INTEGER NOT NULL, session_id TEXT NOT NULL,
            msg_id INTEGER NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL, timestamp REAL NOT NULL DEFAULT 0.0
        );
        CREATE VIRTUAL TABLE nodes_fts USING fts5(node_key UNINDEXED, vcc_text, nap_summary, anchors_text, tokenize='porter unicode61');
        INSERT INTO meta(key, value) VALUES ('schema_version', '1'), ('leaf_count', '2'), ('frontier_parts', '[[1, 0]]');
        INSERT INTO nodes VALUES (1, 0, 0, 1, 's1', 1, 4, 1700000000, 1700000100, 'det text', '{"anchors":["#999"]}', 'Migrated quantum crystal summary', 'aux', 0, 1700000100);
        """
    )
    conn.commit()
    conn.close()

    store = AuraStore(db_path=db_path)
    try:
        node = store.get_node(1, 0)
        assert node is not None
        assert node.reduced_summary == "Migrated quantum crystal summary"
        assert node.reduced_source == "aux"
        assert node.anchor_index["anchors"] == ["#999"]
        assert store.stats()["schema_version"] == 4
        res = store.recall("quantum crystal", role="summary")
        assert res["ok"] is True and res["count"] == 1
        assert res["hits"][0]["node"] == "L1:0"
    finally:
        store.close()


def test_recall_hybrid_diversity_summary_role_and_exact_anchor(tmp_path: Path) -> None:
    store = AuraStore(db_path=tmp_path / "aura.db")
    try:
        # Turn 0: noisy turn with 6 matching tool segments for "nebula" + PR #777
        noisy_rows = [FakeRow(id=1, session_id="s1", role="user", content="Debug nebula failure on PR #777 in src/nebula.py")]
        for k in range(6):
            noisy_rows.append(
                FakeRow(id=2 + k, session_id="s1", role="tool", content=f"nebula check step {k}", tool_name="terminal")
            )
        store.ingest_turn("s1", noisy_rows)
        # Turn 1: another turn mentioning nebula + filler opener stripping on terse ask
        store.ingest_turn(
            "s1",
            [
                FakeRow(id=20, session_id="s1", role="user", content="boop"),
                FakeRow(
                    id=21,
                    session_id="s1",
                    role="assistant",
                    content="Fair call-outs — Resolved nebula timeout in src/nebula.py cleanly.",
                    tool_calls=[{"function": {"name": "patch", "arguments": json.dumps({"path": "src/nebula.py"})}}],
                ),
            ],
        )
        # Verify L0 filler stripping + terse-prompt tool action surfacing
        l1_leaf = store.get_node(0, 1)
        assert l1_leaf is not None
        assert "Fair call-outs" not in l1_leaf.digest
        assert "Resolved nebula timeout" in l1_leaf.digest
        assert "tools: patch src/nebula.py" in l1_leaf.digest

        # Reduce branch L1:0 with a chapter summary mentioning nebula
        store.ensure_parent_node(1, 0, mark_due=True)
        store.apply_reduction(1, 0, "Fixed nebula outage and PR #777 across two turns.", source="main")

        # Hybrid FTS: per-leaf diversity caps turn 0 to <=2 segment hits AND reserves chapter summary slot
        res = store.recall("nebula", limit=6)
        assert res["ok"] is True
        seg_from_0 = [h for h in res["hits"] if h["kind"] == "segment" and h["leaf_idx"] == 0]
        assert len(seg_from_0) <= 2
        assert any(h["kind"] == "node" and h["node"] == "L1:0" for h in res["hits"])

        # Dedicated role="summary" hits only chapter nodes
        sum_only = store.recall("outage", role="summary")
        assert sum_only["ok"] is True and sum_only["count"] == 1
        assert sum_only["hits"][0]["kind"] == "node"

        # Exact anchor mode matches #777 and src/nebula.py verbatim
        anc = store.recall("#777", mode="anchor")
        assert anc["ok"] is True and anc["count"] == 1
        assert "#777" in anc["hits"][0]["matched_anchors"]
    finally:
        store.close()


def test_level_triggered_drain_backoff_and_compaction_foveation(tmp_path: Path) -> None:
    import time

    home = tmp_path / "hermes_home"
    home.mkdir()

    # Seed historical turns 0..3 with a reduced branch L1:0 about "hyperbolic"
    seed = AuraStore(hermes_home=home)
    for i in range(4):
        seed.ingest_turn("sess-old", [FakeRow(id=i + 1, session_id="sess-old", role="user", content=f"Old hyperbolic geometry turn {i}")])
    seed.ensure_parent_node(1, 0, mark_due=True)
    seed.apply_reduction(1, 0, "Derived hyperbolic secant scroll law for portfolio.", source="main")
    seed.close()

    # Initialize session-3, then simulate gateway restart resuming same session-3
    p1 = AuraMemoryProvider()
    p1.initialize("sess-3", hermes_home=str(home))
    assert p1._session_start_leaf == 4
    snap_before_restart = p1.system_prompt_block()

    # Ingest 2 turns in session-3 AND mutate an older summary, then resume session-3 ->
    # both session_start_leaf AND system_prompt_block MUST stay byte-identical (prefix cache hit!)
    s = AuraStore(hermes_home=home)
    s.ingest_turn("sess-3", [FakeRow(id=10, session_id="sess-3", role="user", content="Sess3 turn A")])
    s.ingest_turn("sess-3", [FakeRow(id=11, session_id="sess-3", role="user", content="Sess3 turn B")])
    s.apply_reduction(1, 0, "Updated summary after session-3 started.", source="main")
    s.close()

    # Even after new session turns (4..5) land and an older node in [0..S) is reduced:
    # - resumed session keeps exact structural boundary S=4 (never leaking Sess3 turns 4..5 into [0..S))
    # - when Hermes intentionally rebuilds the prompt (compaction / /refresh-prompts), system_prompt_block()
    #   is byte-identical if [0..S) is unchanged and picks up fresh reductions in [0..S) if improved (#95681).
    p2 = AuraMemoryProvider()
    p2.initialize("sess-3", hermes_home=str(home))
    assert p2._session_start_leaf == 4
    rebuilt = p2.system_prompt_block()
    assert "Sess3 turn A" not in rebuilt
    assert "Sess3 turn B" not in rebuilt
    assert p2.system_prompt_block() == rebuilt  # deterministic byte-identical when unchanged

    # Compress with uningested tail turns + focus_topic="hyperbolic":
    # [S..C) MUST include leaves 4..5 (never empty!) AND surface L1:0 under Relevant Prior Context
    engine = AuraContextEngine(context_length=200_000, hermes_home=home)
    engine.on_session_start("sess-3", hermes_home=str(home), context_length=200_000)
    msgs = [
        {"role": "system", "content": "You are Hera."},
        {"role": "user", "content": "Sess3 turn A"},
        {"role": "assistant", "content": "Done A."},
        {"role": "user", "content": "Sess3 turn B"},
        {"role": "assistant", "content": "Done B."},
        {"role": "user", "content": "Tail turn 1 not yet in db"},
        {"role": "assistant", "content": "Tail reply 1"},
        {"role": "user", "content": "Tail turn 2 not yet in db"},
        {"role": "assistant", "content": "Tail reply 2"},
        {"role": "user", "content": "Tail turn 3 not yet in db"},
        {"role": "assistant", "content": "Tail reply 3"},
    ]
    compacted = engine.compress(msgs, focus_topic="hyperbolic")
    summary_text = compacted[1]["content"]
    assert "In-Session Aura Tree Frontier" in summary_text
    assert "Sess3 turn A" in summary_text
    assert "Relevant Prior Context" in summary_text
    assert "Updated summary after session-3 started." in summary_text

    # Verify AuxSummarizer backoff cooldown prevents immediate re-dispatch after failure
    class _FailingLlm:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, **kwargs: Any) -> dict[str, str]:
            self.calls += 1
            raise RuntimeError("429 rate limited")

    st_back = AuraStore(db_path=tmp_path / "backoff.db", config=AuraConfig(aux_summary=True, frontier_high_bytes=2_500))
    try:
        for i in range(20):
            st_back.ingest_turn(
                "s",
                [FakeRow(id=i + 1, session_id="s", role="user", content=f"Backoff turn {i} " + ("alpha beta gamma delta " * 8))],
            )
        st_back.fold_frontier()
        assert any(lvl >= 1 for lvl, _ in st_back.get_frontier_parts())
        fl = _FailingLlm()
        aux = AuxSummarizer(llm_facade=fl)
        assert aux.drain(st_back, limit=1) == 1
        # Wait briefly for daemon worker to record failure + cooldown
        deadline = time.time() + 3.0
        while time.time() < deadline and not aux._cooldowns:
            time.sleep(0.02)
        assert aux._cooldowns, "Expected failed aux worker to record backoff cooldown"
        assert aux.drain(st_back, limit=1) == 0  # Cooldown active: no spam!
    finally:
        st_back.close()

    p1.shutdown()
    p2.shutdown()
    engine.on_session_end("sess-3")


def test_session_lifecycle_switch_branch_reset_undo_and_atomic_eviction(tmp_path: Path) -> None:
    home = tmp_path / "hermes_home"
    home.mkdir()

    # Seed 2 prior turns
    st = AuraStore(hermes_home=home)
    for i in range(2):
        st.ingest_turn("old", [FakeRow(id=i + 1, session_id="old", role="user", content=f"Seed turn {i}")])
    st.close()

    # 1. Start parent session -> snapshots [0..1]
    mp = AuraMemoryProvider()
    mp.initialize("sess-parent", hermes_home=str(home), resumed=False)
    parent_snap = mp.system_prompt_block()
    assert mp._session_start_leaf == 2
    assert "Seed turn 0" in parent_snap

    # Add a turn inside sess-parent
    st = AuraStore(hermes_home=home)
    st.ingest_turn("sess-parent", [FakeRow(id=10, session_id="sess-parent", role="user", content="Parent turn X")])
    st.close()

    # 2. /branch (parent_session_id -> child, reset=False): child MUST inherit parent's exact (start_leaf, snapshot)
    mp.on_session_switch("sess-branch", parent_session_id="sess-parent", reset=False)
    assert mp._session_start_leaf == 2
    assert mp.system_prompt_block() == parent_snap

    # 3. /undo (rewound=True on sess-parent): keeps original byte-identical snapshot
    mp.on_session_switch("sess-parent", rewound=True, reset=False)
    assert mp._session_start_leaf == 2
    assert mp.system_prompt_block() == parent_snap

    # 4. /reset on SAME session_id (reset=True): clears stale snapshot so Parent turn X now appears in [0..S)!
    mp.on_session_switch("sess-parent", reset=True)
    assert mp._session_start_leaf == 3
    assert "Parent turn X" in mp.system_prompt_block()
    assert mp.system_prompt_block() != parent_snap

    # 5. Fresh-process /branch via initialize(parent_session_id=..., resumed=True) inherits parent snapshot
    mp_branch = AuraMemoryProvider()
    mp_branch.initialize("sess-branch-fresh", hermes_home=str(home), parent_session_id="sess-branch", resumed=True)
    assert mp_branch._session_start_leaf == 2
    assert mp_branch.system_prompt_block() == parent_snap
    mp_branch.shutdown()

    # 6. Single-slot MemoryProvider-only mode: idempotent sync_turn AND handles repeated identical prompts ("boop")
    mp_solo = AuraMemoryProvider()
    mp_solo.initialize("sess-solo", hermes_home=str(home), resumed=False)
    solo_msgs = [
        {"role": "user", "content": "boop"},
        {"role": "assistant", "content": "Handled src/solo.py cleanly."},
    ]
    mp_solo.sync_turn("boop", "Handled src/solo.py cleanly.", session_id="sess-solo", messages=solo_msgs)
    mp_solo.sync_turn("boop", "Handled src/solo.py cleanly.", session_id="sess-solo", messages=solo_msgs)
    solo_msgs.extend([
        {"role": "user", "content": "boop"},
        {"role": "assistant", "content": "Second boop handled cleanly."},
    ])
    mp_solo.sync_turn("boop", "Second boop handled cleanly.", session_id="sess-solo", messages=solo_msgs)
    mp_solo.on_session_end(solo_msgs)
    mp_solo.shutdown()

    st_solo = AuraStore(hermes_home=home)
    rec_solo = st_solo.recall("src/solo.py", mode="anchor")
    assert rec_solo["ok"] is True and rec_solo["count"] == 1
    assert st_solo.leaf_count == 5  # first boop ingested once (not twice), second boop ALSO ingested!
    # DESC match for repeated prompt finds latest "boop" (leaf 4), not earliest (leaf 3)
    assert st_solo.find_session_leaf_by_user_text("sess-solo", "boop") == 4
    st_solo.close()

    # 7. Structural start_leaf (S) persists cleanly without snapshot cache or LRU eviction
    st_ev = AuraStore(db_path=tmp_path / "evict.db")
    st_ev.set_session_start_leaf("ev-1", 1, overwrite=True)
    st_ev.set_session_start_leaf("ev-2", 2, overwrite=True)
    st_ev.set_session_start_leaf("ev-3", 3, overwrite=True)
    assert st_ev.get_session_start_leaf("ev-1") == 1
    assert st_ev.get_session_start_leaf("ev-2") == 2
    assert st_ev.get_session_start_leaf("ev-3") == 3
    st_ev.clear_session_start_leaf("ev-1")
    assert st_ev.get_session_start_leaf("ev-1") is None
    st_ev.close()
    mp.shutdown()


def test_authoritative_persistence_and_non_primary_engine_isolation(tmp_path: Path) -> None:
    home = tmp_path / "hermes_home"
    home.mkdir()

    # 1. When persistence is present and already caught up (ingested == 0), sync_session_turns
    # MUST NOT fall through to synthetic idx+1 IDs from in-memory messages (even when len(messages) > cursor).
    store = AuraStore(hermes_home=home)
    msgs_repo = FakeMessagesRepo()
    msgs_repo.add_turn(
        "s-auth",
        [
            FakeRow(id=1, session_id="s-auth", role="user", content="Real DB turn 1"),
            FakeRow(id=2, session_id="s-auth", role="assistant", content="Real DB reply 1"),
        ],
    )
    persistence = FakePersistence(
        [FakeSessionEntry(session_id="s-auth", source="cli", started_at=1700000000.0)],
        msgs_repo,
    )
    assert store.sync_session_turns("s-auth", persistence=persistence) == 1
    assert store.leaf_count == 1
    # Now pass a longer in-memory messages list (synthetic IDs 1..6 > DB cursor 2) alongside persistence:
    inflated_msgs = [
        {"role": "user", "content": "Real DB turn 1"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "tc1", "function": {"name": "read_file"}}]},
        {"role": "tool", "name": "read_file", "content": "file data"},
        {"role": "assistant", "content": "Real DB reply 1"},
        {"role": "user", "content": "Unsaved synthetic turn 2"},
        {"role": "assistant", "content": "Unsaved synthetic reply 2"},
    ]
    assert store.sync_session_turns("s-auth", persistence=persistence, messages=inflated_msgs) == 0
    assert store.leaf_count == 1  # persistence stayed authoritative; zero synthetic ID collisions!
    store.close()

    # 2. Non-primary AuraContextEngine (subagent / cron) NEVER writes to primary aura.db,
    # yet still compacts long ephemeral conversations with strict role alternation.
    eng = AuraContextEngine(context_length=200_000, hermes_home=home)
    eng.on_session_start("subagent-42", hermes_home=str(home), agent_context="subagent")
    sub_msgs: list[dict[str, Any]] = [{"role": "system", "content": "Subagent prompt"}]
    for i in range(6):
        sub_msgs.append({"role": "user", "content": f"Subagent step {i} touching /sub/file_{i}.py"})
        sub_msgs.append({"role": "assistant", "content": f"Subagent done {i}"})
    eng.on_turn_complete(sub_msgs, usage={"prompt_tokens": 500, "completion_tokens": 50})
    compacted = eng.compress(sub_msgs, current_tokens=180_000)
    eng.on_session_end("subagent-42", sub_msgs)

    assert len(compacted) < len(sub_msgs)
    assert any("EPHEMERAL WORKING SUMMARY" in str(m.get("content", "")) for m in compacted)
    non_sys = [str(m.get("role", "")).lower() for m in compacted if str(m.get("role", "")).lower() != "system"]
    for prev, nxt in zip(non_sys, non_sys[1:]):
        assert not (prev == "user" and nxt == "user"), f"Adjacent user roles in subagent compress: {non_sys}"

    verify = AuraStore(hermes_home=home)
    assert verify.leaf_count == 1  # subagent left primary aura.db completely untouched!
    assert verify.get_session_start_leaf("subagent-42") is None
    verify.close()


def test_v2_to_v3_migration_and_message_metadata_grouping(tmp_path: Path) -> None:
    import sqlite3
    from aura.store import SCHEMA_VERSION, group_message_turns

    # 1. Create a v2 database (without anchor_uid column or ingested_uids table) and verify additive v3 upgrade
    db = tmp_path / "v2_upgrade.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(
        """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE session_cursors (session_id TEXT PRIMARY KEY, last_row_id INTEGER NOT NULL DEFAULT 0, last_timestamp REAL NOT NULL DEFAULT 0.0, updated_at REAL NOT NULL DEFAULT 0.0);
        CREATE TABLE nodes (
            level INTEGER NOT NULL, idx INTEGER NOT NULL, lo_leaf INTEGER NOT NULL, hi_leaf INTEGER NOT NULL,
            session_id TEXT NOT NULL, lo_msg_id INTEGER NOT NULL, hi_msg_id INTEGER NOT NULL,
            ts_start REAL NOT NULL DEFAULT 0.0, ts_end REAL NOT NULL DEFAULT 0.0,
            digest TEXT NOT NULL, anchor_index_json TEXT NOT NULL,
            reduced_summary TEXT, reduced_source TEXT, reduce_due INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL DEFAULT 0.0, PRIMARY KEY (level, idx)
        );
        CREATE TABLE segments (seg_id INTEGER PRIMARY KEY AUTOINCREMENT, leaf_idx INTEGER NOT NULL, session_id TEXT NOT NULL, msg_id INTEGER NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL, timestamp REAL NOT NULL DEFAULT 0.0);
        INSERT INTO meta(key, value) VALUES
            ('schema_version', '2'),
            ('leaf_count', '1'),
            ('frontier_parts', '[[0, 0]]'),
            ('session_state:s-old', '{"start_leaf": 0, "snapshot": "legacy snap"}'),
            ('session_state_order', '["s-old"]');
        INSERT INTO nodes VALUES (0, 0, 0, 0, 's-old', 10, 11, 100.0, 101.0, 'user: legacy turn', '{"user_asks":["legacy turn"],"files":[],"spills":[],"errors":[],"actions":[],"anchors":[],"sessions":["s-old"],"turn_count":1}', NULL, NULL, 0, 101.0);
        """
    )
    conn.commit()
    conn.close()

    st = AuraStore(db_path=db)
    assert st.stats()["schema_version"] == SCHEMA_VERSION == 4
    assert st.leaf_count == 1
    assert st.get_node(0, 0) is not None
    # Legacy meta session_state:* migrated into slim session_states(session_id, start_leaf, updated_at)
    assert st.get_session_start_leaf("s-old") == 0
    assert st._conn.execute("SELECT COUNT(*) FROM meta WHERE key LIKE 'session_state%'").fetchone()[0] == 0
    # Verify PK-indexable nodes_fts join (no full SCAN on nodes)
    plan = " ".join(
        str(r[-1])
        for r in st._conn.execute(
            """
            EXPLAIN QUERY PLAN
            SELECT n.level, n.idx FROM nodes_fts
            JOIN nodes n
              ON n.level = CAST(substr(nodes_fts.node_key, 1, instr(nodes_fts.node_key, ':') - 1) AS INTEGER)
             AND n.idx = CAST(substr(nodes_fts.node_key, instr(nodes_fts.node_key, ':') + 1) AS INTEGER)
            WHERE nodes_fts MATCH '"legacy"'
            """
        ).fetchall()
    )
    assert "SEARCH n USING" in plan and "SCAN n " not in plan, f"Expected indexed PK seek on nodes, got: {plan}"
    # Updating existing v2 leaf via physical (session_id, lo_msg_id) backfills anchor_uid & ingested_uids cleanly
    updated = st.ingest_turn(
        "s-old",
        [
            {"id": 10, "role": "user", "content": "legacy turn", "message_uid": "uid-legacy-10", "timestamp": 100.0},
            {"id": 12, "role": "assistant", "content": "completed after upgrade", "message_uid": "uid-legacy-12", "timestamp": 102.0},
        ],
    )
    assert updated is not None and updated.idx == 0 and st.leaf_count == 1
    assert st.find_earliest_leaf_by_uids(["uid-legacy-12"]) == 0
    # Verify SQL window-function diversity prevents a noisy leaf (15 matching segments) from starving other leaves
    noisy_rows = [{"id": 100, "role": "user", "content": "noisy hypercube query", "timestamp": 200.0}]
    for k in range(15):
        noisy_rows.append({"id": 101 + k, "role": "tool", "tool_name": "grep", "content": f"hypercube hit {k}", "timestamp": 200.0 + k})
    st.ingest_turn("s-noisy", noisy_rows)
    st.ingest_turn(
        "s-other",
        [
            {"id": 200, "role": "user", "content": "second leaf hypercube note", "timestamp": 300.0},
            {"id": 201, "role": "assistant", "content": "second leaf hypercube answer", "timestamp": 301.0},
        ],
    )
    rec_div = st.recall("hypercube", mode="fts", role="tool_result", limit=5)
    assert rec_div["ok"] is True and rec_div["count"] <= 2  # single noisy leaf capped at 2 by SQL ROW_NUMBER()
    rec_all = st.recall("hypercube", mode="fts", limit=5)
    hit_leaves = {h.get("leaf") for h in rec_all["hits"] if h.get("kind") == "segment"}
    assert "L0:1" in hit_leaves and "L0:2" in hit_leaves
    st.close()

    # 2. group_message_turns respects _compressed_summary, model_only, display_kind, _row_id, and message_uid
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Real turn 1", "_row_id": 50, "message_uid": "u50"},
        {"role": "assistant", "content": "Bridge", "display_metadata": {"model_only": True}},
        {"role": "user", "content": "Handoff summary", "_compressed_summary": True},
        {"role": "assistant", "content": "Real reply 1", "_row_id": 51, "message_uid": "u51"},
        {"role": "user", "content": "Refused prompt", "display_kind": "content_refused"},
        {"role": "user", "content": "Steer msg", "display_kind": "steer", "_row_id": 52, "message_uid": "u52"},
        {"role": "assistant", "content": "Steer reply", "_row_id": 53, "message_uid": "u53"},
    ]
    grouped = group_message_turns(msgs)
    assert len(grouped) == 2
    assert [m["id"] for m in grouped[0]] == [50, 51]
    assert [m["message_uid"] for m in grouped[0]] == ["u50", "u51"]
    assert [m["id"] for m in grouped[1]] == [52, 53]


def test_multi_compaction_scaffolding_noop_and_parallel_tool_tail_alignment(tmp_path: Path) -> None:
    db = tmp_path / "multi_compact.db"
    eng = AuraContextEngine(context_length=200_000, db_path=db)
    eng.protect_first_n = 0
    eng.protect_last_n = 4
    eng.on_session_start("s-multi", context_length=200_000)

    # 1. Compaction #1 followed immediately by re-compacting its output is a strict NO-OP
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for i in range(4):
        msgs.append({"role": "user", "content": f"Prompt {i} on mod_{i}.py"})
        msgs.append({"role": "assistant", "content": f"Reply {i}"})
    c1 = eng.compress(msgs, current_tokens=160_000)
    assert eng.compression_count == 1
    assert eng.has_content_to_compress(c1) is False
    c2 = eng.compress(c1, current_tokens=160_000)
    assert c2 == c1
    assert eng.compression_count == 1  # did NOT stack a second summary or bump compression_count

    # 2. Compaction #2 after new turns strips prior summary & model_only bridge cleanly (never stacking)
    c1_more = list(c1)
    for i in range(4, 7):
        c1_more.append({"role": "user", "content": f"Prompt {i} on mod_{i}.py"})
        c1_more.append({"role": "assistant", "content": f"Reply {i}"})
    assert eng.has_content_to_compress(c1_more) is True
    c3 = eng.compress(c1_more, current_tokens=160_000)
    assert eng.compression_count == 2
    assert sum(1 for m in c3 if m.get("_compressed_summary")) == 1
    assert sum(1 for m in c3 if isinstance(m.get("display_metadata"), dict) and m["display_metadata"].get("model_only") and not m.get("_compressed_summary")) <= 1

    # 3. Mid-turn parallel tool batch (> protect_last_n tool results): tail walks back to keep assistant(tool_calls) + ALL tool results intact!
    parallel_msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Old turn 0"},
        {"role": "assistant", "content": "Old reply 0"},
        {"role": "user", "content": "Old turn 1"},
        {"role": "assistant", "content": "Old reply 1"},
        {"role": "user", "content": "Active parallel batch turn"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": f"tc_{k}", "type": "function", "function": {"name": "read_file", "arguments": f'{{"path":"f_{k}.py"}}'}}
                for k in range(6)
            ],
        },
        *[
            {"role": "tool", "tool_call_id": f"tc_{k}", "tool_name": "read_file", "content": f"content_{k}"}
            for k in range(6)
        ],
    ]
    c_par = eng.compress(parallel_msgs, current_tokens=160_000)
    tail_tools = [m for m in c_par if m.get("role") == "tool"]
    assert len(tail_tools) == 6, f"Expected all 6 active parallel tool results preserved, got {len(tail_tools)}"
    tail_calls = [m for m in c_par if m.get("role") == "assistant" and m.get("tool_calls")]
    assert len(tail_calls) == 1
    eng.on_session_end("s-multi", c_par)

    # 4. Pure read-only prefix projection: byte-identical Turn 1 vs post-turn rebuild when [0..S) didn't fold,
    #    handles straddling folded nodes cleanly, and performs ZERO SQLite writes (safe under PRAGMA query_only=ON).
    ro_home = tmp_path / "ro_home"
    ro_home.mkdir()
    st_ro = AuraStore(hermes_home=ro_home, config=AuraConfig(frontier_high_bytes=4_000, frontier_low_ratio=0.5))
    for i in range(18):
        st_ro.ingest_turn("old", [FakeRow(id=i + 1, session_id="old", role="user", content=f"Seed {i} " + ("x" * 120))])
    st_ro.fold_frontier()
    # Add 2 more leaves staying under 4000B high watermark (hysteresis band between 2000B and 4000B)
    for i in range(18, 20):
        st_ro.ingest_turn("old", [FakeRow(id=i + 1, session_id="old", role="user", content=f"Seed {i} " + ("x" * 120))])
    st_ro.close()

    mp_ro = AuraMemoryProvider()
    mp_ro.initialize("sess-ro", hermes_home=str(ro_home), resumed=False)
    turn1_block = mp_ro.system_prompt_block()
    assert mp_ro._session_start_leaf == 20
    # Append 2 in-session turns (still under high watermark): read-only prefix projection MUST be byte-identical to Turn 1!
    st_ro2 = AuraStore(hermes_home=ro_home, config=AuraConfig(frontier_high_bytes=4_000, frontier_low_ratio=0.5))
    st_ro2.ingest_turn("sess-ro", [FakeRow(id=100, session_id="sess-ro", role="user", content="Live turn 20")])
    st_ro2.ingest_turn("sess-ro", [FakeRow(id=101, session_id="sess-ro", role="user", content="Live turn 21")])
    st_ro2.close()
    # Enforce PRAGMA query_only = ON on provider's store connection to prove ZERO SQLite writes!
    mp_ro._open_store()._conn.execute("PRAGMA query_only = ON")
    after_turns_block = mp_ro.system_prompt_block()
    assert after_turns_block == turn1_block
    mp_ro._open_store()._conn.execute("PRAGMA query_only = OFF")
    mp_ro.shutdown()
