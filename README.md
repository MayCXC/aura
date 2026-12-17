# Aura

Unified binary-tree memory and context engine plugin for Hermes Agent.

Aura implements both Hermes provider slots (`MemoryProvider` + `ContextEngine`)
in a single package backed by one profile-scoped WAL SQLite store
(`plugins.plugin_storage.plugin_db("aura")` -> `<HERMES_HOME>/plugin-data/aura/data.db`)
and Hermes's public `persistence.messages` repository (zero raw transcript
duplication, zero files outside SQLite, zero external Python dependencies).

## Architecture

- **One per-profile cross-session binary tree:** Each leaf (`L0:i`) is one
  logical user turn (`PromptPage` / `TranscriptRow` group). Live ingestion
  (`ContextEngine.on_turn_complete`) and historical catch-up (`hermes aura replay`)
  run the exact same idempotent `ingest_turn()` pipeline over `persistence.messages`.
- **Woven deterministic VCC indices + optional semantic `nap` overlay:** Every
  node `L<level>:<idx>` permanently carries an immutable deterministic `vcc_index`
  (exact anchors, touched file paths, `cache/pruned/...` spill refs, error lines,
  dates, `(session_id, lo_msg_id..hi_msg_id)`). Merged nodes (`level >= 1`) can
  additionally receive a `<= 512B` semantic `nap_summary` via main-model
  `aura_nap` or opt-in background `aux_summary` (`main > aux > det` precedence,
  Three-Level Convergence Escalation).
- **Disjoint cache-preserving prompt layout:**
  - Static permanent rules stay in Hermes's built-in `SOUL.md` / `MEMORY.md` / `USER.md`.
  - `[0..S)` (cross-session history before this session started) is snapshotted
    once in `MemoryProvider.system_prompt_block()` (`32 KB -> 16 KB` frontier,
    ~4K-8K tokens, surviving even mid-session compaction in prompt cache).
  - `[S..C)` (turns compacted mid-session) folds into the same binary tree via
    `ContextEngine.compress()` after v2 fail-closed `MemoryProvider.on_pre_compress()`.
  - `[C..now]` remains verbatim OpenAI `messages[]`.

## Tools

- `aura_zoom(level, idx, msg_id?, full?)`: Splits `level > 0` into its two
  children; on `level == 0` returns bounded VCC `V_ui` with `[#msg_id]` pointers
  and resolves verbatim `V_full` via `msg_id`.
- `aura_recall(query, mode="fts"|"regex", level?, idx?, role?, limit?)`:
  Porter-stemmed FTS5 (`tokenize='porter unicode61'`) and regex search with
  optional subtree scoping (`level`, `idx`) and semantic role filtering
  (`user | assistant | tool_call | tool_result`), returning each hit's covering
  frontier node and exact zoom coordinates.
- `aura_nap(level, idx, summary)`: Writes or refines the semantic summary line
  for a merged branch node (`level >= 1`).

## Install & Activate

```bash
hermes plugins install MayCXC/aura --yes-deps
hermes config set memory.provider aura
hermes config set context.engine aura
hermes aura replay
hermes aura status
```

For local development against a checkout, you can also install from a local git URL
or symlink into `~/.hermes/plugins/aura`.

Optional background auxiliary summaries (`aux_summary` defaults to `false`):

```yaml
aura:
  aux_summary: true
  frontier_high_bytes: 32000
  frontier_low_ratio: 0.5
  node_max_bytes: 512
  anchor_budget: 12
  aux_context_bytes: 16000
  tool_preview_chars: 300
```

Compaction trigger thresholds are read directly from Hermes's standard
`compression:` config block (`threshold`, `model_thresholds`, `threshold_tokens`,
`protect_first_n`, `protect_last_n`).

## References & Influences

- **Hermes Agent** (`ContextEngine`, `MemoryProvider`, `persistence.messages`, `plugins.plugin_storage.plugin_db`)
- **VCC** (*View-oriented Conversation Compiler for Agent Trace Analysis*, Zhang & Agrawala, `arXiv:2603.29678`) — progressive-disclosure `V_ui` / `V_full` views, role-tagged retrieval, and immutable pre-lowering coordinates
- **Voltropy LCM** (*Lossless Context Management*, Ehrlich & Blackman, `papers.voltropy.com/LCM`) — deterministic file/spill propagation (§2.2), Three-Level Convergence Escalation (§2.3), programmatic ID stamping (§2.4), and subtree-scoped recall grouped under frontier nodes (Appendix C.1)
- **UniiChat** (`VictorTaelin/UniiChat`) & **OptMem** (`VictorTaelin/OptMem`) — binary decay tree, monotonic anti-chain `view.parts` frontier, `zoom`, and `nap`
