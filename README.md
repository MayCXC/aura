# ᗩᘎᖇᗩ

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
- **Woven deterministic `anchor_index` + optional semantic reduction overlay:** Every
  node `L<level>:<idx>` permanently carries an immutable deterministic `anchor_index`
  (exact anchors, touched file paths, `cache/pruned/...` spill refs, error lines,
  dates, `(session_id, lo_msg_id..hi_msg_id)`). Merged nodes (`level >= 1`) can
  additionally receive a `<= 512B` semantic `reduced_summary` via main-model
  `aura_reduce` or opt-in level-triggered background `aux_summary` (`main > aux > det`
  precedence, Three-Level Convergence Escalation, per-node retry backoff).
- **Disjoint cache-preserving prompt layout:**
  - Static permanent rules stay in Hermes's built-in `SOUL.md` / `MEMORY.md` / `USER.md`.
  - `[0..S)` (cross-session history before this session started) is rendered
    read-only on demand by `MemoryProvider.system_prompt_block()` (`32 KB -> 16 KB`
    frontier, ~4K-8K tokens); Hermes core freezes and persists `sessions.system_prompt`
    across turns and restarts, and refreshes it intentionally at compaction / prompt-rebuild boundaries.
  - `[S..C)` (turns compacted mid-session) folds into the same binary tree via
    `ContextEngine.compress()` after v2 fail-closed `MemoryProvider.on_pre_compress()`,
    with optional zero-cache-cost compaction-boundary foveation for `focus_topic`.
  - `[C..now]` remains verbatim OpenAI `messages[]`.

## Tools

- `aura_zoom(level, idx, depth?, msg_id?, full?)`: Expands `level > 0` by `depth`
  levels (`1..3`, up to 8 descendants in one call); on `level == 0` returns a bounded
  `preview` with `[#msg_id]` pointers and resolves `full` messages via `msg_id` or `full=true`.
- `aura_recall(query, mode="fts"|"regex"|"anchor", level?, idx?, role?, limit?)`:
  Hybrid Porter-stemmed FTS5 (`tokenize='porter unicode61'`), regex, and exact
  `anchor_index` search with per-leaf diversity capping, guaranteed chapter-summary
  slots, optional subtree scoping (`level`, `idx`), and role filtering
  (`user | assistant | tool_call | tool_result | summary`).
- `aura_reduce(level, idx, summary)`: Writes or refines the reduced summary line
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
