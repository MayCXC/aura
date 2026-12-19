# ᗩᘎᖇᗩ

Unified binary-tree memory and context engine plugin for Hermes Agent.

Aura implements both Hermes provider slots (`MemoryProvider` + `ContextEngine`)
in a single package backed by one profile-scoped WAL SQLite store
(`plugins.plugin_storage.plugin_db("aura")` -> `<HERMES_HOME>/plugin-data/aura/data.db`)
and Hermes's public `persistence.messages` repository (zero raw transcript
duplication, zero files outside SQLite, zero external Python dependencies).

## Give Your Agent Aura:

```bash
hermes plugins install MayCXC/aura --yes-deps
hermes config set memory.provider aura
hermes config set context.engine aura
hermes aura replay          # catch up state.db (add --rebalance to rebuild frontier from leaves)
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
  frontier_window_ratio: 0.06
  node_max_bytes: 512
  anchor_budget: 12
  aux_context_bytes: 16000
  tool_preview_chars: 300
  archive_tag_length: 6            # 3-10 emoji (0 disables tags for pure SSMs)
  cold_prune_min_reclaim_bytes: 512
```

Compaction trigger thresholds are read directly from Hermes's standard
`compression:` config block (`threshold`, `model_thresholds`, `threshold_tokens`,
`protect_first_n`, `protect_last_n`).

## Tools:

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

## Architecture:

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

### Design Model

Aura's storage, folding, caching, and prompt framing follow four layers:

#### 1. Input Partition & Endogenous Kernel

Because Aura serves both `MemoryProvider` and `ContextEngine` over one store, each turn $`x_n`$ is a closed-loop **feedback product**:

```math
x_n = e_n \;\Vert\; \pi_q(\mathcal{T}_n)
```

where $`e_n`$ is exogenous turn activity (user prompts, assistant replies, external observations, side effects) and $`\pi_q(\mathcal{T}_n)`$ is an endogenous projection of Aura's own state — pushed (`system_prompt_block`, `[CONTEXT COMPACTION ...]`, `<memory-context>`) or pulled (`aura_zoom`, `aura_recall`, `aura_reduce`, `session_search`).

Tool outputs and scaffolding rows partition into three effect classes (`ToolEffect` and `is_pushed_endogenous_row` in `extract.py`):

- **Endogenous kernel** ($`\mathrm{im}(\pi_{q,\mathrm{push}} \cup \pi_{q,\mathrm{pull}}) \subseteq \ker(\phi_{\mathrm{data}})`$): pushed compaction/scaffolding rows, read-only memory/catalog views (`aura_zoom`, `aura_recall`, `session_search`, `tool_search`, `tool_describe`), `aura_reduce` (indexed directly on its target branch node in `nodes_fts`), and deferred `tool_call` batches whose nested calls are all endogenous. Excluded from leaf anchors, actions, files, digests, FTS5 segments (except tool failures), and working-state error scans.
- **`MUTABLE_LOCAL_READ`** (`read_file`, `search_files`, `skill_view`, `skills_list`): indexes tool addresses and touched paths without scraping raw file bodies into `node_anchors`.
- **`EXOGENOUS_OBSERVATION`** (`terminal`, `process_manage`, web/browser/MCP/writes): indexed in full as primary world state, unwrapping `<untrusted_tool_result>` envelopes and honoring `exit_code_meaning` and `guardrail_refusal`.

Extracted paths on each node and merge form a maximal path-prefix antichain (dropping directory prefixes subsumed by deeper paths on the same node).

#### 2. Binary-Tree Antichain, Decay Law & Submodular Recall

Leaves are indexed at event age $`a \in [1, T]`$. The active frontier in SQLite (`frontier(lo_leaf, hi_leaf, level, idx, line_bytes)`) is a **binary-tree antichain**: every leaf $`0 \dots T - 1`$ is covered by exactly one node $`L_{l, i}`$ spanning $`[i \cdot 2^l,\; (i + 1) \cdot 2^l)`$.

Under a fixed token budget $`\int_1^T \frac{da}{s(a)} = K`$ and recall prior $`w(a) \propto a^{-p}`$, minimizing expected temporal resolution bit-loss over continuous span $`s(a)`$ yields:

```math
\frac{\partial}{\partial s(a)} \left[ w(a)\log_2 s(a) + \lambda \frac{1}{s(a)} \right] = 0
\quad\Longrightarrow\quad
s^{\star}(a) = \frac{\lambda \ln 2}{w(a)} \propto a^p
```

The discrete folding rule uses scale-invariant aging ($`p = 1`$) measured from each aligned sibling pair's newest leaf $`(i + 2)\cdot 2^l - 1`$ ($`i`$ even):

```math
d(l, i) = \frac{T + 1}{2^l} - i
```

New leaves append in $`O(1)`$. When frontier bytes exceed `frontier_high_bytes` ($`H`$), an $`O(F \log F)`$ heap folds highest-due sibling pairs down to `frontier_low_ratio` ($`\tfrac{1}{2}H`$), keeping the prompt prefix stable between batch folds across both `[0..S)` and `[S..C)`.

`aura_recall` ranks candidates within each homogeneous channel $`c \in \{\mathrm{anchor}, \mathrm{summary}, \mathrm{assistant}, \mathrm{user}, \mathrm{tool\_result}, \mathrm{tool\_call}\}`$ (`PARTITION BY role`) and selects hits greedily under logarithmic diminishing returns across channel and leaf:

```math
\Delta U(h \mid S) = \frac{1}{r_c(h)\,(1 + n_c(S))\,(1 + n_{\ell}(S))}
```

#### 3. Prefix-Cache Economics

For a session growing by $`\Delta`$ tokens per turn above a cached base prefix $`P_0`$ (cached-read ratio $`\alpha`$, cache-write surcharge $`\beta`$, compaction cost $`C_{\mathrm{compact}}`$, expected post-compaction lookup cost $`C_{\mathrm{zoom}}`$), minimizing amortized input cost per turn over cycle length $`N = (W - P_0) / \Delta`$ gives:

```math
W^{\star} - P_0 = \sqrt{\frac{2 \left((1 + \beta) P_0 + (C_{\mathrm{compact}} + C_{\mathrm{zoom}}) / c_{\mathrm{in}}\right) \Delta}{\alpha}}
```

Deterministic SQLite folding sets $`C_{\mathrm{compact}} = 0`$.

Replacing a completed tool result $`r`$ (size $`s_r`$, pointer size $`b_r`$, suffix mass $`T_{\mathrm{after}}`$, remaining turns $`k`$) changes expected token cost by:

```math
\Delta J_{\mathrm{indirect}}(r) = \mathbf{1}_{\mathrm{warm}}(1 + \beta - \alpha)\,T_{\mathrm{after}} + p_{\mathrm{reread}}(r)\,C_{\mathrm{refetch}}(r) - \left(\mathbf{1}_{\mathrm{cold}}(1 + \beta) + (k - \mathbf{1}_{\mathrm{cold}})\alpha\right)(s_r - b_r)
```

- **Warm cache** ($`\mathbf{1}_{\mathrm{warm}} = 1`$): live `messages[]` stays append-only (`prune_tool_results_only(cold_cache=False)` makes no mid-history edits).
- **Zero-cache-break boundaries** ($`\mathbf{1}_{\mathrm{warm}} = 0`$: completed turns in `compress()`'s carried tail before the active turn, and `cold_cache=True` before `turn_start` and `protect_last_n`): lossless pointers (`ENDOGENOUS_VIEW` and existing `cache/pruned` / `cache/web` / `spillover` references saving at least `cold_prune_min_reclaim_bytes`) commit atomically via `persistence.conversation.messages`.

#### 4. Archive Framing

Archived spans (`[0..S)`, `[S..C)`, and `aux_summary` context) pair plain-English archive instructions with a deterministic, locally salted XML emoji delimiter (`<K>...</K>`, configurable via `archive_tag_length`; `0` omits tags). Active prompts such as `aura_reduce` hints are placed outside `</K>`. When `aux_summary` is enabled, merged branch nodes receive single-sentence summaries reflecting the latest settled state.

## References & Influences:

- **Hermes Agent** (`ContextEngine`, `MemoryProvider`, `persistence.messages`, `plugins.plugin_storage.plugin_db`)
- **VCC** (*View-oriented Conversation Compiler for Agent Trace Analysis*, Zhang & Agrawala, `arXiv:2603.29678`) — progressive-disclosure `V_ui` / `V_full` views, role-tagged retrieval, and immutable pre-lowering coordinates
- **Voltropy LCM** (*Lossless Context Management*, Ehrlich & Blackman, `papers.voltropy.com/LCM`) — deterministic file/spill propagation (§2.2), Three-Level Convergence Escalation (§2.3), programmatic ID stamping (§2.4), and subtree-scoped recall grouped under frontier nodes (Appendix C.1)
- **UniiChat** (`VictorTaelin/UniiChat`) & **OptMem** (`VictorTaelin/OptMem`) — binary decay tree, monotonic anti-chain `view.parts` frontier, due-score heap merge `(T + 1) / 2^l - i`, `zoom`, and `nap`
