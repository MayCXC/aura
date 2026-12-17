"""``hermes aura`` CLI subcommands — wired by Hermes's active memory-provider CLI discovery.

Uses only stdlib + relative imports of lightweight siblings (never imports
``aura/__init__.py``) so CLI startup never pulls the full agent runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from .store import AuraStore


def _resolve_home(raw: Optional[str]) -> Optional[Path]:
    if raw:
        return Path(raw).expanduser()
    env_home = os.environ.get("HERMES_HOME")
    return Path(env_home).expanduser() if env_home else None


def _open_reader(home: Optional[Path]) -> Any:
    try:
        from persistence_assembly import open_persistence, profile_scope, store_exists

        scope = profile_scope(home=home) if home is not None else profile_scope()
        if not store_exists(scope):
            return None
        return open_persistence(scope)
    except Exception:
        return None


def _cmd_status(args: argparse.Namespace) -> int:
    home = _resolve_home(getattr(args, "hermes_home", None))
    store = AuraStore(hermes_home=home)
    try:
        data = store.stats()
        data["config"] = store.config().to_field_dict()
        if getattr(args, "json", False):
            print(json.dumps(data, indent=2))
        else:
            print(f"Aura DB:       {data['db_path']}")
            print(f"Leaves/Nodes:  {data['leaves']} leaves, {data['nodes']} nodes, {data['segments']} role segments")
            print(f"Frontier:      {data['frontier_nodes']} nodes ({data['frontier_bytes']} bytes)")
            print(f"Reduced:       {data['reduced_nodes']} reduced, {data['reduce_due_nodes']} due")
            print(f"Porter FTS5:   {data['fts_porter']} | aux_summary: {data['config']['aux_summary']}")
        return 0
    finally:
        store.close()


def _cmd_replay(args: argparse.Namespace) -> int:
    home = _resolve_home(getattr(args, "hermes_home", None))
    reader = _open_reader(home)
    if reader is None:
        print("Error: could not open Hermes persistence reader for state.db", file=sys.stderr)
        return 1
    store = AuraStore(hermes_home=home)
    try:
        res = store.replay_from_persistence(
            reader,
            include_hidden=bool(getattr(args, "include_hidden", False)),
            dry_run=bool(getattr(args, "dry_run", False)),
            rebalance=bool(getattr(args, "rebalance", False)),
        )
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            mode = "dry-run" if res.get("dry_run") else "replayed"
            extra = " (rebalanced)" if res.get("rebalanced") else ""
            print(
                f"Aura {mode}{extra}: scanned {res.get('sessions_scanned')} session(s), "
                f"ingested {res.get('turns_ingested')} turn(s), "
                f"total leaves={res.get('total_leaves')}, frontier={res.get('frontier_nodes')} nodes."
            )
        return 0 if res.get("ok") else 1
    finally:
        store.close()
        try:
            reader.close()
        except Exception:
            pass


def _cmd_inspect(args: argparse.Namespace) -> int:
    home = _resolve_home(getattr(args, "hermes_home", None))
    store = AuraStore(hermes_home=home)
    reader = _open_reader(home)
    try:
        node_spec = getattr(args, "node", None)
        if node_spec:
            parts = str(node_spec).lstrip("Ll").split(":")
            if len(parts) != 2:
                print(f"Invalid --node {node_spec!r}; expected L:I (e.g. 0:12 or 2:0)", file=sys.stderr)
                return 2
            res = store.zoom(
                int(parts[0]),
                int(parts[1]),
                depth=int(getattr(args, "depth", 1) or 1),
                persistence=reader,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if res.get("ok") else 1
        frontier = store.render_frontier(include_reduce_hint=True, read_only=True)
        print(frontier or "(empty Aura tree — run `hermes aura replay` to index state.db)")
        return 0
    finally:
        store.close()
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass


def _cmd_recall(args: argparse.Namespace) -> int:
    home = _resolve_home(getattr(args, "hermes_home", None))
    store = AuraStore(hermes_home=home)
    try:
        level = idx = None
        if getattr(args, "node", None):
            parts = str(args.node).lstrip("Ll").split(":")
            if len(parts) != 2:
                print(f"Invalid --node {args.node!r}; expected L:I", file=sys.stderr)
                return 2
            level, idx = int(parts[0]), int(parts[1])
        res = store.recall(
            args.query,
            mode=args.mode,
            level=level,
            idx=idx,
            role=args.role,
            limit=args.limit,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1
    finally:
        store.close()


def register_cli(subparser: argparse.ArgumentParser) -> None:
    """Register ``hermes aura <subcommand>`` on the parser Hermes supplies."""
    subparser.add_argument("--hermes-home", metavar="PATH", default=None, help="Override HERMES_HOME profile path.")
    subparser.add_argument("--json", action="store_true", default=False, help="Emit JSON output.")
    sub = subparser.add_subparsers(dest="aura_action")

    p_status = sub.add_parser("status", help="Show Aura database and frontier status.")
    p_status.set_defaults(func=_cmd_status)

    p_replay = sub.add_parser("replay", help="Deterministically replay state.db sessions into Aura.")
    p_replay.add_argument("--dry-run", action="store_true", help="Count unseen turns without writing.")
    p_replay.add_argument("--include-hidden", action="store_true", help="Include subagent/kanban/tool sessions.")
    p_replay.add_argument(
        "--rebalance",
        action="store_true",
        help="Non-destructively rebuild the active frontier from leaves using due-score folding (preserves summaries).",
    )
    p_replay.set_defaults(func=_cmd_replay)

    p_inspect = sub.add_parser("inspect", help="Print the active frontier or zoom a node (L:I).")
    p_inspect.add_argument("--node", metavar="L:I", default=None, help="Zoom node L:I (e.g. 2:0 or 0:15).")
    p_inspect.add_argument("--depth", type=int, default=1, help="Levels to expand on level > 0 (1..3).")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_recall = sub.add_parser("recall", help="Query Aura's Porter-FTS5, regex, or exact anchor_index.")
    p_recall.add_argument("query", help="Search query, regex, or anchor.")
    p_recall.add_argument("--mode", choices=("fts", "regex", "anchor"), default="fts")
    p_recall.add_argument("--node", metavar="L:I", default=None, help="Restrict search to subtree L:I.")
    p_recall.add_argument("--role", choices=("user", "assistant", "tool_call", "tool_result", "summary"), default=None)
    p_recall.add_argument("--limit", type=int, default=10)
    p_recall.set_defaults(func=_cmd_recall)

    subparser.set_defaults(func=_cmd_status)


def aura_command(args: argparse.Namespace) -> int:
    fn = getattr(args, "func", _cmd_status)
    return int(fn(args))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="hermes aura")
    register_cli(parser)
    ns = parser.parse_args(argv)
    return aura_command(ns)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
