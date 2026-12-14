"""Command line entry points."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from deskgraph.config import REPORT_DIR, Settings
from deskgraph.types import Ticket


def _settings(args: argparse.Namespace) -> Settings:
    base = Settings.from_env()
    overrides = {}
    if getattr(args, "backend", None):
        overrides["llm_backend"] = args.backend
    if getattr(args, "model", None):
        overrides["llm_model"] = args.model
    if getattr(args, "base_url", None):
        overrides["llm_base_url"] = args.base_url
    if getattr(args, "embedding_model", None):
        overrides["embedding_model"] = args.embedding_model
    if getattr(args, "chunk_strategy", None):
        overrides["chunk_strategy"] = args.chunk_strategy
    if getattr(args, "vector_store", None):
        overrides["vector_store"] = args.vector_store
    return Settings(**{**base.__dict__, **overrides})


def cmd_ask(args: argparse.Namespace) -> int:
    from deskgraph.agent import AgentDeps, ServiceDeskAgent

    settings = _settings(args)
    with ServiceDeskAgent(AgentDeps(settings=settings)) as agent:
        ticket = Ticket(
            ticket_id=args.ticket_id,
            employee_id=args.employee,
            subject=args.subject or args.body[:60],
            body=args.body,
            submitted_at=datetime.now(UTC),
        )
        result = agent.run(ticket)

    if args.json:
        print(result.model_dump_json(indent=2))
        return 0

    print(f"routed as   : {result.classification.request_type.value} "
          f"({result.classification.confidence:.2f})")
    print(f"decision    : {result.decision.decision.value}")
    if result.decision.escalate_to:
        print(f"escalated to: {result.decision.escalate_to}")
    if result.guard_tripped:
        print("guardrail   : TRIPPED (model and policy engine disagreed)")
    tools = ", ".join(
        f"{c.tool}{'' if c.ok else f' [{c.error_code}]'}" for c in result.tool_calls
    )
    print(f"tools       : {tools or 'none'}")
    # `print(a) or b` prints a and throws b away, so the fallback never showed.
    citations = ", ".join(
        f"{c.policy_id} \u00a7 {c.section}" for c in result.decision.citations
    )
    print(f"citations   : {citations or 'none'}")
    print()
    print(result.response_text)
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    from deskgraph.rag.index import PolicyIndex

    index = PolicyIndex(settings=_settings(args))
    stats = index.build(force=args.rebuild)
    print(json.dumps(stats.__dict__, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from deskgraph.eval import load_suite, run_suite, to_markdown, write_report
    from deskgraph.eval.report import BASELINE_PATH, compare, read_report

    settings = _settings(args)
    suite = load_suite()
    cases = suite.filter(tags=args.tags or None, exclude_tags=args.exclude_tags or None)
    report = run_suite(settings=settings, suite=suite, cases=cases)

    out = Path(args.out) if args.out else REPORT_DIR / f"{report.backend}-{report.model}.json"
    write_report(report, out)
    print(to_markdown(report))
    print(f"\nwrote {out}")

    if args.markdown:
        Path(args.markdown).write_text(to_markdown(report), encoding="utf-8")

    if args.update_baseline:
        write_report(report, BASELINE_PATH)
        print(f"updated baseline at {BASELINE_PATH}")
        return 0

    if args.gate:
        baseline_path = Path(args.baseline) if args.baseline else BASELINE_PATH
        if not baseline_path.exists():
            print(f"\nno baseline at {baseline_path}; nothing to gate against", file=sys.stderr)
            return 0
        comparison = compare(read_report(baseline_path), report.to_dict())
        print()
        print(comparison.summary())
        if comparison.regressed:
            print("\nFAIL: this run regressed against the baseline.", file=sys.stderr)
            return 1
        print("\nOK: no regression against the baseline.")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from deskgraph.eval.report import compare, read_report

    comparison = compare(read_report(Path(args.baseline)), read_report(Path(args.current)))
    print(comparison.summary())
    return 1 if comparison.regressed else 0


def cmd_validate(args: argparse.Namespace) -> int:
    from deskgraph.eval.golden import load_suite, validate_suite
    from deskgraph.ontology.graph import ServiceDeskOntology
    from deskgraph.rag.documents import load_policies

    ok = True
    ontology = ServiceDeskOntology()
    print(f"ontology    : OK, {ontology.stats()['triples']} triples")

    docs = load_policies()
    print(f"corpus      : OK, {len(docs)} policies, "
          f"{sum(len(d.sections) for d in docs)} sections")

    suite = load_suite()
    problems = validate_suite(suite)
    if problems:
        ok = False
        print(f"golden      : {len(problems)} problem(s)")
        for p in problems:
            print(f"  - {p}")
    else:
        print(f"golden      : OK, {len(suite.cases)} cases, suite v{suite.version}")
    return 0 if ok else 1


def cmd_graph(args: argparse.Namespace) -> int:
    from deskgraph.agent import AgentDeps, ServiceDeskAgent
    from deskgraph.rag.embeddings import HashingEmbedder
    from deskgraph.rag.index import PolicyIndex
    from deskgraph.rag.store import NumpyStore

    settings = _settings(args)
    index = PolicyIndex(settings=settings, embedder=HashingEmbedder(), store=NumpyStore())
    index.build()
    with ServiceDeskAgent(AgentDeps(settings=settings, index=index)) as agent:
        print(agent.mermaid())
    return 0


def cmd_serve_mcp(_args: argparse.Namespace) -> int:
    from deskgraph.mcp_server.server import main as serve

    serve()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="deskgraph", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--backend", help="stub, ollama or openai_compat")
        p.add_argument("--model")
        p.add_argument("--base-url", dest="base_url")
        p.add_argument("--embedding-model", dest="embedding_model")
        p.add_argument("--chunk-strategy", dest="chunk_strategy")
        p.add_argument("--vector-store", dest="vector_store")

    p_ask = sub.add_parser("ask", help="run one ticket through the agent")
    p_ask.add_argument("body")
    p_ask.add_argument("--employee", default="E-1002")
    p_ask.add_argument("--subject", default="")
    p_ask.add_argument("--ticket-id", dest="ticket_id", default="T-ADHOC")
    p_ask.add_argument("--json", action="store_true")
    add_common(p_ask)
    p_ask.set_defaults(func=cmd_ask)

    p_index = sub.add_parser("index", help="build the policy index")
    p_index.add_argument("--rebuild", action="store_true")
    add_common(p_index)
    p_index.set_defaults(func=cmd_index)

    p_eval = sub.add_parser("eval", help="run the golden suite")
    p_eval.add_argument("--out")
    p_eval.add_argument("--markdown")
    p_eval.add_argument("--baseline")
    p_eval.add_argument("--gate", action="store_true", help="fail on regression")
    p_eval.add_argument("--update-baseline", dest="update_baseline", action="store_true")
    p_eval.add_argument("--tags", nargs="*", default=[])
    p_eval.add_argument("--exclude-tags", dest="exclude_tags", nargs="*", default=[])
    add_common(p_eval)
    p_eval.set_defaults(func=cmd_eval)

    p_cmp = sub.add_parser("compare", help="diff two evaluation reports")
    p_cmp.add_argument("baseline")
    p_cmp.add_argument("current")
    p_cmp.set_defaults(func=cmd_compare)

    p_val = sub.add_parser("validate", help="check the ontology, corpus and golden suite")
    p_val.set_defaults(func=cmd_validate)

    p_graph = sub.add_parser("graph", help="print the compiled graph as mermaid")
    add_common(p_graph)
    p_graph.set_defaults(func=cmd_graph)

    p_mcp = sub.add_parser("serve-mcp", help="run the MCP server on stdio")
    p_mcp.set_defaults(func=cmd_serve_mcp)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
