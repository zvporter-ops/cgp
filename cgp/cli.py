"""Command-line interface for CGP."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .domains import DOMAINS
from .llm import EndpointError, ModelError, chat, discover_model, load_env, resolve_endpoint, resolve_key
from .pipeline import orchestrator
from .retriever import NullRetriever, TextCorpusRetriever


def _cmd_ask(args):
    env = load_env()
    base = resolve_endpoint(args.base_url, env)
    key = resolve_key(env)
    model = args.model or discover_model(base, key)

    def llm(system, user):
        content, _meta = chat(base, key, model, system, user, max_tokens=args.max_tokens,
                              timeout=args.timeout)
        return content

    retriever = TextCorpusRetriever(args.corpus) if args.corpus else NullRetriever()
    run = orchestrator(args.question, retriever, llm, domain=args.domain,
                       max_retrievals=args.max_retrievals, verbose=args.verbose)
    if args.json:
        print(json.dumps(run.to_dict(), indent=2))
    else:
        print(f"confidence: {run.confidence} (self-reported {run.self_reported}, "
              f"corpus overlap {run.overlap:.2f})")
        if run.abstained:
            print("ABSTAINED — no answer was generated")
        if run.context_requests:
            print("retrieval targets: " + "; ".join(run.context_requests))
        print("\n" + run.answer)
        if run.limitations:
            print("\nLIMITATIONS")
            for item in run.limitations:
                print("  - " + item)
        if run.recommendations:
            print("\nRECOMMENDATIONS")
            for item in run.recommendations:
                print("  - " + item)
    return 0


def _cmd_domains(_args):
    for name in DOMAINS:
        print(name)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="cgp",
        description="Confidence-gated retrieval: rate confidence, fetch what's missing, then answer.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="run the three-phase pipeline")
    ask.add_argument("question")
    ask.add_argument("--corpus", help="directory of .md/.txt files to retrieve from")
    ask.add_argument("--domain", default="research", choices=DOMAINS)
    ask.add_argument("--base-url", help="OpenAI-compatible base URL")
    ask.add_argument("--model", help="served model id (default: first served model)")
    ask.add_argument("--max-tokens", type=int, default=8000)
    ask.add_argument("--timeout", type=int, default=600)
    ask.add_argument("--max-retrievals", type=int, default=2)
    ask.add_argument("--json", action="store_true")
    ask.add_argument("--verbose", action="store_true")
    ask.set_defaults(func=_cmd_ask)

    domains = sub.add_parser("domains", help="list available domain lenses")
    domains.set_defaults(func=_cmd_domains)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (EndpointError, ModelError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
