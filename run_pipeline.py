"""CallSynth AI command-line interface.

Examples:
  python run_pipeline.py spec                       # Week 1: write intent specification doc
  python run_pipeline.py generate --mode mock       # Week 2: offline test data (no API key)
  python run_pipeline.py generate --mode llm --per-intent 30   # Week 2: GPT via LangChain
  python run_pipeline.py evaluate                   # Week 3: quality & diversity report
  python run_pipeline.py build                      # Week 4: clean, balance, split, baseline
  python run_pipeline.py all --mode mock            # everything in one go
"""
from __future__ import annotations

import argparse
from pathlib import Path

from callsynth.config import ROOT, load_config, load_jsonl, save_json
from callsynth.dataset import build_dataset
from callsynth.evaluate import evaluate, to_markdown
from callsynth.generator import generate_dataset
from callsynth.spec import build_spec

RAW = ROOT / "data" / "raw" / "transcripts.jsonl"
REPORTS = ROOT / "data" / "reports"
FINAL = ROOT / "data" / "final"
DOCS = ROOT / "docs"


def cmd_spec(args, cfg):
    DOCS.mkdir(exist_ok=True)
    (DOCS / "intent_specification.md").write_text(build_spec(cfg), encoding="utf-8")
    print("Wrote docs/intent_specification.md")


def cmd_generate(args, cfg):
    print(f"Generating {args.per_intent} per intent x {len(cfg['intents'])} intents ({args.mode} mode)...")
    convs, log = generate_dataset(cfg, args.per_intent, args.mode, RAW, seed=args.seed,
                                  model=args.model, temperature=args.temperature, concurrency=args.concurrency)
    print(f"Generated {log['generated']}/{log['requested']} conversations in {log['seconds']}s -> {RAW}")


def cmd_evaluate(args, cfg):
    convs = load_jsonl(RAW)
    r = evaluate(convs, cfg, args.near_threshold)
    REPORTS.mkdir(parents=True, exist_ok=True)
    save_json(r, REPORTS / "quality_report.json")
    (REPORTS / "quality_report.md").write_text(to_markdown(r), encoding="utf-8")
    print(f"Evaluated {len(convs)} conversations. Intent-consistency accuracy: {r['intent_consistency'].get('accuracy')}")
    print(f"Duplicates exact/near: {r['duplicates']['exact']}/{r['duplicates']['near']}; "
          f"structural issues: {r['structure']['conversations_with_issues']}")
    print(f"Report -> {REPORTS / 'quality_report.md'}")


def cmd_build(args, cfg):
    convs = load_jsonl(RAW)
    df, stats = build_dataset(convs, FINAL, args.near_threshold, not args.no_balance, not args.keep_suspects, args.seed)
    print(f"Final dataset: {stats['total']} conversations -> {FINAL}")
    print(f"Splits: {stats['per_split']}")
    print(f"Baseline classifier: accuracy={stats['baseline_accuracy']} macro-F1={stats['baseline_macro_f1']}")


def main():
    p = argparse.ArgumentParser(description="CallSynth AI pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_gen(sp):
        sp.add_argument("--mode", choices=["mock", "llm"], default="mock")
        sp.add_argument("--per-intent", type=int, default=30)
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--model", default=None, help="OpenAI model (default from .env or gpt-4o-mini)")
        sp.add_argument("--temperature", type=float, default=0.9)
        sp.add_argument("--concurrency", type=int, default=5)

    def add_common(sp):
        sp.add_argument("--near-threshold", type=float, default=0.95)
        sp.add_argument("--no-balance", action="store_true")
        sp.add_argument("--keep-suspects", action="store_true")
        sp.add_argument("--seed", type=int, default=42)

    sub.add_parser("spec")
    add_gen(sub.add_parser("generate"))
    e = sub.add_parser("evaluate"); e.add_argument("--near-threshold", type=float, default=0.95)
    b = sub.add_parser("build"); add_common(b)
    a = sub.add_parser("all"); add_gen(a)
    a.add_argument("--near-threshold", type=float, default=0.95)
    a.add_argument("--no-balance", action="store_true"); a.add_argument("--keep-suspects", action="store_true")

    args = p.parse_args()
    cfg = load_config()
    if args.cmd == "spec": cmd_spec(args, cfg)
    elif args.cmd == "generate": cmd_generate(args, cfg)
    elif args.cmd == "evaluate": cmd_evaluate(args, cfg)
    elif args.cmd == "build": cmd_build(args, cfg)
    elif args.cmd == "all":
        cmd_spec(args, cfg); cmd_generate(args, cfg); cmd_evaluate(args, cfg); cmd_build(args, cfg)


if __name__ == "__main__":
    main()
