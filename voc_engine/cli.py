"""Command-line interface.

Examples::

    python -m voc_engine generate --rows 3000 --out data/reviews.csv
    python -m voc_engine run --input data/reviews.csv --out outputs/
    python -m voc_engine run --input my_export.csv --out outputs/ --no-llm
"""

from __future__ import annotations

import argparse
import sys

from .data import generate_reviews, load_reviews
from .pipeline import run_pipeline
from .report import save_outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voc_engine", description="Voice of Customer Action Engine")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="create the synthetic sample dataset")
    g.add_argument("--rows", type=int, default=3000)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--out", default="data/reviews.csv")

    r = sub.add_parser("run", help="analyse feedback and write the action plan")
    r.add_argument("--input", default="data/reviews.csv")
    r.add_argument("--out", default="outputs")
    llm_group = r.add_mutually_exclusive_group()
    llm_group.add_argument("--llm", dest="use_llm", action="store_true", default=None,
                           help="force LLM briefs (needs ANTHROPIC_API_KEY)")
    llm_group.add_argument("--no-llm", dest="use_llm", action="store_false",
                           help="rules only, no API calls")

    args = parser.parse_args(argv)
    if args.command == "generate":
        df = generate_reviews(n=args.rows, seed=args.seed)
        df.to_csv(args.out, index=False)
        print(f"Wrote {len(df):,} reviews to {args.out}")
        return 0

    df = load_reviews(args.input)
    result = run_pipeline(df, use_llm=args.use_llm)
    paths = save_outputs(result, args.out)
    k = result.kpis
    print(f"Analysed {k['reviews']:,} reviews | avg rating {k['avg_rating']} | "
          f"{k['pct_negative']:.0%} negative | {k['p1_issues']} P1 issues | "
          f"{k['emerging_issues']} emerging")
    print("\nTop issues:")
    for row in result.issues.head(5).itertuples(index=False):
        print(f"  [{row.priority}] {row.label:<26} score {row.priority_score:5.1f}  hotspot: {row.hotspot}")
    if result.tagging_metrics:
        print(f"\nAspect tagging F1 vs ground truth: {result.tagging_metrics['f1']}")
    if result.sentiment_metrics:
        print(f"Aspect sentiment accuracy vs ground truth: {result.sentiment_metrics['accuracy']}")
    print(f"\nBriefs by: {'Claude + rules' if result.llm_used else 'rule-based playbook'}")
    for name, p in paths.items():
        print(f"  {name:<11} -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
