from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import ensure_output_dirs, load_settings
from src.evaluation import evaluate_run
from src.graph import run_verification


console = Console()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ClaimLens-MA evidence-grounded claim verification")
    parser.add_argument("claim", nargs="?", help="Claim to verify")
    parser.add_argument("--claim-file", help="Read the claim from a text file")
    parser.add_argument("--search-backend", choices=["mock", "tavily", "duckduckgo", "ddg", "wikipedia"], help="Evidence search backend")
    parser.add_argument("--max-iterations", type=int, help="Maximum evidence collection iterations")
    parser.add_argument("--max-debate-rounds", type=int, help="Maximum support/challenge debate rounds")
    parser.add_argument("--evidence-budget", type=int, help="Maximum evidence items to collect")
    parser.add_argument("--confidence-threshold", type=float, help="Confidence threshold for requesting more evidence")
    parser.add_argument("--conflict-threshold", type=float, help="Conflict threshold for another debate round")
    parser.add_argument("--output-dir", help="Output directory")
    parser.add_argument("--use-llm", action="store_true", help="Use configured LLM for decomposition/query planning")
    parser.add_argument("--print-report", action="store_true", help="Print full Markdown report to the terminal")
    return parser


def _read_claim(args: argparse.Namespace) -> str:
    if args.claim_file:
        return Path(args.claim_file).read_text(encoding="utf-8").strip()
    if args.claim:
        return args.claim.strip()
    raise SystemExit("Please provide a claim or --claim-file.")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    claim = _read_claim(args)
    settings = load_settings(
        search_backend=args.search_backend,
        max_iterations=args.max_iterations,
        max_debate_rounds=args.max_debate_rounds,
        evidence_budget=args.evidence_budget,
        confidence_threshold=args.confidence_threshold,
        conflict_threshold=args.conflict_threshold,
        output_dir=args.output_dir,
        use_llm=True if args.use_llm else None,
    )
    ensure_output_dirs(settings.output_dir)

    console.print(Panel.fit(f"[bold]ClaimLens-MA[/bold]\n{claim}", title="Running Verification"))
    result = run_verification(claim, settings)
    metrics = evaluate_run(result)

    table = Table(title="Verification Summary")
    table.add_column("Metric")
    table.add_column("Value")
    for key in ("overall_verdict", "overall_confidence", "claim_count", "evidence_count", "evidence_coverage"):
        table.add_row(key, str(metrics[key]))
    table.add_row("report", result.get("artifact_paths", {}).get("report", ""))
    table.add_row("evidence_ledger", result.get("artifact_paths", {}).get("evidence_ledger", ""))
    table.add_row("trace", result.get("artifact_paths", {}).get("trace", ""))
    console.print(table)

    console.print("\n[bold]Execution Trace[/bold]")
    for item in result.get("trace", []):
        console.print(f"- {item}")

    if args.print_report:
        console.print("\n" + result.get("final_report", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
