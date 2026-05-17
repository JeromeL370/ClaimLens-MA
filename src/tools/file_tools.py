from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_outputs(
    output_dir: str | Path,
    report: str,
    evidence_ledger: list[dict[str, Any]],
    trace: list[str],
    metadata: dict[str, Any] | None = None,
) -> dict[str, str]:
    root = Path(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = root / "reports" / "claim_verification_report.md"
    ledger_path = root / "evidence_ledgers" / "evidence_ledger.json"
    trace_path = root / "traces" / "execution_trace.json"

    _write_text(report_path, report)
    _write_json(ledger_path, evidence_ledger)
    _write_json(trace_path, {"trace": trace, "metadata": metadata or {}})

    archived_report = root / "reports" / f"claim_verification_report_{timestamp}.md"
    archived_ledger = root / "evidence_ledgers" / f"evidence_ledger_{timestamp}.json"
    archived_trace = root / "traces" / f"execution_trace_{timestamp}.json"

    _write_text(archived_report, report)
    _write_json(archived_ledger, evidence_ledger)
    _write_json(archived_trace, {"trace": trace, "metadata": metadata or {}})

    return {
        "report": str(report_path),
        "evidence_ledger": str(ledger_path),
        "trace": str(trace_path),
        "archived_report": str(archived_report),
        "archived_evidence_ledger": str(archived_ledger),
        "archived_trace": str(archived_trace),
    }
