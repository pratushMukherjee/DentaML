"""CLI entry point for running the triage pipeline."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dentaml.pipeline.triage_pipeline import TriagePipeline


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    pipeline = TriagePipeline()
    report = pipeline.run()

    print("\n" + "=" * 60)
    print("TRIAGE REPORT")
    print("=" * 60)
    print(f"Run ID:         {report.run_id}")
    print(f"Timestamp:      {report.timestamp:%Y-%m-%d %H:%M:%S}")
    print(f"Total claims:   {report.total_claims}")
    print(f"Auto-approved:  {report.auto_approved} ({report.auto_approve_rate:.1%})")
    print(f"Manual review:  {report.manual_review}")
    print(f"Escalated:      {report.escalated}")
    print("=" * 60)

    # Show sample decisions
    print("\nSample decisions:")
    for d in report.decisions[:5]:
        print(f"  {d.claim_id}: {d.action.value} — {d.reason}")

    if len(report.decisions) > 5:
        print(f"  ... and {len(report.decisions) - 5} more")

    print()


if __name__ == "__main__":
    main()
