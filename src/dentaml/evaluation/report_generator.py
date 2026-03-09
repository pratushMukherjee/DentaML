"""Generate evaluation reports in JSON and markdown formats."""

import json
from datetime import datetime
from pathlib import Path


def generate_json_report(metrics: dict, name: str, output_dir: Path | None = None) -> str:
    """Generate a JSON evaluation report."""
    report = {
        "report_name": name,
        "generated_at": datetime.now().isoformat(),
        "metrics": metrics,
    }
    content = json.dumps(report, indent=2, default=str)

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{name}_report.json"
        path.write_text(content)

    return content


def generate_markdown_report(metrics: dict, name: str, output_dir: Path | None = None) -> str:
    """Generate a markdown evaluation report."""
    lines = [
        f"# {name} Evaluation Report",
        f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
        "",
    ]

    for section, values in metrics.items():
        lines.append(f"## {section}")
        if isinstance(values, dict):
            for k, v in values.items():
                if isinstance(v, float):
                    lines.append(f"- **{k}:** {v:.4f}")
                else:
                    lines.append(f"- **{k}:** {v}")
        else:
            lines.append(f"- {values}")
        lines.append("")

    content = "\n".join(lines)

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{name}_report.md"
        path.write_text(content)

    return content
