import json
from pathlib import Path

import numpy as np


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: str, report: dict) -> None:
    Path(path).write_text(
        json.dumps(report, indent=2, default=_json_default),
        encoding="utf-8",
    )


def summarize(report: dict) -> str:
    status = "PASS" if report.get("passed") else "FAIL"
    counts = report.get("support_counts") or {}
    lines = [
        f"{status}: {report.get('path', '')}",
        f"convex={report.get('convex')} watertight={report.get('watertight')} oriented={report.get('oriented')}",
        f"volume={report.get('volume')} com={report.get('com')}",
        f"support S={counts.get('S')} U={counts.get('U')} saddle={counts.get('saddle')}",
    ]
    for reason in report.get("reasons") or []:
        lines.append(f"reason: {reason}")
    for warning in report.get("warnings") or []:
        lines.append(f"warning: {warning}")
    return "\n".join(lines)
