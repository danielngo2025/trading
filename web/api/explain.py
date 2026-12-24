"""Pulls the deciding factors out of the Portfolio Manager's report for the "Why this score" box."""

import re

# Escaped pipes belong to the cell text.
_PIPE = re.compile(r"(?<!\\)\|")


def _cells(line: str) -> list[str]:
    return [c.strip().replace("**", "").replace("\\|", "|") for c in _PIPE.split(line.strip())[1:-1]]


def thesis_factors(report: str) -> list[dict]:
    """Rows of the | Factor | Evidence | Effect | table; empty when the report has none."""
    rows, inside = [], False
    for line in report.splitlines():
        if not line.strip().startswith("|"):
            if inside:
                break
            continue
        cells = _cells(line)
        if not inside:
            inside = len(cells) == 3 and cells[0].lower() == "factor" and cells[2].lower().startswith("effect")
        elif len(cells) == 3 and cells[0].strip("-: "):
            rows.append({"factor": cells[0], "effect": cells[2]})
    return rows
