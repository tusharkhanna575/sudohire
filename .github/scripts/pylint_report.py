"""Build a Markdown pylint report for a pull request comment.

Reads pylint ``json2`` output for the PR head and (optionally) the base branch,
then prints a Markdown body with the score, the change against the base and the
issues the PR introduces. Used by .github/workflows/pylint.yml.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

MARKER = "<!-- sudohire-pylint-report -->"
MAX_LISTED = 50


def load_report(path: Path | None) -> dict | None:
    """Return the parsed pylint json2 report, or None if it is missing or invalid."""
    if path is None or not path.is_file():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if "statistics" not in report:
        return None
    return report


def issue_key(message: dict) -> tuple[str, str, str]:
    """Identify an issue independent of its line number, so moved code is not 'new'."""
    return (message["path"], message["symbol"], message["message"])


def new_issues(head: dict, base: dict | None) -> list[dict]:
    """Return messages in head that base does not have (counting duplicates)."""
    if base is None:
        return list(head["messages"])
    remaining = Counter(issue_key(m) for m in base["messages"])
    added = []
    for message in head["messages"]:
        key = issue_key(message)
        if remaining[key] > 0:
            remaining[key] -= 1
        else:
            added.append(message)
    return added


def format_issue(message: dict) -> str:
    """Render one pylint message as a Markdown list item."""
    return (
        f"- `{message['path']}:{message['line']}` **{message['messageId']}** "
        f"{message['message']} (`{message['symbol']}`)"
    )


def build_body(head: dict | None, base: dict | None, run_url: str) -> str:
    """Return the full Markdown comment body."""
    lines = [MARKER, "## Pylint code quality report", ""]
    if head is None:
        lines += ["Pylint did not produce a report for this PR. Check the workflow logs.", ""]
        if run_url:
            lines.append(f"[Workflow run]({run_url})")
        return "\n".join(lines)

    score = head["statistics"]["score"]
    lines.append("| | Score |")
    lines.append("|---|---|")
    lines.append(f"| This PR | **{score:.2f}/10** |")
    if base is not None:
        base_score = base["statistics"]["score"]
        delta = score - base_score
        trend = "no change" if abs(delta) < 0.005 else f"{delta:+.2f}"
        lines.append(f"| Base branch | {base_score:.2f}/10 |")
        lines.append(f"| Change | {trend} |")
    lines.append("")

    counts = head["statistics"]["messageTypeCount"]
    summary = ", ".join(
        f"{counts.get(kind, 0)} {kind}"
        for kind in ("fatal", "error", "warning", "refactor", "convention", "info")
    )
    lines += [f"Issues in `src/`: {summary}.", ""]

    added = new_issues(head, base)
    label = "New issues introduced by this PR" if base is not None else "Issues"
    if added:
        lines.append(f"<details><summary>{label}: {len(added)}</summary>")
        lines.append("")
        lines += [format_issue(m) for m in added[:MAX_LISTED]]
        if len(added) > MAX_LISTED:
            lines.append(f"- ...and {len(added) - MAX_LISTED} more (see the workflow logs)")
        lines += ["", "</details>", ""]
    else:
        lines += [f"{label}: none.", ""]

    footer = "Configured in `pyproject.toml` under `[tool.pylint]`."
    if run_url:
        footer += f" [Workflow run]({run_url})"
    lines.append(footer)
    return "\n".join(lines)


def main() -> None:
    """Parse arguments and print the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--run-url", default="")
    args = parser.parse_args()
    print(build_body(load_report(args.head), load_report(args.base), args.run_url))


if __name__ == "__main__":
    main()
