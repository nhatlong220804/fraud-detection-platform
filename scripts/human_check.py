"""Flag prose that reads like generated filler instead of a person's notes.

Not a style police: it catches the handful of tells that make a reviewer think
"AI wrote this" before they read the content.

Usage:
    python scripts/human_check.py            # markdown + last 10 commits
    python scripts/human_check.py --staged   # only files staged for commit
"""

from __future__ import annotations

import argparse
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GIT = shutil.which("git") or str(Path.home() / "tools" / "PortableGit" / "cmd" / "git.exe")

BANNED = [
    "comprehensive",
    "robust solution",
    "seamless",
    "leverage",
    "cutting-edge",
    "in today's",
    "delve into",
    "furthermore",
    "moreover",
    "in conclusion",
    "game-chang",
    "unlock the power",
    "it is important to note",
]

EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def markdown_files(staged: bool) -> list[Path]:
    if staged:
        result = subprocess.run(
            [GIT, "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        names = [line for line in result.stdout.splitlines() if line.endswith(".md")]
        return [ROOT / name for name in names if (ROOT / name).exists()]
    return [
        path
        for path in ROOT.rglob("*.md")
        if ".venv" not in path.parts and ".git" not in path.parts
    ]


def check_prose(path: Path) -> list[str]:
    findings: list[str] = []
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    lowered = text.lower()

    for phrase in BANNED:
        count = lowered.count(phrase)
        if count:
            findings.append(f"{path.name}: '{phrase}' x{count}")

    dashes = text.count("—")
    if dashes > 8:
        findings.append(f"{path.name}: {dashes} em dashes (use commas and full stops)")

    bold = text.count("**") // 2
    if lines and bold * 100 / len(lines) > 12:
        findings.append(f"{path.name}: {bold} bold spans across {len(lines)} lines")

    findings.extend(check_uniform_bullets(path, lines))
    return findings


def check_uniform_bullets(path: Path, lines: list[str]) -> list[str]:
    """Sections whose bullets are all the same length read as templated."""
    findings: list[str] = []
    block: list[int] = []
    for line in lines + [""]:
        if line.startswith("- "):
            block.append(len(line))
        elif block:
            if len(block) >= 3 and statistics.pstdev(block) < 6:
                findings.append(
                    f"{path.name}: {len(block)} bullets of near-identical length "
                    f"(sd {statistics.pstdev(block):.1f})"
                )
            block = []
    return findings


def check_commits(limit: int = 10) -> list[str]:
    result = subprocess.run(
        [GIT, "log", f"-{limit}", "--pretty=%s"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    findings = []
    for message in result.stdout.splitlines():
        if EMOJI.search(message):
            findings.append(f"commit has emoji: {message[:60]}")
        if len(message) > 72:
            findings.append(f"commit over 72 chars: {message[:60]}...")
    return findings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args()

    findings: list[str] = []
    for path in markdown_files(args.staged):
        findings.extend(check_prose(path))
    findings.extend(check_commits())

    if not findings:
        print("human check: clean")
        return

    print("human check: read these before pushing\n")
    for finding in findings:
        print(f"  - {finding}")
    print(f"\n{len(findings)} finding(s). Fix the ones that are real; ignore the rest.")

    hard = sum(1 for f in findings if "commit has emoji" in f)
    sys.exit(1 if hard else 0)


if __name__ == "__main__":
    main()
