#!/usr/bin/env python3
"""Fill the GitHub owner and the Hugging Face namespace into the release documents.

The documents carry three placeholders until the repositories are public:

    GITHUB_OWNER   GitHub user or organization that owns ``llm-peft-quant-lab``
    HF_NAMESPACE   Hub user or organization that owns the three adapter repositories
    <namespace>    the same Hub namespace, in the quickstart of the model cards

They are replaced in place in

    README.md, docs/REPRODUCTION.md, pyproject.toml    (this repository)
    */README.md                                       (``--hf-release-dir``)

Usage::

    python scripts/configure_release_namespace.py --github-owner alice --hf-namespace alice \\
        --hf-release-dir ../llm-peft-quant-lab-hf-release --dry-run
    python scripts/configure_release_namespace.py --github-owner alice --hf-namespace alice \\
        --hf-release-dir ../llm-peft-quant-lab-hf-release --write-manifest

The substitution is anchored on the repository and adapter names, so running the script again
with the same values changes nothing, and running it with new values overwrites the old ones.
Every target is read and rewritten in memory before the first file is written, and a
placeholder that cannot be substituted aborts the run without touching anything.
``--write-manifest`` rebuilds ``MANIFEST.json`` afterwards with ``verify_hf_packages.py
--write-manifest``; do this whenever a model card changed, because the manifest records the
SHA256 of each ``README.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import os
import re
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HF_RELEASE_DIR = REPO_ROOT.parent / "llm-peft-quant-lab-hf-release"
MANIFEST_SCRIPT = "verify_hf_packages.py"

REPO_NAME = "llm-peft-quant-lab"
ADAPTER_NAME = r"qwen2\.5-3b-gsm8k-[a-z0-9-]+"
REPO_TARGETS = ("README.md", "docs/REPRODUCTION.md", "pyproject.toml")

# The owner is the path segment between "https://github.com/" and the repository name.
GITHUB_OWNER_RE = re.compile(rf"(?<=https://github\.com/)[A-Za-z0-9_-]+(?=/{REPO_NAME}\b)")
# The namespace is the path segment before an adapter name: after "huggingface.co/" in a Hub
# URL, or as a bare "<namespace>/<adapter>" in a shell or Python example (not inside a relative
# filesystem path such as "results/train/<adapter>").
HF_NAMESPACE_RE = re.compile(
    rf"(?:(?<=huggingface\.co/)|(?<![A-Za-z0-9_.<>/-]))(?:<namespace>|[A-Za-z0-9_.-]+)(?=/{ADAPTER_NAME})"
)
LEFTOVER_RE = re.compile(r"GITHUB_OWNER|HF_NAMESPACE|<namespace>")

# GitHub logins and Hub names: alphanumeric, may contain "-" (and "_" on the Hub), and cannot
# start or end with a hyphen. The Hub rule is the one publish_to_hf.py enforces.
GITHUB_OWNER_VALUE_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
HF_NAMESPACE_VALUE_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-_]{0,126}[A-Za-z0-9])?$")
STILL_A_PLACEHOLDER = {"GITHUB_OWNER", "HF_NAMESPACE", "<NAMESPACE>", "OWNER", "NAMESPACE", "NS"}


class ReleaseConfigError(Exception):
    """A release cannot be configured; nothing has been written."""


@dataclass
class FilePlan:
    """One target file before and after substitution."""

    path: Path
    label: str
    before: str
    after: str
    changes: dict[str, tuple[str, int]]  # replaced text -> (new value, number of occurrences)

    @property
    def changed(self) -> bool:
        return self.before != self.after

    @property
    def substitutions(self) -> dict[str, tuple[str, int]]:
        """``changes`` reduced to the occurrences whose text actually differs."""
        return {old: change for old, change in self.changes.items() if old != change[0]}


def substitute(text: str, github_owner: str, hf_namespace: str) -> tuple[str, dict[str, tuple[str, int]]]:
    """Return ``text`` with both placeholders replaced, and what was replaced how often."""
    changes: dict[str, tuple[str, int]] = {}

    def replace(pattern: re.Pattern, value: str, block: str) -> str:
        def substitution(match: re.Match) -> str:
            _, count = changes.get(match.group(0), (value, 0))
            changes[match.group(0)] = (value, count + 1)
            return value

        return pattern.sub(substitution, block)

    text = replace(GITHUB_OWNER_RE, github_owner, text)
    text = replace(HF_NAMESPACE_RE, hf_namespace, text)
    return text, changes


def leftover_placeholders(text: str) -> list[int]:
    """Line numbers that still contain a placeholder."""
    return [number for number, line in enumerate(text.splitlines(), 1) if LEFTOVER_RE.search(line)]


def plan(repo_dir: Path, hf_release_dir: Path, github_owner: str, hf_namespace: str) -> list[FilePlan]:
    """Rewrite every target in memory. Raises before anything is written if a target is missing,
    unreadable, or still contains a placeholder after substitution."""
    cards = sorted(hf_release_dir.glob("*/README.md")) if hf_release_dir.is_dir() else []
    if not cards:
        raise ReleaseConfigError(f"no model cards (*/README.md) under {hf_release_dir}")
    targets = [(repo_dir / relative, relative) for relative in REPO_TARGETS]
    targets += [(card, f"{hf_release_dir.name}/{card.parent.name}/README.md") for card in cards]

    missing = [str(path) for path, _ in targets if not path.is_file()]
    if missing:
        raise ReleaseConfigError("missing target file(s):\n  " + "\n  ".join(missing))

    plans = []
    for path, label in targets:
        try:
            before = path.read_bytes().decode("utf-8")  # bytes: no newline translation
        except UnicodeDecodeError as exc:
            raise ReleaseConfigError(f"{label} is not UTF-8: {exc}") from exc
        after, changes = substitute(before, github_owner, hf_namespace)
        plans.append(FilePlan(path, label, before, after, changes))

    stuck = [f"{item.label}:{number}" for item in plans for number in leftover_placeholders(item.after)]
    if stuck:
        raise ReleaseConfigError(
            "placeholder(s) outside the supported contexts were left untouched:\n  "
            + "\n  ".join(stuck)
            + "\nGITHUB_OWNER must follow https://github.com/, and a namespace must directly "
            f"precede /{ADAPTER_NAME}."
        )
    return plans


def write_atomically(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` through a temporary file in the same directory."""
    mode = stat.S_IMODE(path.stat().st_mode)
    descriptor, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def regenerate_manifest(hf_release_dir: Path) -> int:
    """Run ``verify_hf_packages.py --write-manifest``; returns its exit code."""
    print(f"\nRebuilding MANIFEST.json: python {MANIFEST_SCRIPT} --write-manifest\n")
    command = [sys.executable, str(hf_release_dir / MANIFEST_SCRIPT), "--write-manifest"]
    return subprocess.run(command, cwd=str(hf_release_dir)).returncode


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fill the GitHub owner and the Hugging Face namespace into the release documents."
    )
    parser.add_argument("--github-owner", required=True,
                        help="GitHub user or organization that owns llm-peft-quant-lab")
    parser.add_argument("--hf-namespace", required=True,
                        help="Hub user or organization that will own the adapter repositories")
    parser.add_argument("--hf-release-dir", default=str(DEFAULT_HF_RELEASE_DIR),
                        help="directory holding the adapter packages (default: sibling of this repository)")
    parser.add_argument("--dry-run", action="store_true", help="report what would change and write nothing")
    parser.add_argument("--write-manifest", action="store_true",
                        help="after writing, rebuild MANIFEST.json with verify_hf_packages.py --write-manifest")
    args = parser.parse_args(argv)

    for flag, value, pattern in (
        ("--github-owner", args.github_owner, GITHUB_OWNER_VALUE_RE),
        ("--hf-namespace", args.hf_namespace, HF_NAMESPACE_VALUE_RE),
    ):
        if value.upper() in STILL_A_PLACEHOLDER:
            parser.error(f"{flag} is still a placeholder: {value!r}")
        if not pattern.match(value):
            parser.error(f"{flag} does not look like a real name: {value!r}")
    return args


def describe(plans: list[FilePlan], dry_run: bool) -> None:
    for item in plans:
        if not item.changed:
            print(f"  {item.label}: already configured, unchanged")
            continue
        summary = "; ".join(f"{old} -> {new} x{count}" for old, (new, count) in item.substitutions.items())
        print(f"  {item.label}: {summary}")
    substitutions = sum(count for item in plans for (_, count) in item.substitutions.values())
    changed = sum(1 for item in plans if item.changed)
    verb = "to substitute" if dry_run else "substituted"
    print(f"\n{len(plans)} files checked, {changed} changed, {substitutions} {verb}.")

    if dry_run:
        for item in plans:
            if item.changed:
                print("".join(difflib.unified_diff(
                    item.before.splitlines(keepends=True), item.after.splitlines(keepends=True),
                    fromfile=item.label, tofile=item.label, n=0,
                )))


def main(argv: list[str] | None = None, repo_dir: Path = REPO_ROOT) -> int:
    args = parse_args(argv)
    hf_release_dir = Path(args.hf_release_dir).resolve()

    try:
        if args.write_manifest and not (hf_release_dir / MANIFEST_SCRIPT).is_file():
            raise ReleaseConfigError(f"{hf_release_dir / MANIFEST_SCRIPT} not found; cannot --write-manifest")
        plans = plan(Path(repo_dir).resolve(), hf_release_dir, args.github_owner, args.hf_namespace)
    except ReleaseConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print("DRY RUN: nothing is written.\n")
    describe(plans, args.dry_run)
    if args.dry_run:
        if args.write_manifest:
            print(f"\nWould then run: python {MANIFEST_SCRIPT} --write-manifest")
        return 0

    for item in plans:
        if item.changed:
            write_atomically(item.path, item.after)

    if args.write_manifest:
        code = regenerate_manifest(hf_release_dir)
        if code:
            print(f"\nerror: {MANIFEST_SCRIPT} exited with code {code}; MANIFEST.json may be stale.",
                  file=sys.stderr)
        return code
    if any(item.changed for item in plans if hf_release_dir in item.path.parents):
        print(f"\nWARNING: model cards changed, so MANIFEST.json is stale. Run\n"
              f"    python {MANIFEST_SCRIPT} --write-manifest\n"
              f"in {hf_release_dir} before publishing.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
