"""Deterministic repository context for the reproducer agent.

The reproducer used to be written from the issue text alone: the model had to
guess module names, import paths and API signatures, and could only assert the
one path it happened to imagine.  That is the root cause of the false positives
measured on lite30 -- a patch that fixes the single path the script asserts
looks like a fix even when the rest of the issue is untouched.

This module gives the model a *map* of the checkout instead of a guess:

  * the top-level layout and the importable packages (which directory ``import
    pkg`` actually resolves to),
  * where the identifiers the issue mentions are defined, with file and line,
  * a short excerpt of the file that looks most relevant.

Everything is derived from the checkout with ``git grep`` and plain file reads.
No model call, no network, no writes: the same tree always yields the same
text, which keeps the reproducer prompt reproducible and makes the change
measurable instead of another source of sampling noise.

Nothing here is allowed to raise.  A checkout in an unexpected state degrades
to an empty context, and the caller falls back to the old blind prompt.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

#: Directories that never carry the code the issue is about.  Skipping them
#: matters for layout legibility, not for correctness -- the grep below is
#: scoped to tracked files anyway.
_SKIP_NAMES = {
    ".git",
    ".github",
    ".tox",
    ".venv",
    ".eggs",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    "site-packages",
    ".mypy_cache",
    ".pytest_cache",
    ".idea",
    ".vscode",
}

#: Layout is a hint, not an inventory.
_MAX_LAYOUT_ENTRIES = 32

#: Symbols: enough to cover a multi-symbol issue, few enough to keep the grep
#: and the prompt small.
_MAX_SYMBOLS = 28
_MAX_HITS = 34
_MAX_HITS_PER_FILE = 4
_HIT_LINE_CHARS = 150

#: Changelogs mention every public name the project ever shipped, so a grep for
#: ``Media`` returns a hundred irrelevant lines from them.  Real code wins.
_DOC_SUFFIXES = (".rst", ".md", ".txt", ".po", ".pot", ".html")
_NOISE_NAMES = ("changes", "changelog", "history", "news", "authors", "releases")
_MAX_DOC_HITS = 6

#: One excerpt, centred on the first hit.
_MAX_EXCERPT_FILES = 2
_EXCERPT_RADIUS = 18

#: python keywords, builtins and prose words that would match everywhere.
_STOPWORDS = {
    "self",
    "none",
    "true",
    "false",
    "print",
    "import",
    "return",
    "raise",
    "value",
    "error",
    "example",
    "issue",
    "expected",
    "actual",
    "output",
    "input",
    "result",
    "should",
    "would",
    "function",
    "method",
    "class",
    "object",
    "version",
    "python",
    "python3",
    "pip",
    "setup",
    "install",
    "test",
    "tests",
    "code",
    "file",
    "line",
    "list",
    "dict",
    "str",
    "int",
    "len",
    "type",
    "args",
    "kwargs",
    "assert",
    "except",
    "traceback",
    "message",
    "warning",
    "the",
    "and",
    "for",
    "with",
    "from",
    "this",
    "that",
    "when",
    "have",
    "will",
    "not",
    "any",
    "all",
}

#: ``Foo.bar`` / ``pkg.module.func``: dotted references are the strongest
#: signal, they name something that must exist somewhere in the tree.
_DOTTED = re.compile(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b")
#: A bare capitalised word: class names are usually spelled without an inner
#: capital (``Media``), so camel-case alone misses most of them.
_CAPITALISED = re.compile(r"\b([A-Z][a-z]{3,})\b")
#: Anything that looks like an exception class the code could raise.
_EXC = re.compile(r"\b([A-Z]\w*(?:Error|Exception|Warning))\b")
#: CamelCase identifiers, typically classes.
_CAMEL = re.compile(r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+)\b")
#: Identifier directly followed by ``(``: a callable the issue exercises.
_CALL = re.compile(r"\b([a-z_]\w{3,})\s*\(")
#: Markdown inline code: the issue author pointing at an API on purpose.
_BACKTICK = re.compile(r"`([^`\n]{2,80})`")
#: Definition sites -- a hit here tells the model where to import from.
_DEF = re.compile(r"^\s*(?:async\s+)?(?:class|def)\s+([A-Za-z_]\w*)")


def _run_git(project_path: str, args: list[str], timeout: float = 25.0) -> str:
    """``git`` in ``project_path``, empty string on any failure."""
    try:
        proc = subprocess.run(
            ["git", "-C", project_path, *args],
            capture_output=True,
            encoding="utf-8",
            # Some checkouts carry latin-1 source files (django ships a few);
            # decoding must not be what decides whether context is available.
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError, ValueError):
        return ""
    if proc.returncode != 0:
        return ""
    return proc.stdout or ""


def repo_layout(project_path: str) -> str:
    """Top-level entries of the checkout, directories first."""
    try:
        entries = []
        for entry in os.scandir(project_path):
            name = entry.name
            if name in _SKIP_NAMES or name.startswith("."):
                continue
            entries.append(name + "/" if entry.is_dir() else name)
    except OSError:
        return ""
    dirs = sorted(e for e in entries if e.endswith("/"))
    files = sorted(e for e in entries if not e.endswith("/"))
    listed = (dirs + files)[:_MAX_LAYOUT_ENTRIES]
    more = len(dirs) + len(files) - len(listed)
    out = " ".join(listed)
    if more > 0:
        out += f" (+{more} more)"
    return out


def importable_packages(project_path: str) -> list[str]:
    """Directories that look like the top of an importable package.

    A directory qualifies when it holds an ``__init__.py`` and lives at depth 1,
    or under ``src/``/``lib/`` -- the three layouts SWE-bench checkouts use.
    """
    found: list[str] = []
    try:
        for depth_one in sorted(os.scandir(project_path), key=lambda e: e.name):
            if not depth_one.is_dir() or depth_one.name in _SKIP_NAMES:
                continue
            if depth_one.name.startswith("."):
                continue
            if os.path.isfile(os.path.join(depth_one.path, "__init__.py")):
                found.append(depth_one.name)
                continue
            if depth_one.name in ("src", "lib"):
                try:
                    for child in sorted(os.scandir(depth_one.path), key=lambda e: e.name):
                        if child.is_dir() and os.path.isfile(
                            os.path.join(child.path, "__init__.py")
                        ):
                            found.append(f"{depth_one.name}/{child.name}")
                except OSError:
                    continue
    except OSError:
        return found
    return found


def issue_symbols(issue: str) -> list[str]:
    """Identifiers the issue names, best signal first.

    Order matters: the grep below is truncated, so dotted references and
    exception classes must come before generic camel-case words.
    """
    scores: dict[str, int] = {}

    def add(token: str, weight: int) -> None:
        token = token.strip().strip(".,;:()[]{}\"'")
        if not token or len(token) < 3 or len(token) > 60:
            return
        # Dunders are implemented by hundreds of classes; grepping ``__repr__``
        # returns the whole tree and says nothing about this issue.
        if token.startswith("__") and token.endswith("__"):
            return
        if token.lower() in _STOPWORDS:
            return
        if not re.match(r"^[A-Za-z_][\w.]*$", token):
            return
        if token.islower() and "_" not in token and len(token) < 5:
            return
        scores[token] = max(scores.get(token, 0), weight)

    for match in _BACKTICK.finditer(issue):
        chunk = match.group(1).strip()
        if re.match(r"^[A-Za-z_][\w.]*$", chunk):
            add(chunk, 10)
        for dotted in _DOTTED.findall(chunk):
            add(dotted, 9)

    for match in _DOTTED.finditer(issue):
        add(match.group(0), 9)
    for match in _EXC.finditer(issue):
        add(match.group(1), 8)
    for match in _CAMEL.finditer(issue):
        add(match.group(1), 6)
    for match in _CAPITALISED.finditer(issue):
        add(match.group(1), 5)
    for match in _CALL.finditer(issue):
        add(match.group(1), 4)

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [tok for tok, _ in ranked[:_MAX_SYMBOLS]]


def symbol_hits(project_path: str, symbols: list[str]) -> list[tuple[str, int, str]]:
    """``(path, line, text)`` for the tracked files mentioning ``symbols``.

    One ``git grep`` for the whole list: the per-symbol version spends a
    process launch each, which dominates the cost on the larger checkouts.
    """
    if not symbols:
        return []
    pattern_file = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".patterns", delete=False, encoding="utf-8"
        ) as handle:
            handle.write("\n".join(symbols) + "\n")
            pattern_file = handle.name
        out = _run_git(
            project_path,
            ["grep", "-n", "-I", "-F", "-f", pattern_file, "--", "."],
        )
    except OSError:
        return []
    finally:
        if pattern_file and os.path.isfile(pattern_file):
            try:
                os.unlink(pattern_file)
            except OSError:
                pass

    hits: list[tuple[str, int, str]] = []
    seen: set[tuple[str, int]] = set()
    for raw in out.splitlines():
        parts = raw.split(":", 2)
        if len(parts) != 3:
            continue
        path, lineno, text = parts
        path = path[2:] if path.startswith("./") else path
        try:
            line = int(lineno)
        except ValueError:
            continue
        if (path, line) in seen:
            continue
        seen.add((path, line))
        text = text.strip()[:_HIT_LINE_CHARS]
        if not text:
            continue
        hits.append((path, line, text))
    return hits


def _is_doc(path: str) -> bool:
    lower = path.lower()
    if lower.endswith(_DOC_SUFFIXES):
        return True
    return any(name in lower for name in _NOISE_NAMES)


def _is_test(path: str) -> bool:
    return bool(re.search(r"(^|/)(tests?|testing)/|(^|/)test_\w*\.py$", path))


def _rank_hits(
    hits: list[tuple[str, int, str]], symbols: list[str], limit: int
) -> list[int]:
    """Indices of ``hits`` worth showing: definitions in real code first.

    Files that define several of the issue's names are the files the issue is
    about, so the per-file definition count outranks the individual hit.
    """
    symbol_leaves = {s.rsplit(".", 1)[-1].lower() for s in symbols}

    defined_in: dict[str, set[str]] = {}
    for path, _line, text in hits:
        match = _DEF.match(text)
        if match and match.group(1).lower() in symbol_leaves:
            defined_in.setdefault(path, set()).add(match.group(1).lower())

    def weight(index: int) -> tuple[int, int, int, int]:
        path, _line, text = hits[index]
        match = _DEF.match(text)
        is_def = 1 if match and match.group(1).lower() in symbol_leaves else 0
        return (
            2 if _is_doc(path) else (1 if _is_test(path) else 0),
            -is_def,
            -len(defined_in.get(path, ())),
            len(path),
        )

    order = sorted(range(len(hits)), key=lambda i: weight(i))

    # A file that mentions the name forty times would otherwise fill the whole
    # listing; four lines are enough to recognise it and the rest of the budget
    # is spent on other files.
    picked: list[int] = []
    per_file: dict[str, int] = {}
    for index in order:
        path = hits[index][0]
        if per_file.get(path, 0) >= _MAX_HITS_PER_FILE:
            continue
        per_file[path] = per_file.get(path, 0) + 1
        picked.append(index)
        if len(picked) >= limit:
            break
    return picked


def _excerpt(project_path: str, path: str, line: int) -> str:
    full = Path(project_path, path)
    try:
        if full.stat().st_size > 400_000:
            return ""
        lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    if not lines:
        return ""
    start = max(0, line - 1 - _EXCERPT_RADIUS)
    end = min(len(lines), line + _EXCERPT_RADIUS)
    body = "\n".join(f"{i + 1:5d}| {lines[i]}" for i in range(start, end))
    return f"--- {path} (lines {start + 1}-{end}) ---\n{body}"


def build_context(project_path: str, issue: str, max_chars: int = 9000) -> str:
    """Repository context for the reproducer prompt, or ``""`` on failure."""
    if not project_path or not os.path.isdir(project_path):
        return ""
    try:
        sections: list[str] = []

        layout = repo_layout(project_path)
        if layout:
            sections.append("Repository layout (top level):\n" + layout)

        packages = importable_packages(project_path)
        if packages:
            sections.append(
                "Importable packages found in the checkout "
                "(``import <name>`` resolves to this directory):\n"
                + ", ".join(packages)
            )

        symbols = issue_symbols(issue)
        # Only the leaf name is searched: ``a.b.c`` is written three separate
        # ways in the tree (definition, import, call), the leaf catches all.
        searches = sorted({s.rsplit(".", 1)[-1] for s in symbols})
        hits = symbol_hits(project_path, searches) if searches else []

        if hits:
            primary = [h for h in hits if not _is_doc(h[0]) and not _is_test(h[0])]
            secondary = [h for h in hits if not _is_doc(h[0]) and _is_test(h[0])]
            docs = [h for h in hits if _is_doc(h[0])]

            picked = _rank_hits(primary, symbols, _MAX_HITS)
            if len(picked) < _MAX_HITS:
                picked += [
                    len(primary) + i
                    for i in _rank_hits(
                        secondary, symbols, _MAX_HITS - len(picked)
                    )
                ]
            if len(picked) < _MAX_HITS:
                picked += [
                    len(primary) + len(secondary) + i
                    for i in _rank_hits(
                        docs, symbols, min(_MAX_DOC_HITS, _MAX_HITS - len(picked))
                    )
                ]
            ranking = primary + secondary + docs
            shown = "\n".join(
                f"{ranking[i][0]}:{ranking[i][1]}: {ranking[i][2]}" for i in picked
            )
            sections.append(
                "Where the names used in the issue appear (definitions first):\n"
                + shown
            )

            # The excerpt has to come from real, non-test code: a changelog line
            # or a test fixture tells the model nothing about the API shape.
            excerpted: list[str] = []
            seen_paths: set[str] = set()
            for i in picked:
                if len(excerpted) >= _MAX_EXCERPT_FILES:
                    break
                path, line, _text = ranking[i]
                if path in seen_paths or _is_doc(path) or _is_test(path):
                    continue
                text = _excerpt(project_path, path, line)
                if text:
                    seen_paths.add(path)
                    excerpted.append(text)
            if excerpted:
                sections.append("Excerpt:\n" + "\n\n".join(excerpted))

        context = "\n\n".join(sections).strip()
        if len(context) > max_chars:
            context = context[:max_chars].rsplit("\n", 1)[0] + "\n[... trimmed ...]"
        return context
    except Exception:  # noqa: BLE001 -- context is best effort, never fatal
        return ""
