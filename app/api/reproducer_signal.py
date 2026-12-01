"""Tell apart "the patch is wrong" from "the reproducer is broken", and
recover the source code that the traceback points at.

Why this module exists
----------------------
Measured on the first 36 instances of the ``acr_repograph_fix_v4`` run
(29 judging rounds), the rewrite loop failed to change a single submitted
patch, and two distinct causes accounted for it:

1. **The failure signal was contaminated by defects in the reproducer.**
   12/29 rounds ended with the innermost traceback frame inside the
   reproducer script itself.  For ``scikit-learn-13439`` the reproducer
   asserted that a hardcoded ``/tmp/sklearn/pipeline.py`` exists -- no source
   patch can ever satisfy that, yet the agent spent three rounds and 44k
   tokens "fixing" a path.  A ``returncode != 0`` is therefore not evidence
   that the patch is wrong; it has to be attributed first.

2. **The rewrite could only re-emit code the first retrieval happened to
   include.**  ``django-11019`` needed an import added at the top of
   ``widgets.py``; that region was never retrieved, so the model produced a
   byte-identical patch three times while its prose correctly diagnosed the
   missing import.  ``PatchAgent._write_patch`` rebuilds the thread from the
   *initial* code context, so a fix outside that context is unreachable.
   Reading the file back from the (already checked out) project and handing
   over the relevant lines is what makes the loop able to progress.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from app.data_structures import ReproResult

#: Traceback frame header, in either of the two shapes that show up here.
#:
#: * CPython's own printer: ``File "x.py", line 12, in func``
#: * the helper SWE-bench reproducers copy around, which pulls the frames out of
#:   ``e.__traceback__`` and prints the location on its own line::
#:
#:       File "/tmp/reproducer-abc.py"
#:         86: main()
#:
#: Only the first shape was recognised originally, so every reproducer using
#: that helper looked like it had no traceback at all: the judge saw
#: ``no-traceback``, injected no source context, and could not attribute the
#: failure to the project.  Seven of the thirty lite30 instances use it --
#: including ``django-11019``, whose reproducer does fail on the real issue
#: (``MediaOrderConflictWarning``) but was treated as unattributable.
_FRAME = re.compile(
    r'File "([^"]+)"'
    r"(?:, line (\d+)(?:, in ([^\n]*))?"
    r"|\s*\n\s*(\d+):[ \t]*([^\n]*))"
)

#: ``NameError: name 'x' is not defined`` (last line of a traceback).
_EXC = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit))\s*:\s*(.*)$", re.M)

#: ACR executes the reproducer as ``/tmp/reproducer-<rand>.py``; the copies it
#: keeps next to the patches are ``reproducer_1.py``.
_REPRODUCER_NAME = re.compile(r"^reproducer[-_].*\.py$")

#: Errors that mean "the test file itself is broken".  A source patch cannot
#: make a ``NameError`` inside the test go away (it can only do so if the name
#: comes from the project, in which case the innermost frame is a project file
#: and this rule does not fire).
_BINDING_ERRORS = {
    "NameError",
    "UnboundLocalError",
    "SyntaxError",
    "IndentationError",
    "TabError",
}

_IMPORT_ERRORS = {"ImportError", "ModuleNotFoundError"}

#: Assertions that check the *environment* instead of the behaviour under test.
_GUARD_PATTERNS = (
    re.compile(r"could not find [^\n]*\.py", re.I),
    re.compile(r"assert\s+os\.path\.exists", re.I),
    re.compile(r"no such file or directory", re.I),
    re.compile(r"cannot find [^\n]*\.py", re.I),
)

KIND_OK = "ok"
KIND_BUG = "bug"
KIND_INVALID = "reproducer-invalid"
KIND_NO_TRACEBACK = "no-traceback"
KIND_NO_RESULT = "no-result"


@dataclass
class Signal:
    """Attribution of one reproducer run."""

    kind: str
    valid: bool
    reason: str = ""
    exception: str = ""
    message: str = ""
    inner_path: str = ""
    inner_line: int = 0
    in_reproducer: bool = False
    in_project: bool = False

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "valid": self.valid,
            "reason": self.reason,
            "exception": self.exception,
            "message": self.message,
            "inner_path": self.inner_path,
            "inner_line": self.inner_line,
            "in_reproducer": self.in_reproducer,
            "in_project": self.in_project,
        }


@dataclass
class CodeHit:
    """A traceback frame that lands inside the checked-out project."""

    path: str  # relative to the project root
    line: int
    func: str = ""

    def key(self) -> tuple[str, int]:
        return (self.path, self.line)


def _strip_module(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def _is_reproducer_path(path: str) -> bool:
    return bool(_REPRODUCER_NAME.match(os.path.basename(path)))


def _under(path: str, root: str) -> bool:
    if not root:
        return False
    try:
        return os.path.commonpath([os.path.realpath(path), root]) == root
    except (ValueError, OSError):
        return False


def _frames(stderr: str) -> list[tuple[str, int, str]]:
    out: list[tuple[str, int, str]] = []
    for m in _FRAME.finditer(stderr or ""):
        path = m.group(1)
        if m.group(2) is not None:
            out.append((path, int(m.group(2)), (m.group(3) or "").strip()))
        else:
            out.append((path, int(m.group(4)), (m.group(5) or "").strip()))
    return out


def _last_exception(stderr: str) -> tuple[str, str]:
    matches = list(_EXC.finditer(stderr or ""))
    if not matches:
        return "", ""
    last = matches[-1]
    return _strip_module(last.group(1)), last.group(2).strip()


def classify(result: ReproResult | None, project_path: str) -> Signal:
    """Attribute a reproducer run to the patch, the project, or the test."""
    if result is None:
        # The patch never ran (e.g. ``git apply`` failed).  That is a failed
        # attempt, not a broken reproducer, so the loop should continue.
        return Signal(kind=KIND_NO_RESULT, valid=True)

    if result.returncode == 0:
        return Signal(kind=KIND_OK, valid=True)

    root = os.path.realpath(project_path) if project_path else ""
    stderr = result.stderr or ""
    frames = _frames(stderr)
    exception, message = _last_exception(stderr)

    if not frames:
        # Harnesses that print a summary instead of a traceback (pytest,
        # unittest).  Do not guess; let the loop try again.
        return Signal(
            kind=KIND_NO_TRACEBACK,
            valid=True,
            exception=exception,
            message=message,
        )

    inner_path, inner_line, inner_func = frames[-1]
    in_repro = _is_reproducer_path(inner_path) and not _under(inner_path, root)
    in_project = _under(inner_path, root)
    base = Signal(
        kind=KIND_BUG,
        valid=True,
        exception=exception,
        message=message,
        inner_path=inner_path,
        inner_line=inner_line,
        in_reproducer=in_repro,
        in_project=in_project,
    )

    if in_repro:
        if exception in _BINDING_ERRORS:
            base.kind = KIND_INVALID
            base.valid = False
            base.reason = f"reproducer-raises-{exception}"
            return base
        if exception in _IMPORT_ERRORS:
            base.kind = KIND_INVALID
            base.valid = False
            base.reason = f"reproducer-import-fails-{exception}"
            return base
        if exception == "FileNotFoundError":
            base.kind = KIND_INVALID
            base.valid = False
            base.reason = "reproducer-path-missing"
            return base
        for pattern in _GUARD_PATTERNS:
            if pattern.search(message) or pattern.search(stderr):
                base.kind = KIND_INVALID
                base.valid = False
                base.reason = "reproducer-guard-fails"
                return base

    return base


def code_hits(
    result: ReproResult | None, project_path: str, limit: int = 4
) -> list[CodeHit]:
    """Traceback frames that point into the project, innermost first."""
    if result is None or not project_path:
        return []
    root = os.path.realpath(project_path)
    hits: list[CodeHit] = []
    seen: set[tuple[str, int]] = set()

    for path, line, func in reversed(_frames(result.stderr or "")):
        candidate = path if os.path.isabs(path) else os.path.join(root, path)
        if not _under(candidate, root):
            continue
        real = os.path.realpath(candidate)
        rel = os.path.relpath(real, root)
        if rel.startswith(".."):
            continue
        if not os.path.isfile(real):
            continue
        hit = CodeHit(path=rel, line=line, func=func)
        if hit.key() in seen:
            continue
        seen.add(hit.key())
        hits.append(hit)
        if len(hits) >= limit:
            break
    return hits


def _read_lines(path: str) -> list[str]:
    try:
        return Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return []


def render_context(
    result: ReproResult | None,
    project_path: str,
    *,
    budget: int = 6000,
    radius: int = 22,
    head: int = 30,
    max_files: int = 3,
) -> str:
    """Verbatim source around the failure, for the rewrite prompt.

    Only ever emitted when at least one frame lands inside the project: a
    traceback that points at the reproducer tells us nothing about which
    project file to open.
    """
    hits = code_hits(result, project_path, limit=max_files)
    if not hits:
        return ""

    root = os.path.realpath(project_path)
    blocks: list[str] = []
    used = 0

    for hit in hits:
        lines = _read_lines(os.path.join(root, hit.path))
        if not lines:
            continue
        total = len(lines)
        spans: list[tuple[int, int, str]] = []

        if hit.line > head + radius:
            spans.append((1, min(head, total), "file head, where imports live"))

        lo = max(1, hit.line - radius)
        hi = min(total, hit.line + radius)
        if 1 <= hit.line <= total:
            spans.append((lo, hi, f"around line {hit.line}"))
        else:
            spans.append((lo, hi, f"near line {hit.line} (reported line is out of range)"))

        for lo, hi, label in spans:
            snippet = "\n".join(lines[lo - 1 : hi])
            block = (
                f"----- {hit.path}  lines {lo}-{hi} ({label}) -----\n"
                f"```\n{snippet}\n```\n"
            )
            if used + len(block) > budget:
                return "\n".join(blocks)
            blocks.append(block)
            used += len(block)

    return "\n".join(blocks)


def describe(signal: Signal) -> str:
    """One-line summary for the log."""
    if signal.kind == KIND_INVALID:
        return (
            f"reproducer-invalid ({signal.reason}); innermost frame "
            f"{signal.inner_path}:{signal.inner_line} is inside the test itself"
        )
    if signal.kind == KIND_OK:
        return "ok"
    return f"{signal.kind} ({signal.exception or 'no exception'})"
