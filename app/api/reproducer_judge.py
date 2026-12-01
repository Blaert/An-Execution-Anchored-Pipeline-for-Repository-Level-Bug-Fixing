"""Reproducer-as-judge: let the reproducer's exit code drive patch repair.

Why this module exists
----------------------
ACR already ships a "run the reproducer, then iterate on the patch" loop in
``app/api/review_manage.py::ReviewManager.generator``.  That loop is not usable
here for two independent reasons:

1. It is gated on ``config.reproduce_and_review``, which also switches on
   ``SweTask.setup_project``'s install step and the full test-suite validation
   (``config.enable_validation``).  The latter depends on ``test_cmd`` in
   ``setup_map``, which is empty for SWE-bench Lite in this deployment, so
   ``evaluate_patch`` returns ``True, "skipped all checks"`` immediately.
2. Its verdict is not an execution result.  ``agent_reviewer.run`` asks the
   model whether it *believes* the patch is correct, given the two runs.  That
   costs another LLM round-trip per iteration and adds a second source of error
   on top of the one we are trying to measure.

This module keeps the loop but makes the **reproducer's exit code the only
judge**:

  * precondition: without any patch the reproducer fails **and** raises
    ``AssertionError`` (``ReproResult.reproduced``) -- i.e. the test really
    reproduces the issue;
  * accept: with the patch applied the reproducer exits with code 0;
  * otherwise: feed the real stdout/stderr back to the patch agent and ask for
    a different patch, up to ``ACR_JUDGE_MAX_ROUNDS`` attempts.

Only ``task.execute_reproducer`` is used (implemented by ``SweTask`` and
``PlainTask``), so this path needs neither ``enable_validation`` nor a
non-empty ``test_cmd``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from app.agents.agent_common import InvalidLLMResponse
from app.agents.agent_write_patch import PatchAgent
from app.api import reproducer_signal
from app.data_structures import ReproResult
from app.task import Task

#: Master switch.  Off by default so that importing this module never changes
#: the behaviour of the baseline arms.
ENABLE_ENV = "ACR_REPRODUCER_JUDGE"

#: How many patches to try in total (the first one included).
ROUNDS_ENV = "ACR_JUDGE_MAX_ROUNDS"

#: How many previous attempts the rewrite is allowed to look at.  ACR's default
#: of 1 makes each rewrite forget everything but the last failure, which is why
#: two instances in the first run re-derived the same wrong hypothesis three
#: times in a row.
FEEDBACKS_ENV = "ACR_JUDGE_MAX_FEEDBACKS"

#: Give up instead of rewriting when the reproducer itself is broken.
ABORT_INVALID_ENV = "ACR_JUDGE_ABORT_ON_INVALID_REPRODUCER"

#: Refuse to enter the loop unless the *unpatched* code really fails.
GATE_ENV = "ACR_JUDGE_GATE"

#: Stop rewriting when the agent returns a byte-identical patch.
UNCHANGED_ENV = "ACR_JUDGE_STOP_ON_UNCHANGED"

#: Budget for the source snippets injected into the rewrite prompt.
CONTEXT_ENV = "ACR_JUDGE_CONTEXT_CHARS"

#: Written next to the patches, read back by ``inference.select_patch``.
VERDICT_FILE = "reproducer_judge.json"

#: Written when the gate refuses to enter the loop, so the decision is auditable.
GATE_FILE = "reproducer_gate.json"

DEFAULT_MAX_ROUNDS = 3
MAX_ROUNDS_CAP = 8

#: Reproducer output is fed back verbatim, minus this much of the middle.
_MAX_OUTPUT_CHARS = 4000
_STDERR_TAIL_CHARS = 800


def is_enabled() -> bool:
    return os.getenv(ENABLE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def configured_max_rounds() -> int:
    raw = os.getenv(ROUNDS_ENV, "").strip()
    if not raw:
        return DEFAULT_MAX_ROUNDS
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "{}={!r} is not an integer; falling back to {}",
            ROUNDS_ENV,
            raw,
            DEFAULT_MAX_ROUNDS,
        )
        return DEFAULT_MAX_ROUNDS
    return max(1, min(value, MAX_ROUNDS_CAP))


def _int_env(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("{}={!r} is not an integer; using {}", name, raw, default)
        return default
    return max(lo, min(value, hi))


def configured_max_feedbacks() -> int:
    return _int_env(FEEDBACKS_ENV, 3, 1, 8)


def context_budget() -> int:
    return _int_env(CONTEXT_ENV, 6000, 0, 40_000)


def abort_on_invalid() -> bool:
    raw = os.getenv(ABORT_INVALID_ENV, "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def gate_enabled() -> bool:
    raw = os.getenv(GATE_ENV, "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def stop_on_unchanged() -> bool:
    raw = os.getenv(UNCHANGED_ENV, "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


@dataclass
class GateVerdict:
    """Why the loop was (not) allowed to run."""

    ok: bool
    reason: str
    orig_returncode: int | None
    project_frames: int = 0
    signal_kind: str = ""

    def to_dict(self) -> dict:
        return {
            "gate": "enter-loop" if self.ok else "skip-loop",
            "reason": self.reason,
            "orig_returncode": self.orig_returncode,
            "project_frames": self.project_frames,
            "signal_kind": self.signal_kind,
        }


def gate_check(result: ReproResult | None, project_path: str) -> GateVerdict:
    """Can this reproducer support a verdict at all?

    The loop treats "reproducer exits 0 once the patch is applied" as proof
    that the patch fixed the issue.  That inference only holds when the
    *unpatched* tree made the reproducer fail.  If the reproducer already
    exits 0 on the untouched checkout -- because it does not cover the
    reported behaviour, or because the checkout predates the bug -- then every
    patch "fixes" it and the loop simply stamps the first one.

    ``django-11019`` is the canonical case from the first lite30 run: five
    consecutive runs on a clean tree all exited 0, while the verdict recorded
    ``orig_returncode=1``.  The loop accepted its first patch, and the
    evaluation later showed that patch passed **1 of 15** failing tests.  Two
    more instances ``(sympy-18057, django-14997)`` had the same shape.

    Entering the loop therefore requires all of:

    * an exit code exists and is not 0;
    * the failure is attributable to the project, not to a defect in the
      reproducer itself (``Signal.valid``);
    * the failure produced either a traceback or a frame inside the project.
      A bare non-zero exit with no output at all cannot be attributed to any
      code, so "the patch made it exit 0" would again mean nothing.
    """
    if result is None:
        return GateVerdict(False, "no-original-result", None)

    signal = reproducer_signal.classify(result, project_path)
    hits = reproducer_signal.code_hits(result, project_path)
    rc = result.returncode

    if signal.kind == reproducer_signal.KIND_NO_RESULT:
        return GateVerdict(False, "no-original-result", rc, len(hits), signal.kind)

    if rc == 0:
        # The untouched checkout already passes: nothing to repair, and any
        # patch would be stamped as a fix.
        return GateVerdict(False, "original-already-passes", rc, len(hits), signal.kind)

    if not signal.valid:
        return GateVerdict(
            False, f"original-broken-{signal.reason}", rc, len(hits), signal.kind
        )

    if not hits and signal.kind == reproducer_signal.KIND_NO_TRACEBACK:
        # Non-zero exit, no traceback, no project frame: unattributable.
        return GateVerdict(False, "original-not-attributable", rc, 0, signal.kind)

    return GateVerdict(True, "original-fails", rc, len(hits), signal.kind)


def dump_gate(output_dir: str | Path, gate: GateVerdict) -> None:
    """Record the gate decision even when the loop never starts."""
    path = Path(output_dir, GATE_FILE)
    try:
        path.write_text(json.dumps(gate.to_dict(), indent=2, ensure_ascii=False))
    except OSError as e:
        logger.debug("could not write {}: {}", path, e)



def is_fixed(result: ReproResult | None) -> bool:
    """Did the patched code make the reproducer pass?

    Deliberately *not* ``not result.reproduced``: that field is only ``True``
    when the exit code is non-zero *and* the traceback mentions
    ``AssertionError``.  A patch that turns the reproducer into an ``ImportError``
    would therefore look "not reproduced" and be counted as a fix.
    """
    if result is None:
        return False
    return result.returncode == 0


def _clip(text: str, limit: int = _MAX_OUTPUT_CHARS) -> str:
    if not text:
        return "(empty)"
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... (truncated) ...\n{text[-half:]}"


def _tail(text: str, limit: int = _STDERR_TAIL_CHARS) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return "..." + text[-limit:]


def compose_feedback(
    *,
    result: ReproResult | None,
    apply_error: str,
    orig_result: ReproResult | None,
    context: str = "",
    signal: reproducer_signal.Signal | None = None,
) -> str:
    """Build the user turn that tells the patch agent why its patch failed."""
    if apply_error:
        return (
            "Your patch could not be applied to the project, so it was never tested.\n"
            "\n"
            f"The patch tool reported: {apply_error}\n"
            "\n"
            "Write a new patch.  Inside <original> the code snippet must match the "
            "file content exactly, including indentation and surrounding lines."
        )

    assert result is not None
    parts = [
        "Your patch was applied successfully, but it did NOT fix the issue.  "
        "I ran the reproducer for this issue against the patched code and it still fails.",
        f"The reproducer exited with code {result.returncode}.",
        f"Standard output:\n```\n{_clip(result.stdout)}\n```",
        f"Standard error:\n```\n{_clip(result.stderr)}\n```",
    ]

    if orig_result is not None and result.stderr.strip() == orig_result.stderr.strip():
        parts.append(
            "Note that this output is IDENTICAL to the output produced by the "
            "unmodified code.  Your change did not reach the code path that causes "
            "the issue."
        )

    if signal is not None and not signal.valid:
        parts.append(
            "Note: this failure is raised inside the test script itself "
            f"({signal.reason}), not inside the project, so it does not by itself "
            "mean your change is wrong.  If the project code is genuinely at fault, "
            "fix it; otherwise make the smallest change that addresses the issue as "
            "described."
        )

    parts.append(
        "The reproducer must exit with code 0 once the issue is fixed.  Rethink the "
        "root cause from the code context above, and write a DIFFERENT patch.  Do not "
        "repeat the modification that just failed."
    )

    if context:
        parts.append(
            "The traceback points at these locations.  This is the actual file "
            "content, read from the project *after* your patch was reverted -- use "
            "it to write <original> snippets that match exactly.  It is reference "
            "material only: do not copy it back as a modification.\n\n" + context
        )

    return "\n\n".join(parts)


def _execute(
    task: Task, test_content: str, patch_content: str
) -> tuple[ReproResult | None, str]:
    """Run the reproducer with the patch applied.

    ``execute_reproducer`` applies the patch through ``Task.apply_patch``, which
    uses ``git apply`` with ``check=True``; a patch that no longer matches the
    file raises ``CalledProcessError``.  That is a legitimate failed attempt, not
    a crash of the whole task, so it is reported as an error string instead.
    """
    try:
        return task.execute_reproducer(test_content, patch_content), ""
    except Exception as e:  # noqa: BLE001 - any failure here is "patch not good"
        logger.warning(
            "[reproducer-judge] could not run reproducer with patch: {}: {}",
            type(e).__name__,
            e,
        )
        return None, f"{type(e).__name__}: {e}"


def save_patch(output_dir: str | Path, handle: str, content: str) -> str:
    """Persist a candidate patch where ``inference.select_patch`` looks for it."""
    name = f"extracted_patch_{handle}.diff"
    Path(output_dir, name).write_text(content)
    return name


def _digest(patch: str) -> str:
    """Stable fingerprint of a patch, ignoring trailing whitespace."""
    return hashlib.sha256((patch or "").strip().encode("utf-8")).hexdigest()[:12]


def persist_round_artefacts(
    output_dir: str | Path,
    handle: str,
    test_content: str,
    result: ReproResult | None,
) -> dict:
    """Keep the exact test and its full output for this round.

    The reproducer is executed from a throwaway ``/tmp/reproducer-xxxx.py``
    that is deleted afterwards, and the verdict used to keep only an 800
    character tail -- so a disputed verdict could never be replayed or checked
    afterwards.  These two files are written next to the patches and make every
    round auditable; they never overwrite ACR's own ``reproducer_*.py``.
    """
    reproducer_name = f"judge_reproducer_{handle}.py"
    Path(output_dir, reproducer_name).write_text(test_content or "")

    info = {"reproducer_path": reproducer_name, "stderr_path": "", "stderr_chars": 0}
    if result is not None:
        stderr = result.stderr or ""
        stderr_name = f"judge_stderr_{handle}.txt"
        Path(output_dir, stderr_name).write_text(stderr)
        info["stderr_path"] = stderr_name
        info["stderr_chars"] = len(stderr)
    return info


@dataclass
class Outcome:
    max_rounds: int
    orig_returncode: int | None = None
    rounds: list[dict] = field(default_factory=list)
    first_handle: str | None = None
    first_patch: str | None = None
    last_handle: str | None = None
    last_patch: str | None = None
    accepted_handle: str | None = None
    accepted_patch: str | None = None
    stopped: str = ""
    invalid_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "enabled": True,
            "max_rounds": self.max_rounds,
            "orig_returncode": self.orig_returncode,
            "rounds": self.rounds,
            # The first patch is what the baseline arm would have submitted.
            # ``inference.select_patch`` falls back to it whenever the loop did
            # not come up with an accepted patch, so that a rejected loop costs
            # nothing compared to the baseline.
            "first_patch": self.first_patch,
            "last_patch": self.last_patch,
            "accepted_handle": self.accepted_handle,
            "accepted_patch": self.accepted_patch,
            "stopped": self.stopped,
            "invalid_reason": self.invalid_reason,
        }


def dump_verdict(output_dir: str | Path, outcome: Outcome) -> None:
    path = Path(output_dir, VERDICT_FILE)
    path.write_text(json.dumps(outcome.to_dict(), indent=2, ensure_ascii=False))


def run(
    *,
    task: Task,
    output_dir: str,
    patch_agent: PatchAgent,
    test_content: str,
    orig_repro_result: ReproResult,
    rounds: int | None = None,
) -> bool:
    """Generate patches until the reproducer passes, then stop.

    Returns ``True`` when the workflow produced at least one applicable patch
    (accepted or not).  The return value mirrors ``write_patch_iterative``: it
    tells the caller whether an overall retry is worth doing, not whether the
    issue was resolved.  ``False`` only when the very first patch attempt failed
    to produce anything applicable.
    """
    total_rounds = configured_max_rounds() if rounds is None else max(1, rounds)
    max_feedbacks = configured_max_feedbacks()
    outcome = Outcome(
        max_rounds=total_rounds, orig_returncode=orig_repro_result.returncode
    )

    logger.info(
        "[reproducer-judge] enabled: up to {} patch attempt(s), up to {} "
        "feedback turn(s) each, original reproducer exit={}",
        total_rounds,
        max_feedbacks,
        orig_repro_result.returncode,
    )

    try:
        handle, patch = patch_agent.write_applicable_patch_without_feedback()
    except InvalidLLMResponse as e:
        logger.warning(
            "[reproducer-judge] no applicable patch in the first attempt: {}", e
        )
        outcome.stopped = "no-applicable-patch"
        dump_verdict(output_dir, outcome)
        return False

    outcome.last_patch = save_patch(output_dir, handle, patch)
    outcome.last_handle = handle
    outcome.first_patch = outcome.last_patch
    outcome.first_handle = handle
    digest = _digest(patch)

    for round_index in range(total_rounds):
        result, apply_error = _execute(task, test_content, patch)
        passed = is_fixed(result)
        signal = reproducer_signal.classify(result, task.project_path)

        record = {
            "round": round_index,
            "handle": handle,
            "patch_digest": digest,
            "returncode": None if result is None else result.returncode,
            "passed": passed,
            "apply_error": apply_error or None,
            "stderr_tail": "" if result is None else _tail(result.stderr),
            "signal": signal.to_dict(),
            **persist_round_artefacts(output_dir, handle, test_content, result),
        }
        outcome.rounds.append(record)

        logger.info(
            "[reproducer-judge] round {}/{} patch={} returncode={} signal={} -> {}",
            round_index + 1,
            total_rounds,
            handle,
            record["returncode"],
            reproducer_signal.describe(signal),
            "ACCEPTED" if passed else "rejected",
        )

        if passed:
            outcome.accepted_handle = handle
            outcome.accepted_patch = f"extracted_patch_{handle}.diff"
            outcome.stopped = "accepted"
            break

        # A reproducer that fails inside itself is not evidence about the
        # patch; rewriting would burn rounds against a signal that cannot
        # change.  Keep the first patch, which is what the baseline submits.
        if not signal.valid and abort_on_invalid():
            outcome.stopped = "reproducer-invalid"
            outcome.invalid_reason = signal.reason
            logger.warning(
                "[reproducer-judge] reproducer is broken ({}), so a rewrite "
                "cannot help; keeping patch {}",
                signal.reason,
                outcome.first_handle,
            )
            break

        if round_index == total_rounds - 1:
            outcome.stopped = "exhausted"
            break

        # Ask for a different patch, with the real failure *and* the source it
        # points at in the prompt.  Without the source the agent can only
        # re-emit code from the initial retrieval, which is why the rewrite
        # step previously produced byte-identical patches.
        context = reproducer_signal.render_context(
            result, task.project_path, budget=context_budget()
        )
        if context:
            logger.info(
                "[reproducer-judge] feeding back {} chars of source context",
                len(context),
            )

        try:
            patch_agent.add_feedback(
                handle,
                compose_feedback(
                    result=result,
                    apply_error=apply_error,
                    orig_result=orig_repro_result,
                    context=context,
                    signal=signal,
                ),
            )
            handle, patch = patch_agent.write_applicable_patch_with_feedback(
                max_feedbacks=max_feedbacks
            )
        except InvalidLLMResponse as e:
            logger.warning("[reproducer-judge] could not rewrite the patch: {}", e)
            outcome.stopped = "rewrite-failed"
            break

        outcome.last_patch = save_patch(output_dir, handle, patch)
        outcome.last_handle = handle

        new_digest = _digest(patch)
        if stop_on_unchanged() and new_digest == digest:
            # The rewrite returned the same bytes: the next round would run an
            # identical reproducer against an identical tree and could only
            # reach the same verdict.  In the first lite30 run this happened on
            # 4 of 23 judged instances (``flask-4992`` produced the same
            # ``81479b26`` diff three times) and burned the full round budget.
            logger.warning(
                "[reproducer-judge] rewrite produced an identical patch ({}), "
                "stopping after {} round(s) instead of burning the rest",
                new_digest,
                round_index + 1,
            )
            outcome.stopped = "patch-unchanged"
            break
        digest = new_digest

    dump_verdict(output_dir, outcome)
    logger.info(
        "[reproducer-judge] finished: stopped={} accepted={} rounds={}",
        outcome.stopped,
        outcome.accepted_handle,
        len(outcome.rounds),
    )
    return True
