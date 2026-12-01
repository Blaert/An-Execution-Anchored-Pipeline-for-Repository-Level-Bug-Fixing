"""Offline probe: does an *ensemble* of reproducers separate good patches from bad?

Motivation
----------
The lite30 data says the loop's "patch makes the reproducer exit 0" rule is not
precise enough: of the 16 patches the judge accepted in round 4, five later
failed the official F2P tests, and the loop's rewrites were resolved less often
than the first patch it started from.  The suspected cause is *coverage*: the
reproducer is written from the issue text alone, ``execute_reproducer`` runs one
script, so a patch that fixes only the one path that script happens to assert
looks fixed.

This script measures, **without re-running the agent loop** (so sampling noise
cannot confound the result), what happens if a patch has to satisfy several
independently written reproducers:

  * the reproducer the run actually used (``judge_reproducer_*.py``), and
  * K extra ones generated now with an explicitly coverage-oriented prompt,

evaluated on the clean tree and on the two patches of interest
(``first_patch`` = what the baseline would have submitted, ``accepted_patch``).

Output is one JSON record per instance; ``ens_eval.py`` turns it into a policy
table.  Nothing here touches the production code path.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# `run_script_in_conda` shells out to plain `conda`; the production driver
# scripts put it on PATH, a bare `python scripts/...` does not.
os.environ["PATH"] = (
    os.path.expanduser("~/anaconda3/bin") + ":" + os.environ.get("PATH", "")
)

from app import config  # noqa: E402
from app.api import reproducer_signal  # noqa: E402
from app.agents.agent_reproducer import (  # noqa: E402
    INITIAL_REQUEST,
    SYSTEM_PROMPT,
    build_init_thread,
    extract_markdown_code_blocks,
)
from app.data_structures import MessageThread  # noqa: E402
from app.model import common  # noqa: E402
from app.model.register import register_all_models  # noqa: E402
from app.raw_tasks import RawSweTask  # noqa: E402

BASE = os.path.expanduser("~/Albert/_albert_final/swebench")
RUNS = os.path.join(BASE, "runs/lite300")
MAPS = os.path.join(RUNS, "maps")
#: ``app.utils.repo_reset_and_clean_checkout`` runs ``git clean -fd`` in the
#: current working directory, and ``apputils.cd`` changes it process-wide via
#: ``os.chdir``.  Two probe workers in the same process therefore race on cwd
#: and can end up cleaning a *different* tree -- which is how the v4 source tree
#: was wiped once.  Everything below refuses to touch a path outside this root,
#: and the pool is a process pool so no two workers share a cwd.
TESTBEDS = os.path.join(os.path.dirname(BASE), "swebench", "testbeds")

# Two independent framings.  Both force the script to assert *every* observable
# claim in the issue instead of the first one that comes to mind; B additionally
# stresses repetition/ordering inside one process, which is the shape of the
# django-11019 false positive (one call passes, the second one violates the
# ordering contract).
_ASK = (
    "Please try to write a standalone python file `reproducer.py` to reproduce"
    " the issue. Put the file in a code block, and nothing else.\n\n"
    "The file will be placed in the root directory of the project and executed"
    " by `python3 reproducer.py`. It must raise an `AssertionError` (printing a"
    " stack trace) while the issue is present, and exit with code 0 once the"
    " issue is fixed.\n\n"
    "Please use the following function to print the stack trace, so that the"
    " line numbers of the statements are shown clearly:\n"
    "```\n"
    "def print_stacktrace(e: Exception):\n"
    "    import traceback\n"
    "    import sys\n"
    "    tb = traceback.extract_tb(e.__traceback__)\n"
    '    print("Traceback (most recent call last):", file=sys.stderr)\n'
    "    for frame in tb:\n"
    "        line_number = frame.lineno\n"
    '        code_context = frame.line.strip() if frame.line else "Unknown"\n'
    "        print(f'  File \"{frame.filename}\"', file=sys.stderr)\n"
    '        print(f"    {line_number}: {code_context}", file=sys.stderr)\n'
    '    print(f"{e.__class__.__name__}: {e}", file=sys.stderr)\n'
    "```\n"
)

_COVERAGE = (
    "\nCOVERAGE REQUIREMENT -- this is the most important part.\n"
    "The issue may describe several distinct behaviours, examples, options or"
    " scenarios. A fix that only handles some of them is not a fix. Before"
    " writing code, list every separate claim the issue makes (each code"
    " example, each configuration value, each input shape), then assert each of"
    " them in the script with its own `try/except AssertionError` block, so that"
    " the script still fails if only a subset of the claims has been addressed."
    " Do not collapse the examples into a single assertion.\n"
)

_REPEAT = (
    "\nAlso exercise each claim more than once and in more than one order inside"
    " the same process (call the same API twice, or build the same object twice"
    " with the inputs swapped). Issues about ordering, caching or state often"
    " pass on the first call and break on the second, and a script that only"
    " checks the first call will accept a half-fix.\n"
)

_CONSTRAINT = (
    "\nUse only public APIs that the issue text itself shows. Do not invent"
    " helper functions from the project and do not read or write project files."
    " The script must be self-contained apart from importing the project.\n"
)

VARIANTS = {
    "covA": _ASK + _COVERAGE + _CONSTRAINT,
    "covB": _ASK + _COVERAGE + _REPEAT + _CONSTRAINT,
}

#: ``ctrl`` and ``ctx`` are the A/B pair for the repository map: the same
#: production prompt, once blind and once with ``build_init_thread`` adding the
#: checkout map.  Both are generated in the same run, so the difference is not
#: confounded by which loop iteration the saved reproducer came from.
_FRESH_VARIANTS = ("ctrl", "ctx")


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def find_run_dir(arm: str, iid: str):
    root = os.path.join(RUNS, arm)
    for sub in ("applicable_patch", "no_patch", ""):
        hits = [
            d
            for d in glob.glob(os.path.join(root, sub, iid + "_*"))
            if os.path.isdir(d)
        ]
        if hits:
            return sorted(hits)[-1]
    return None


def find_verdict(run_dir: str):
    """The retry directory holding the verdict, newest first."""
    hits = natsort(glob.glob(os.path.join(run_dir, "output_*", "reproducer_judge.json")))
    return hits[-1] if hits else None


def patch_text(run_dir: str, name: str | None) -> str | None:
    if not name:
        return None
    p = Path(run_dir, name)
    if not p.is_file():
        return None
    text = p.read_text()
    return text if text.strip() else None


def find_first_reproducer(run_dir: str, vbase: str | None = None) -> str | None:
    roots = [vbase, run_dir] if vbase else [run_dir]
    for root in roots:
        for pattern in (
            "judge_reproducer_*.py",
            "reproducer_*.py",
            "*/judge_reproducer_*.py",
            "*/reproducer_*.py",
        ):
            for h in natsort(glob.glob(os.path.join(root, pattern))):
                text = Path(h).read_text()
                if text.strip():
                    return text
    return None


def natsort(paths):
    import re

    def key(p):
        return [
            int(t) if t.isdigit() else t
            for t in re.split(r"(\d+)", os.path.basename(p))
        ]

    return sorted(paths, key=key)


def _init_thread_cost():
    """``common.thread_cost`` is a ``threading.local`` initialised only in the
    importing thread; a pool worker starts with an empty namespace and the
    model layer's first write raises AttributeError."""
    for attr in ("process_cost", "process_input_tokens", "process_output_tokens"):
        if not hasattr(common.thread_cost, attr):
            setattr(common.thread_cost, attr, 0.0 if attr == "process_cost" else 0)


def gen_reproducer(
    issue: str, variant: str, project_path: str | None = None
) -> str | None:
    _init_thread_cost()
    if variant in _FRESH_VARIANTS:
        thread = build_init_thread(
            issue, project_path, with_context=(variant == "ctx")
        )
        thread.add_user(INITIAL_REQUEST)
    else:
        thread = MessageThread()
        thread.add_system(SYSTEM_PROMPT)
        thread.add_user(f"Here is an issue:\n\n{issue}")
        thread.add_user(VARIANTS[variant])
    try:
        response, *_ = common.SELECTED_MODEL.call(thread.to_msg())
    except Exception as e:  # noqa: BLE001
        print(f"  llm call failed ({variant}): {type(e).__name__}: {e}", flush=True)
        print(traceback.format_exc()[-1500:], flush=True)
        return None
    blocks = extract_markdown_code_blocks(response)
    if len(blocks) == 1:
        return blocks[0]
    if len(blocks) == 2 and blocks[1].strip() == "python3 reproducer.py":
        return blocks[0]
    return None


def probe_one(iid: str, arm: str, variants: tuple[str, ...], out_dir: str) -> dict:
    out_path = os.path.join(out_dir, iid + ".json")
    if os.path.isfile(out_path):
        cached = _read_json(out_path)
        if cached and not cached.get("error"):
            return cached

    rec = {"iid": iid, "arm": arm, "candidates": []}
    try:
        run_dir = find_run_dir(arm, iid)
        if not run_dir:
            rec["error"] = "no-run-dir"
            return rec
        verdict_file = find_verdict(run_dir)
        verdict = _read_json(verdict_file) if verdict_file else None
        verdict = verdict or {}
        # patch names are relative to the retry dir the verdict lives in
        vbase = os.path.dirname(verdict_file) if verdict_file else run_dir
        first = patch_text(vbase, verdict.get("first_patch"))
        acc_name = verdict.get("accepted_patch")
        acc = patch_text(vbase, acc_name) if acc_name else None
        moved = bool(acc) and acc != first
        rec.update(
            stopped=verdict.get("stopped"),
            first_len=len(first or ""),
            acc_len=len(acc or ""),
            moved=moved,
            rounds=len(verdict.get("rounds") or []),
        )

        # --- build the task -------------------------------------------------
        setup = _read_json(os.path.join(MAPS, "setup_map.json"))
        tasks = _read_json(os.path.join(MAPS, "tasks_map.json"))
        if not setup or not tasks or iid not in tasks:
            rec["error"] = "missing-map-entry"
            return rec
        task = RawSweTask(iid, setup[iid], tasks[iid]).to_task()
        proj = os.path.realpath(task.project_path)
        if not proj.startswith(os.path.realpath(TESTBEDS) + os.sep):
            raise RuntimeError(f"refusing to touch {proj!r}: not under {TESTBEDS}")
        task.reset_project()

        # --- candidate reproducers -----------------------------------------
        candidates = []
        if "orig" in variants:
            orig = find_first_reproducer(run_dir, vbase)
            if orig:
                candidates.append(("orig", orig))
        issue = task.get_issue_statement()
        for variant in variants:
            if variant == "orig":
                continue
            text = gen_reproducer(issue, variant, task.project_path)
            if text:
                candidates.append((variant, text))

        same = bool(acc) and acc == first
        for src, text in candidates:
            row = {"src": src}
            t0 = time.time()
            clean = task.execute_reproducer(text)
            sig = reproducer_signal.classify(clean, task.project_path)
            row.update(
                clean_rc=clean.returncode,
                clean_valid=sig.valid,
                clean_reason=sig.reason,
                clean_stderr=(clean.stderr or "")[-1200:],
            )
            if clean.returncode != 0 and sig.valid:
                if first:
                    r = task.execute_reproducer(text, first)
                    row["first_rc"] = r.returncode
                if acc and not same:
                    r = task.execute_reproducer(text, acc)
                    row["acc_rc"] = r.returncode
                elif acc and same:
                    row["acc_rc"] = row.get("first_rc")
                # The patch the policy would actually submit: the accepted one
                # when the loop accepted something, otherwise the first patch
                # (``select_patch`` falls back to it).  Scoring uses this.
                row["sub_rc"] = row.get("acc_rc") if acc else row.get("first_rc")
                row["sub_src"] = "accepted" if acc else "first"
            row["secs"] = round(time.time() - t0, 1)
            rec["candidates"].append(row)
            print(
                "  %-32s %-6s clean=%s first=%s acc=%s %ss"
                % (
                    iid.split("__")[-1],
                    src,
                    row.get("clean_rc"),
                    row.get("first_rc"),
                    row.get("acc_rc"),
                    row["secs"],
                ),
                flush=True,
            )
        task.reset_project()
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-2000:]

    Path(out_path).write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="acr_repograph_fix_v4_v6")
    ap.add_argument("--ids", default="/home/wch/lite30_ids.lf.txt")
    ap.add_argument("--only", default="")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--variants", default="orig,ctrl,ctx")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--out", default="/home/wch/ens_probe")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    config.enable_validation = False
    register_all_models()
    common.set_model(args.model)

    ids = [x.strip() for x in open(args.ids) if x.strip()]
    if args.only:
        want = set(args.only.split())
        ids = [i for i in ids if i in want]
    out_dir = os.path.join(args.out, args.tag or args.arm)
    os.makedirs(out_dir, exist_ok=True)
    variants = tuple(v.strip() for v in args.variants.split(",") if v.strip())
    print(f"[ens_probe] arm={args.arm} ids={len(ids)} variants={variants} out={out_dir}")

    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(probe_one, iid, args.arm, variants, out_dir): iid
            for iid in ids
        }
        for fut in as_completed(futs):
            iid = futs[fut]
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"[ens_probe] {iid} crashed: {e}")
                continue
            done += 1
            if rec.get("error"):
                print(f"[ens_probe] {done}/{len(ids)} {iid} ERROR {rec['error']}", flush=True)
            else:
                print(f"[ens_probe] {done}/{len(ids)} {iid} done", flush=True)


if __name__ == "__main__":
    main()
