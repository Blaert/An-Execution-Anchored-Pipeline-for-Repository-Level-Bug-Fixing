"""End-to-end smoke test of the native tool-call search loop.

Unit tests can prove the schemas match the signatures and that dispatch turns a
bad argument into text; they cannot prove that the provider accepts the tool
list, that the model actually emits `tool_calls` for these definitions, or that a
`submit_locations` call comes back as `BugLocation` objects.  This script
runs that whole path against a real directory and the real model.

    export PYTHONPATH=.
    python scripts/smoke_search_toolcall.py \
        --project "$PWD" \
        --issue "The search stage never returns bug locations: \
search_iterative() should return a non-empty list of BugLocation and a thread."

Exit code is 0 only if at least one search tool was executed, so a silent
fallback to the textual path cannot pass as success.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# The script is meant to be run from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config  # noqa: E402
from app.model import common  # noqa: E402
from app.model.register import register_all_models  # noqa: E402
from app.search import search_tools  # noqa: E402
from app.search.search_manage import SearchManager, toolcall_enabled  # noqa: E402

DEFAULT_ISSUE = """The search stage returns no bug locations.

`SearchManager.search_iterative` in `app/search/search_manage.py` is expected to
return a non-empty list of `BugLocation` plus the conversation thread.  Instead
the run ends with an empty list even though the model did find the code.

Find the method that builds the search conversation and the one that runs a
single round, and submit the location that has to change.
"""


class _IssueOnlyTask:
    """`search_iterative` only needs `get_issue_statement` from a Task."""

    def __init__(self, issue: str) -> None:
        self._issue = issue

    def get_issue_statement(self) -> str:
        return self._issue


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=os.getcwd())
    parser.add_argument("--issue", default=DEFAULT_ISSUE)
    parser.add_argument("--issue-file", default=None)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--output-dir", default="/tmp/smoke_toolcall")
    args = parser.parse_args()

    issue = (
        Path(args.issue_file).read_text() if args.issue_file else args.issue
    )

    config.conv_round_limit = args.rounds
    register_all_models()
    common.set_model(args.model)

    model = common.SELECTED_MODEL
    print(f"[smoke] model={model.name} supports_tools={getattr(model, 'supports_tools', None)}")
    if not toolcall_enabled():
        print("[smoke] FAIL: toolcall_enabled() is False, this run would not test anything")
        return 2

    print(f"[smoke] tools advertised: {', '.join(search_tools.tool_names())}")
    print(f"[smoke] project={args.project} rounds={args.rounds}")

    manager = SearchManager(str(Path(args.project).resolve()), args.output_dir)
    locations, thread = manager.search_iterative(
        _IssueOnlyTask(issue), "", "", None
    )

    rounds = len(manager.tool_call_layers)
    executed = sum(len(layer) for layer in manager.tool_call_layers)
    print(f"[smoke] rounds run: {rounds}, search calls executed: {executed}")
    for index, layer in enumerate(manager.tool_call_layers):
        names = [call["func_name"] for call in layer]
        print(f"[smoke]   round {index}: {names or '(no call)'}")

    print(f"[smoke] bug locations: {len(locations)}")
    for location in locations:
        print(
            f"[smoke]   {location.rel_file_path}:{location.start}-{location.end} "
            f"class={location.class_name} method={location.method_name}"
        )

    print(f"[smoke] messages in thread: {len(thread.messages)}")
    print(
        "[smoke] roles: "
        + json.dumps([message.get("role") for message in thread.messages])
    )

    thread.save_to_file(Path(args.output_dir, "smoke_thread.json"))

    if executed == 0:
        print("[smoke] FAIL: the model never called a search tool")
        return 1
    if not locations:
        print("[smoke] WARN: tools ran but no bug location was submitted")
        return 1
    print("[smoke] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
