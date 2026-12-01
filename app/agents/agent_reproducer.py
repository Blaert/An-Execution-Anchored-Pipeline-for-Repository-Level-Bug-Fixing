import json
import os
import re
from collections import defaultdict
from collections.abc import Generator
from copy import deepcopy
from pathlib import Path
from typing import TypeAlias

from loguru import logger
from tenacity import retry, stop_after_attempt

from app.agents import repro_context
from app.agents.agent_common import InvalidLLMResponse
from app.data_structures import MessageThread, ReproResult
from app.log import print_acr, print_reproducer
from app.model.gpt import common
from app.task import Task

SYSTEM_PROMPT = (
    "You are an experienced software engineer responsible for reproducing given issues."
)
INITIAL_REQUEST = (
    "Please try to write a standalone python file `reproducer.py` to reproduce"
    " the issue. Put the file in a code block.\n\n"
    "The file would be put in the root directory of the project and executed"
    " by `python3 reproducer.py`. The script should raise an `AssertionError` when"
    " the issue is present and print a stack trace of the issue. The script should also"
    " exit with code 0 when the issue is fixed.\n\n"
    # Reformat the stacktrace, so that context retrieval agent can
    # get the line numbers right later
    "Please use the following function to print the stack trace, so that the line numbers"
    " of the statements are shown clearly:\n"
    "```\n"
    "def print_stacktrace(e: Exception):\n"
    "    import traceback"
    "    import sys"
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


class NoReproductionStep(RuntimeError):
    """Raised when issue statement does not contain steps for reproduction."""

    pass


#: Switch for the repository map.  **Off by default**: measured twice and both
#: times non-positive (see ``acr_repograph_fix_v4_readme.md``, round 6).
#:
#:   * paired offline probe, 24 instances: J = TPR-FPR goes 0.29 (blind) ->
#:     0.24 (with map), i.e. unchanged within noise;
#:   * end-to-end lite30: 15 resolved with the map against 18 without it.
#:
#: The map answers "where is this name defined", but the reproducers that fail
#: are the ones that assert too little, not the ones that import the wrong
#: module -- 21 of 24 ran fine without it.  Kept behind the flag because the
#: prompt-shaping idea may still pay off for a different task type.
CONTEXT_ENV = "ACR_REPRO_CONTEXT"

#: Prepended to the map.  The second paragraph is the part that changes
#: behaviour: without it the model tries to ``open()`` project files at run
#: time, which the runners do not allow.
CONTEXT_PREAMBLE = (
    "Here is a map of the repository this issue was reported against, gathered"
    " from the checkout at the reported revision. Use it to import the project"
    " from the modules that really define these names, and to call the API with"
    " the parameters it actually takes.\n\n"
    "The map is context only: the script must not read or write project files at"
    " run time, and must stay self-contained apart from importing the project.\n\n"
)


def context_enabled() -> bool:
    raw = os.getenv(CONTEXT_ENV, "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def build_init_thread(
    issue: str,
    project_path: str | None = None,
    with_context: bool | None = None,
) -> MessageThread:
    """The thread the reproducer is written from.

    Shared with the offline probes so that what they measure is exactly the
    prompt the production path uses.
    """
    thread = MessageThread()
    thread.add_system(SYSTEM_PROMPT)
    thread.add_user(f"Here is an issue:\n\n{issue}")

    if with_context is None:
        with_context = context_enabled()
    if with_context and project_path:
        context = repro_context.build_context(project_path, issue)
        if context:
            logger.info(
                "Reproducer prompt carries {} chars of repository context",
                len(context),
            )
            thread.add_user(CONTEXT_PREAMBLE + context)
    return thread


TestHandle: TypeAlias = str


class TestAgent:
    def __init__(self, task: Task, task_dir: str) -> None:
        self.task = task
        self.task_dir = task_dir

        self._request_idx: int = -1
        self._responses: dict[TestHandle, str] = {}
        self._tests: dict[TestHandle, str] = {}
        self._feedbacks: dict[TestHandle, list[str]] = defaultdict(list)
        self._history: list[TestHandle] = []
        self._non_repro_history: list[TestHandle] = []
        # The repository map costs one `git grep` over the checkout; the same
        # task asks for it on every retry, so it is built once and copied.
        self._prefix_thread: MessageThread | None = None

    def write_reproducing_test_without_feedback(
        self, retries: int = 3
    ) -> tuple[TestHandle, str, ReproResult]:
        return self._write_reproducing_test(num_feedbacks=1, retries=retries)

    def write_reproducing_test_with_feedback(
        self, max_feedbacks: int = 1, retries: int = 3
    ) -> tuple[TestHandle, str, ReproResult]:
        return self._write_reproducing_test(
            num_feedbacks=max_feedbacks, retries=retries
        )

    def add_feedback(self, handle: TestHandle, feedback: str) -> None:
        if handle not in self._tests:
            raise ValueError("patch {} does not exist", handle)

        self._feedbacks[handle].append(feedback)

    def _write_reproducing_test(
        self, num_feedbacks: int, retries: int
    ) -> tuple[TestHandle, str, ReproResult]:
        reproducible, guard_thread = self._issue_has_reproduction_steps(
            self.task.get_issue_statement()
        )
        guard_thread.save_to_file(Path(self.task_dir, "conv_reproducible.json"))
        if not reproducible:
            raise NoReproductionStep

        for _ in range(retries):
            feedback_handles = self._select_feedback_handles(num_feedbacks)

            response, test_content, thread = self._write_test(feedback_handles)
            self._request_idx += 1
            print_reproducer(response)
            Path(self.task_dir, f"test_raw_{self._request_idx}.md").write_text(response)
            thread.save_to_file(
                Path(self.task_dir, f"conv_test_{self._request_idx}.json")
            )

            if test_content is None:
                continue

            repro_result = self.task.execute_reproducer(test_content)

            print_acr(str(repro_result))

            if repro_result.reproduced:
                handle = self._register_reproducing_test(response, test_content)
                return handle, test_content, repro_result

            handle = self._register_non_reproducing_test(
                response, test_content, repro_result
            )
            logger.info("registered non reproducing test {}", handle)

        raise InvalidLLMResponse(
            f"Failed to write a reproducing test in {retries} attempts"
        )

    @classmethod
    def _issue_has_reproduction_steps(
        cls, issue_statement: str
    ) -> tuple[bool, MessageThread]:
        prefix_thread = MessageThread()

        prefix_thread.add_system(SYSTEM_PROMPT)

        prefix_thread.add_user(f"Here is an issue:\n\n{issue_statement}")

        key = "has-reproducible-example"
        prefix_thread.add_user(
            "Tell me whether the issue contains a reproducible example. Your"
            " answer should take the following Json format:\n"
            "```\n"
            "{\n"
            f'    "{key}": ...\n'
            "}\n"
            "```\n"
            f'where "{key}" should be either `true` or `false`.'
        )

        @retry(stop=stop_after_attempt(3))
        def query_and_parse():
            response, *_ = common.SELECTED_MODEL.call(
                prefix_thread.to_msg(), response_format="json_object"
            )

            result = json.loads(response)[key]

            if not isinstance(result, bool):
                raise InvalidLLMResponse

            thread = deepcopy(prefix_thread)
            thread.add_model(response)

            return result, thread

        return query_and_parse()

    def _select_feedback_handles(self, max_num_feedbacks: int) -> list[TestHandle]:
        if 0 <= max_num_feedbacks <= len(self._history):
            return self._history[-max_num_feedbacks:]
        elif max_num_feedbacks <= len(self._history) + len(self._non_repro_history):
            num_non_repro = max_num_feedbacks - len(self._history)
            return [
                *self._non_repro_history[-num_non_repro:],
                *self._history,
            ]
        else:
            return [*self._non_repro_history, *self._history]

    def _write_test(
        self, history_handles: list[TestHandle] | None = None
    ) -> tuple[str, str | None, MessageThread]:
        history_handles = history_handles or []

        thread = self._construct_init_thread()
        if any(handle in self._feedbacks for handle in history_handles):
            thread.add_user(INITIAL_REQUEST)
        for handle in history_handles:
            if feedbacks := self._feedbacks.get(handle, []):
                thread.add_model(self._responses[handle], [])
                for feedback in feedbacks:
                    thread.add_user(feedback)
            else:
                logger.warning("test {} does not have a feedback; skipping", handle)
        thread.add_user(INITIAL_REQUEST)

        if not history_handles:
            print_acr(INITIAL_REQUEST)

        response, *_ = common.SELECTED_MODEL.call(thread.to_msg())

        return response, self.convert_response_to_test(response), thread

    def _construct_init_thread(self) -> MessageThread:
        if self._prefix_thread is None:
            # ``project_path`` is absent on PlainTask-style tasks, which do not
            # run over a SWE-bench checkout; the map is then simply skipped.
            project_path = getattr(self.task, "project_path", None)
            self._prefix_thread = build_init_thread(
                self.task.get_issue_statement(), project_path
            )
        # The caller appends the request and the feedback, so it needs its own
        # copy; the cached thread stays pristine for the next retry.
        return deepcopy(self._prefix_thread)

    def _register_reproducing_test(
        self, response: str, test_content: str
    ) -> TestHandle:
        handle = str(self._request_idx)

        assert handle not in self._responses
        assert handle not in self._feedbacks
        assert handle not in self._tests
        assert handle not in self._history

        self._responses[handle] = response
        self._tests[handle] = test_content
        self._history.append(handle)

        return handle

    def _register_non_reproducing_test(
        self, response: str, test_content: str, repro_result: ReproResult
    ) -> TestHandle:
        handle = str(self._request_idx)

        assert handle not in self._responses
        assert handle not in self._feedbacks
        assert handle not in self._tests
        assert handle not in self._non_repro_history

        self._responses[handle] = response
        self._tests[handle] = test_content
        self._non_repro_history.append(handle)
        self._feedbacks[handle].append(self._feedback_from_repro_result(repro_result))

        return handle

    def _feedback_from_repro_result(self, repro_result: ReproResult) -> str:
        return (
            "This test did not reproduce the issue.\n"
            "\n"
            f"The test execution exited with code {repro_result.returncode}.\n"
            "\n"
            f"Standard output: {repro_result.stdout}\n"
            "\n"
            f"Standard error: {repro_result.stderr}"
        )

    @classmethod
    def convert_response_to_test(cls, response: str) -> str | None:
        blocks = extract_markdown_code_blocks(response)

        if len(blocks) == 1:
            return blocks[0]
        elif len(blocks) == 2 and blocks[1].strip() == "python3 reproducer.py":
            return blocks[0]
        else:
            return None

    def save_test(self, handle: TestHandle) -> None:
        Path(self.task_dir, f"reproducer_{handle}.py").write_text(self._tests[handle])


def generator(
    issue_statement: str,
) -> Generator[tuple[str, MessageThread, bool], str | None, None]:
    prefix_thread = MessageThread()
    prefix_thread.add_system(SYSTEM_PROMPT)

    prompt = f"Here is an issue:\n\n{issue_statement}"
    prefix_thread.add_user(prompt)
    # print_acr(prompt, "reproducer test generation")

    prefix_thread.add_user(INITIAL_REQUEST)
    print_acr(INITIAL_REQUEST, "reproducer test generation")

    threads = []

    index = 1
    thread = deepcopy(prefix_thread)
    while True:
        response, *_ = common.SELECTED_MODEL.call(prefix_thread.to_msg())

        thread.add_model(response, [])
        print_reproducer(response, desc=f"Try {index}")

        index += 1

        threads.append(thread)

        code_blocks = extract_markdown_code_blocks(response)

        if len(code_blocks) != 1:
            _ = yield "", thread, False

            new_prompt = (
                f"Expected 1 code block, got {len(code_blocks)}. Please try again."
            )
        else:
            test_content = code_blocks[0]
            evaluation_msg = yield test_content, thread, True

            assert evaluation_msg is not None

            new_prompt = f"The issue reproduction is incorrect. {evaluation_msg} Please try again."

        thread.add_user(new_prompt)


def extract_markdown_code_blocks(content: str) -> list[str]:
    lines = content.splitlines(keepends=True)

    in_code_block = False
    start_pattern = r"\s*```\w*\s*"
    end_pattern = r"\s*```\s*"

    start, end = -1, -1
    intervals = []

    for idx, line in enumerate(lines):
        if (not in_code_block) and re.match(start_pattern, line):
            in_code_block = True
            start = idx + 1
        elif in_code_block and re.match(end_pattern, line):
            in_code_block = False
            end = idx
            intervals.append((start, end))

    res = ["".join(lines[start:end]) for start, end in intervals]
    return res
