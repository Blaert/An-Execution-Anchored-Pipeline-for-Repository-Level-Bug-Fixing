from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from shutil import copy2
from subprocess import DEVNULL, CompletedProcess
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkstemp

from loguru import logger

try:
    from swebench.metrics.constants import TestStatus
    from swebench.metrics.getters import APPLY_PATCH_PASS

    # from swebench.metrics import log_parsers
    from swebench.metrics.log_parsers import MAP_REPO_TO_PARSER
except ImportError:
    pass

import app.utils as apputils
from app import config, log
from app import utils as app_utils
from app.api.eval_helper import (
    ResolvedStatus,
    get_eval_report,
    get_logs_eval,
    get_resolution_status,
)

try:
    from app.api.swe_bench_docker_validation import run_pre_existing_tests
except ImportError:
    pass

from app.data_structures import ReproResult
from app.log import log_and_print
from app.utils import run_script_in_conda

# ---------------------------------------------------------------------------
# Reproducer runtime isolation
#
# The conda envs used by this project are *editable* installs pinned to one
# specific testbed (``swe_sympy_sympy_1_2`` resolves ``import sympy`` to
# ``swebench_meas/testbed/sympy__sympy-15011``, ``swe_pallets_flask_2_3`` points
# at ``pallets__flask-5063``).  A reproducer started for another instance
# therefore imports *someone else's* source tree, so the ``git apply`` done on
# ``testbeds/<this instance>`` has no observable effect: the reproducer keeps
# failing no matter what the patch says, and every judge verdict silently
# degrades to "not fixed".
#
# Prepending the real project path to PYTHONPATH makes the instance's own
# checkout win over the env's editable finder.  Both flat (``django/``) and
# src (``flask/src/``) layouts are handled.
# ---------------------------------------------------------------------------
_NATIVE_EXT_DONOR = Path("/home/wch/Albert/swebench_meas/testbed")
_STAGED_PROJECTS: set[str] = set()


def _looks_like_source_root(path: Path) -> bool:
    """Is ``path`` a directory Python would import packages from?

    ``flask`` uses ``src/flask/__init__.py``; ``matplotlib`` uses
    ``lib/matplotlib/__init__.py`` but also carries ``src/`` for C sources,
    which must *not* go on ``PYTHONPATH``.  Checking for an importable package
    or a top-level module distinguishes the two.
    """
    if not path.is_dir():
        return False
    try:
        for entry in path.iterdir():
            if entry.is_file() and entry.suffix == ".py":
                return True
            if entry.is_dir() and (entry / "__init__.py").is_file():
                return True
    except OSError:
        return False
    return False


def reproducer_import_paths(project_path: str | Path) -> list[str]:
    """Directories that must precede site-packages for ``import <pkg>`` to hit
    this instance's checkout."""
    root = Path(project_path)
    paths = [str(root)]
    for name in ("src", "lib"):
        candidate = root / name
        if _looks_like_source_root(candidate):
            paths.append(str(candidate))
    return paths


def reproducer_env(project_path: str | Path) -> dict[str, str]:
    """Environment for running a reproducer against ``project_path``."""
    env = dict(os.environ)
    paths = reproducer_import_paths(project_path)
    prev = env.get("PYTHONPATH", "")
    if prev:
        paths.append(prev)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


#: Donor entries that are build noise rather than importable payload.
_SKIP_ARTEFACT = re.compile(
    r"(^|/)(build|dist|\.pytest_cache|__pycache__|\.mypy_cache)/|\.pyc$|\.egg-info/"
)


#: ACR 在任务开始时会把 testbed 提交成这个 subject，用来暂存改动。
#: 它让 ``git rev-parse HEAD`` 不再等于任务真正的 commit —— 直接在 HEAD 上
#: 比对，投放会 100% 落空（全量跑实测 58 个实例全告警、0 个成功）。
ACR_TEMP_SUBJECT = "Temporary commit for storing changes"


def _git(repo: Path, *args: str) -> str:
    cp = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if cp.returncode != 0:
        raise RuntimeError(cp.stderr.strip() or "git failed")
    return cp.stdout.strip()


def _head_skipping_temp_commits(repo: Path, depth: int = 3) -> str:
    """HEAD 往往就是 ACR 自己建的临时提交，往上找到第一个真实提交。"""
    for sha in _git(repo, "rev-list", "--max-count=%d" % depth, "HEAD").split():
        if _git(repo, "log", "-1", "--format=%s", sha) != ACR_TEMP_SUBJECT:
            return sha
    return _git(repo, "rev-parse", "HEAD")


def _same_commit(donor: Path, root: Path) -> bool:
    """Only reuse artefacts built from the very same commit."""
    try:
        return _head_skipping_temp_commits(donor) == _head_skipping_temp_commits(root)
    except (OSError, subprocess.SubprocessError, RuntimeError):
        return False


def _donor_artefacts(donor: Path) -> list[Path]:
    """Files the donor has but git ignores -- i.e. everything it built.

    The measurement tree is a clean checkout (`git status --porcelain` is
    empty) with a build on top, so its *ignored* files are exactly the
    artefacts: ``*.so``, setuptools-scm's ``_version.py``, generated C
    sources.  Copying only those can never drag in another commit's code.
    """
    try:
        cp = subprocess.run(
            ["git", "ls-files", "-o", "-i", "--exclude-standard", "-z"],
            cwd=str(donor),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if cp.returncode != 0:
        return []
    out: list[Path] = []
    for rel in cp.stdout.split("\0"):
        rel = rel.strip()
        if not rel or _SKIP_ARTEFACT.search(rel):
            continue
        out.append(Path(rel))
    return out


def stage_build_artefacts(project_path: str | Path) -> int:
    """Give a source-only checkout the build output it needs to be importable.

    Repos with compiled extensions (sklearn, matplotlib, astropy) cannot be
    imported from ``testbeds/`` alone: there are no ``*.so`` files, and
    setuptools-scm's ``_version.py`` is generated at build time.  matplotlib
    fails on ``from . import _version`` before a single test runs, which makes
    every reproducer for it abort with an import error.

    The measurement tree holds a build of the same commit, so its git-ignored
    files are hard-linked in (falling back to a copy across filesystems).
    Untracked files never show up in ``git diff``, so the submitted patch is
    unaffected, and they are added to ``.git/info/exclude`` to keep
    ``git status`` clean.

    Refuses to touch anything unless both trees are on the same commit: a
    mismatched donor would silently import another instance's code, which is
    the exact failure this module already had to fix once.
    """
    root = Path(project_path)
    donor = _NATIVE_EXT_DONOR / root.name
    if not donor.is_dir():
        return 0
    if not _same_commit(donor, root):
        logger.warning(
            "[reproducer] {} is not at the same commit as {}, not staging its "
            "build artefacts",
            donor,
            root,
        )
        return 0

    artefacts = _donor_artefacts(donor)
    if not artefacts:
        return 0
    #: 只对带编译扩展的仓库投放。纯 python 仓库从源码树本来就能 import，
    #: 而它们的 ignored 文件里只有探针残留和 .tox 之类的垃圾。
    if not any(a.suffix == ".so" for a in artefacts):
        return 0

    staged: list[str] = []
    for rel in artefacts:
        src = donor / rel
        dst = root / rel
        if dst.exists() or not src.is_file():
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        try:
            os.link(src, dst)
        except FileExistsError:
            continue
        except OSError:
            try:
                copy2(src, dst)
            except OSError as e:
                logger.debug("could not stage {}: {}", rel, e)
                continue
        staged.append(str(rel))

    if staged:
        try:
            exclude = root / ".git" / "info" / "exclude"
            existing = exclude.read_text(encoding="utf-8") if exclude.is_file() else ""
            if "staged by v4 reproducer judge" not in existing:
                with exclude.open("a", encoding="utf-8") as f:
                    f.write("\n# staged by v4 reproducer judge\n")
                    f.write("\n".join(staged) + "\n")
        except OSError:
            pass
    return len(staged)


#: Backwards-compatible alias: earlier revisions only staged ``*.so``.
ensure_native_extensions = stage_build_artefacts


def prepare_reproducer_runtime(project_path: str | Path) -> None:
    """One-time per-process setup before the first reproducer run."""
    key = str(project_path)
    if key in _STAGED_PROJECTS:
        return
    _STAGED_PROJECTS.add(key)
    try:
        n = stage_build_artefacts(project_path)
        if n:
            logger.info(
                "[reproducer] staged {} build artefact(s) into {}", n, project_path
            )
    except Exception as e:  # noqa: BLE001 - never break the run over staging
        logger.warning("[reproducer] build artefact staging failed: {}", e)



class Task(ABC):
    @property
    @abstractmethod
    def project_path(self) -> str:
        raise NotImplementedError("abstract method")

    @abstractmethod
    def get_issue_statement(self) -> str:
        raise NotImplementedError("abstract method")

    @abstractmethod
    def setup_project(self) -> None:
        """Set up the project before starting to resolve the task."""
        raise NotImplementedError("abstract method")

    @abstractmethod
    def reset_project(self) -> None:
        """Reset project to initial state."""
        raise NotImplementedError("abstract method")

    @abstractmethod
    def validate(self, patch_content: str) -> tuple[bool, str, str, str]:
        """
        Returns:
            - Whether this patch has made the test suite pass.
            - Error message when running the test suite.
            - Path of written log file
        """
        raise NotImplementedError

    @contextmanager
    def apply_patch(self, patch_content: str) -> Generator[None, None, None]:
        try:
            with NamedTemporaryFile(buffering=0, suffix=".diff") as f:
                f.write(patch_content.encode())
                apply_cmd = ["git", "apply", f.name]
                subprocess.run(
                    apply_cmd,
                    capture_output=True,
                    text=True,
                    cwd=self.project_path,
                    check=True,
                )

            yield
        finally:
            with apputils.cd(self.project_path):
                apputils.repo_clean_changes()

    # TODO: remove this
    def clean_active_project_changes(self) -> None:
        with apputils.cd(self.project_path):
            apputils.repo_clean_changes()

    def execute_reproducer(
        self, test_content: str, patch_content: str | None = None
    ) -> ReproResult:
        raise NotImplementedError


@dataclass(kw_only=True)
class SweTask(Task):
    task_id: str
    problem_statement: str
    repo_path: str
    commit: str
    env_name: str
    repo_name: str
    repo_version: str
    pre_install_cmds: list[str]
    install_cmd: str
    test_cmd: str
    test_patch: str
    testcases_passing: list[str]
    testcases_failing: list[str]

    @property
    def project_path(self) -> str:
        return self.repo_path

    @project_path.setter
    def project_path(self, value: str) -> None:
        self.repo_path = value

    def get_issue_statement(self) -> str:
        return self.problem_statement

    def setup_project(self) -> None:
        # get the correct version of the project and commit-specific pip install
        task = self
        with apputils.cd(task.project_path):
            apputils.repo_reset_and_clean_checkout(task.commit)

        # Install task-specific dependencies
        do_install = (
            config.enable_sbfl
            or config.enable_validation
            or config.only_save_sbfl_result
            or config.reproduce_and_review
        )
        if do_install:
            self._do_install()

        # commit the current changes, so that resetting later do not erase them
        with apputils.cd(task.project_path):
            apputils.repo_commit_current_changes()

    def reset_project(self) -> None:
        with apputils.cd(self.repo_path):
            apputils.repo_reset_and_clean_checkout(self.commit)

    def _do_install(self):
        """Do left-over install commands after setting up.
        The commands being run here are 'pre_install' and 'install' defined in
        harness/constants.py file in SWE-bench.
        """
        task = self
        if not task.pre_install_cmds and not task.install_cmd:
            # no command for installation, skip
            return
        with apputils.cd(task.project_path):
            # (0) For matplotlib, qhull tarball download
            # just fails, so we need to pre-install the system version and use it
            if "matplotlib" in task.task_id:
                with open("mplsetup.cfg", "w") as f:
                    f.write("[libs]\nsystem_qhull = true")
            # (1) pre-install
            for cmd in task.pre_install_cmds:
                cp = apputils.run_string_cmd_in_conda(
                    cmd, task.env_name, capture_output=True, text=True
                )
                if cp.returncode != 0:
                    log_and_print(cp.stderr)
                    raise RuntimeError(f"Command {cmd} failed.")

            # (2) install
            cp = apputils.run_string_cmd_in_conda(
                task.install_cmd,
                task.env_name,
                capture_output=True,
                text=True,
            )
            if cp.returncode != 0:
                log_and_print(cp.stderr)
                raise RuntimeError(f"Command {task.install_cmd} failed.")
            # (3) xmlrunner for our custom run_test; coverage required for fault localization
            other_install_cmd = (
                "python -m pip install xmlrunner coverage pytest pytest-cov decorator"
            )
            cp = apputils.run_string_cmd_in_conda(
                other_install_cmd,
                task.env_name,
                capture_output=True,
                text=True,
            )
            if cp.returncode != 0:
                log_and_print(cp.stderr)
                raise RuntimeError(f"Command {other_install_cmd} failed.")

    def validate(self, patch_content: str) -> tuple[bool, str, str, str]:
        with self.apply_patch(patch_content):
            # NOTE: when doing validation with SWE-bench-docker, this apply_patch is
            # unnecessary since there is another copy of the project code inside the container.
            # However, we just leave it here since validation may happen on host machine as well.
            log_and_print("[Validation] Applied patch. Going to run test suite.")

            _, log_file = mkstemp(suffix=".log", prefix="pyval-", text=True)
            tests_passed, msg, orig_log_file = (
                self._run_test_suite_for_regression_docker(patch_content, log_file)
            )

        log_and_print(
            f"[Validation] Finishing. Result is {tests_passed}. Message: {msg}",
        )

        return tests_passed, msg, log_file, orig_log_file

    def _run_test_suite_for_regression_docker(
        self, patch_content: str, log_file: str
    ) -> tuple[bool, str, str]:
        # TODO: do not return original log file
        noop_patch = self.make_noop_patch(self.project_path)
        orig_status_map, orig_eval_log_content = self._run_test_suite_docker(noop_patch)
        _, orig_log_file = mkstemp(suffix=".log", prefix="pyval-", text=True)
        Path(orig_log_file).write_text(orig_eval_log_content)

        logger.info("Start running regression tests")

        status_map, eval_log_content = self._run_test_suite_docker(patch_content)
        Path(log_file).write_text(eval_log_content)

        bad_status = (TestStatus.FAILED.value, TestStatus.ERROR.value)
        failures = {test for test, status in status_map.items() if status in bad_status}
        orig_failures = {
            test for test, status in orig_status_map.items() if status in bad_status
        }

        have_additional_failures = bool(failures - orig_failures)

        logger.info(
            "Regression tests {}", "failed" if have_additional_failures else "passed"
        )

        if have_additional_failures:
            msg = "The patch caused some pre-existing tests to fail."
        else:
            msg = "The patch passed pre-existing tests."

        return not have_additional_failures, msg, orig_log_file

    @classmethod
    def make_noop_patch(cls, project_path: str) -> str:
        with TemporaryDirectory() as d:

            def run_command(cmd: list[str]) -> None:
                subprocess.run(cmd, cwd=d, check=True, stdout=DEVNULL, stderr=DEVNULL)

            gitignore_file = Path(project_path, ".gitignore")
            copy2(gitignore_file, d)

            run_command(["git", "init"])

            run_command(["git", "add", "."])
            run_command(["git", "commit", "-m", "first commit"])

            gitignore_content = gitignore_file.read_text()
            new_gitignore_content = f"{gitignore_content}\n"
            Path(d, ".gitignore").write_text(new_gitignore_content)

            run_command(["git", "add", "."])
            run_command(["git", "commit", "-m", "append new line to gitignore"])

            cp = subprocess.run(
                ["git", "diff", "HEAD~", "HEAD"],
                cwd=d,
                check=True,
                text=True,
                capture_output=True,
            )

            return cp.stdout

    def _run_test_suite_docker(self, patch_content) -> tuple[dict, str]:
        cache = getattr(self, "_regression_cache", {})

        if patch_content in cache:
            logger.debug("regression cache hit")
            return cache[patch_content]

        _, eval_log_content = run_pre_existing_tests(
            self.repo_name,
            self.repo_version,
            self.task_id,
            self.commit,
            self.test_patch,
            patch_content,
        )

        result = self.parse_eval_log(self.repo_name, eval_log_content), eval_log_content

        cache[patch_content] = result
        self._regression_cache = cache

        return result

    @classmethod
    def parse_eval_log(cls, repo: str, content: str) -> dict:
        parser = MAP_REPO_TO_PARSER[repo]
        content = content.split(f"{APPLY_PATCH_PASS} (pred)")[-1]
        return parser(content)

    def _run_test_suite_for_correctness_lcoal(self, log_file: str) -> tuple[bool, str]:
        """
        Run the developer test suite, and record pass/fail results.
        The goal is to check correctness of a patched program, while returning
        the error message from the failed tests.

        Returns:
            - True if all tests passed; False otherwise.
            - A message associated with the failure reason. Empty string if all tests passed.
        """
        TESTS_ERROR = ">>>>> Tests Errored"
        TESTS_FAILED = ">>>>> Some Tests Failed"
        TESTS_PASSED = ">>>>> All Tests Passed"
        TESTS_TIMEOUT = ">>>>> Tests Timed Out"

        error_message = ""

        # Run test suite and check whether passing tests still pass and
        # failing tests become passing.
        # This part is heavily referenced from SWE-bench code
        with app_utils.cd(self.project_path):
            try:
                cp = app_utils.run_string_cmd_in_conda(
                    self.test_cmd,
                    self.env_name,
                    timeout=config.test_exec_timeout,
                    capture_output=True,
                    text=True,
                )
                with open(log_file, "w") as f:
                    f.write("Output:\n")
                    f.write(cp.stdout)
                    f.write(cp.stderr)
                    if cp.returncode != 0:
                        f.write(f"\n{TESTS_FAILED}\n")
                    else:
                        f.write(f"\n{TESTS_PASSED}\n")
            except subprocess.TimeoutExpired:
                with open(log_file, "a") as f:
                    f.write(
                        f"{TESTS_TIMEOUT} after {config.test_exec_timeout} seconds\n"
                    )
            except Exception as e:

                # Test command run failed. This does not necessarily mean that tests
                # failed. However, we regard this as failure in execution.

                with open(log_file, "a") as f:
                    f.write(f"{TESTS_ERROR}: {e}")

        # Now test log has been written; process it
        eval_status, parse_ok = get_logs_eval(self.repo_name, log_file)
        log.log_and_print(f"[Run test-suite] Result of parsing test log: {parse_ok}")
        log.log_and_print(f"[Run test-suite] Eval status: {eval_status}")

        if not parse_ok:
            # log file says test execution has error
            with open(log_file) as f:
                error_message = f.read()
            return False, error_message

        eval_ref = {
            "FAIL_TO_PASS": self.testcases_failing,
            "PASS_TO_PASS": self.testcases_passing,
        }
        eval_result = get_eval_report(eval_status, eval_ref)
        log.log_and_print(f"[Run test-suite] Eval result: {eval_result}")

        resolution_status = get_resolution_status(eval_result)
        log.log_and_print(f"[Run test-suite] Resolution status: {resolution_status}")
        if resolution_status == ResolvedStatus.FULL:
            log.log_and_print("[Run test-suite] Returning True since all resolved.")
            return True, ""

        else:
            # FIXME: The current failure message is simple; maybe can add failure reasons to it
            log.log_and_print(
                "[Run test-suite] Returning False since some tests failed."
            )
            error_message = "Some tests have failed."
            return False, error_message

    def _run_reproducer(self, reproducer_file: str | PathLike) -> CompletedProcess:
        """
        Helper method for running reproducer.
        """
        return run_script_in_conda(
            [str(reproducer_file)],
            self.env_name,
            cwd=self.project_path,
            text=True,
            capture_output=True,
        )

    def _summarize_cp(self, cp: CompletedProcess) -> dict:
        """
        Helper method for running reproducer.
        """
        return {
            "passed": cp.returncode == 0,
            "raised_assertion_error": "AssertionError" in cp.stderr,
        }

    def execute_reproducer(
        self, test_content: str, patch_content: str | None = None
    ) -> ReproResult:
        cm = nullcontext() if patch_content is None else self.apply_patch(patch_content)

        prepare_reproducer_runtime(self.project_path)

        with cm:
            with NamedTemporaryFile(
                buffering=0, prefix="reproducer-", suffix=".py"
            ) as f:
                f.write(test_content.encode())
                try:
                    cp = run_script_in_conda(
                        [f.name],
                        self.env_name,
                        cwd=self.project_path,
                        text=True,
                        capture_output=True,
                        timeout=120,  # 2 min for reproducer should be enough
                        # Without this the reproducer imports whatever testbed
                        # the editable install is pinned to, not this one.
                        env=reproducer_env(self.project_path),
                    )
                    cp_stdout = cp.stdout
                    cp_stderr = cp.stderr
                    cp_returncode = cp.returncode
                except subprocess.TimeoutExpired:
                    cp_stdout = ""
                    cp_stderr = "Test execution timeout."
                    cp_returncode = -1

        # stderr can be very long; truncate it so we dont exceed model limit
        stderr_result = str(cp_stderr)
        stderr_lines = stderr_result.splitlines()
        if len(stderr_lines) > 100:
            # take first 50 and last 50 lines
            stderr_result = "\n".join(stderr_lines[:50] + ["..."] + stderr_lines[-50:])
        return ReproResult(cp_stdout, stderr_result, cp_returncode)

    def evaluate_reproducer(
        self,
        reproducer_file: str | PathLike,
        developer_patch_file: str | PathLike,
        report_dir: str | PathLike,
    ) -> None:
        """Run the reproducer with and without developer patch and dump reports.

        Assume that the project has already been set up with setup_project().
        """

        buggy_cp = self._run_reproducer(reproducer_file)

        subprocess.run(
            ["git", "apply", developer_patch_file], cwd=self.project_path, check=True
        )
        try:
            fixed_cp = self._run_reproducer(reproducer_file)
        finally:
            subprocess.run(
                ["git", "apply", "-R", developer_patch_file],
                cwd=self.project_path,
                check=True,
            )

        Path(report_dir, "buggy.out").write_text(buggy_cp.stdout)
        Path(report_dir, "buggy.err").write_text(buggy_cp.stderr)
        Path(report_dir, "fixed.out").write_text(fixed_cp.stdout)
        Path(report_dir, "fixed.err").write_text(fixed_cp.stderr)

        buggy_summary = self._summarize_cp(buggy_cp)
        fixed_summary = self._summarize_cp(fixed_cp)
        summary = {
            "buggy_summary": buggy_summary,
            "fixed_summary": fixed_summary,
            "reproduced_by_returncode": (
                buggy_cp.returncode != 0 and fixed_cp.returncode == 0
            ),
            "reproduced_by_assertion_error": (
                buggy_summary["raised_assertion_error"]
                and not fixed_summary["raised_assertion_error"]
            ),
        }
        Path(report_dir, "summary.json").write_text(json.dumps(summary, indent=4))


@dataclass(kw_only=True)
class PlainTask(Task):
    """
    Tasks that only contain a codebase and an issue descripion (no test suite).
    """

    commit_hash: str
    local_path: str
    problem_statement: str

    @property
    def project_path(self) -> str:
        return self.local_path

    def setup_project(self) -> None:
        with apputils.cd(self.project_path):
            apputils.repo_reset_and_clean_checkout(self.commit_hash)

    def reset_project(self) -> None:
        with apputils.cd(self.project_path):
            apputils.repo_reset_and_clean_checkout(self.commit_hash)

    def get_issue_statement(self) -> str:
        return self.problem_statement

    def validate(self, patch_content: str) -> tuple[bool, str, str, str]:
        raise NotImplementedError("Cannot do validation for live issues for now")

    def execute_reproducer(
        self, test_content: str, patch_content: str | None = None
    ) -> ReproResult:
        """
        PlainTask（local-issue / github-issue 用）没有 conda 环境，
        因此直接用当前解释器（sys.executable）在 project_path 下跑临时 reproducer。

        上游版本没有实现这个方法，会落到 Task 基类抛 `NotImplementedError()`
        （参数为空），表现为日志里只有
        `Task xxx failed with exception: .` 且没有 traceback。
        """
        cm = nullcontext() if patch_content is None else self.apply_patch(patch_content)

        with cm:
            with NamedTemporaryFile(
                buffering=0,
                prefix="reproducer-",
                suffix=".py",
                delete=False,
                dir=self.project_path,
            ) as f:
                f.write(test_content.encode())
                reproducer_path = f.name
            try:
                cp = subprocess.run(
                    [sys.executable, reproducer_path],
                    cwd=self.project_path,
                    text=True,
                    capture_output=True,
                    timeout=120,  # 2 min for reproducer should be enough
                )
                cp_stdout = cp.stdout
                cp_stderr = cp.stderr
                cp_returncode = cp.returncode
            except subprocess.TimeoutExpired:
                cp_stdout = ""
                cp_stderr = "Test execution timeout."
                cp_returncode = -1
            finally:
                Path(reproducer_path).unlink(missing_ok=True)

        # stderr can be very long; truncate it so we dont exceed model limit
        stderr_result = str(cp_stderr)
        stderr_lines = stderr_result.splitlines()
        if len(stderr_lines) > 100:
            # take first 50 and last 50 lines
            stderr_result = "\n".join(stderr_lines[:50] + ["..."] + stderr_lines[-50:])
        return ReproResult(cp_stdout, stderr_result, cp_returncode)
