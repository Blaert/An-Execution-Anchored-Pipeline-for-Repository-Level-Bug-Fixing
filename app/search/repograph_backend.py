"""RepoGraph adapter for AutoCodeRover.

This is the piece the RepoGraph release does *not* ship.

Paper: Ouyang et al., "RepoGraph: Enhancing AI Software Engineering with
Repository-level Code Graph", ICLR 2025 (arXiv:2410.14684).  Sec. 3.3 describes
two integration paradigms; for the *agentic* one it says the only change is a
new action in the action space:

    search_repo(search_term)  ->  ego-graph of `search_term`

Upstream (github.com/ozyyshr/RepoGraph) provides that action for SWE-agent
(`SWE-agent/sweagent/environment/retrieve_graph.py` + the `search_repo` command
in `config/default.yaml`) and a *procedural* variant for Agentless
(`agentless/fl/localize.py::retrieve_graph`).  There is no AutoCodeRover adapter
in the release -- this module supplies it, following the SWE-agent shape: one
extra action, executed by the host program rather than by the shell.

--------------------------------------------------------------------------
Why the tagging stage is re-implemented instead of imported
--------------------------------------------------------------------------
Upstream's `repograph/construct_graph.py` defines the tag stage we want
(tree-sitter query for defs + calls, builtins filtering, pygments backfill) but
its driver has four reproduced defects on this machine (see the checks in
`verify_repograph_acr.py`):

1. `CodeGraph.get_code_graph()` raises
   `TypeError: tuple indices must be integers or slices, not str`:
   `tag_to_graph()` indexes the `Tag` *namedtuple* with string keys.

2. Even with that fixed, `tag_to_graph()` keys nodes by *symbol name*:

       G.add_node(tag['name'], ...)
       for tag in tags_ref:
           for tag_def in tags_def:
               if tag['name'] == tag_def['name']:
                   G.add_edge(tag['name'], tag_def['name'])   # n -> n : self-loop

   A `ref` tag and its `def` tag share the same key, so every invoke edge
   degenerates to a self-loop and no cross-node relation survives.  This is why
   the Agentless adapter never actually uses the pickled graph either
   (`retrieve_graph()` takes `code_graph` and ignores it).

3. `get_tags_raw()` decides "is this a class or a function" from the *text* of
   the line -- `'class ' in codelines[line]`.  Any identifier containing
   `class ` (e.g. `model_class = self.get_registered_model(...)`) is therefore
   treated as a class, the following `structure_classes[name]['methods']`
   lookup raises `KeyError`, and because the per-file loop has no error
   isolation the exception discards **every tag of the whole repository**
   (observed: 44/2537 files on django-11019, 1/76 on psf/requests).

4. `get_tags_raw()` does `deepcopy(self.structure)` per file, where `structure`
   embeds every file's full source: O(files x total_LOC) tagging time.

The tag *semantics* are worth keeping, so this module ports the query and the
filtering but fixes the driver:

* def/ref detection comes from the tree-sitter node type
  (`node.parent.type == "class_definition"`), not from a substring test;
* line numbers come from the node's own range, not from a second AST pass;
* failures are isolated per file, so one unparseable file costs only itself;
* no `structure` dict and no `deepcopy`, so cost is linear in repository size.

Graph shape (paper Sec. 3.2, adapted to what a patching agent needs):

    def node = (rel_fname, start_line) of a function/method/class definition
    ref node = (rel_fname, line) of a call site
    edge     = def -> ref                       (E_invoke)

Retrieval answers "who uses this symbol": for a search term it returns the
definition(s) plus the functions/methods enclosing every reference -- the
in-edges.  Upstream's Agentless adapter returns exactly the same set
(`retrieve_graph()` maps each `ref` back to its enclosing function), and that is
what `search_repo` gives the SWE-agent agent.  Depth 2 re-applies the operator
to the hop-1 callers.

Only Python is supported, same as upstream.

--------------------------------------------------------------------------
fix arm (`auto-code-rover_fix`): what the baseline run showed
--------------------------------------------------------------------------
This module is the file the fix arm changes.  The 300-instance baseline
(`runs/lite300/acr_repograph`, 141/297 resolved) says the action was almost
never used and, when it was, it mostly handed back test code:

  * 48 calls over 297 instances -- 43 instances (14.7%) touched it at all, and
    it was 1.5% of the 3246 dispatched search calls;
  * 46.4% of the rendered blocks (179/386) were files under `tests/`;
  * after the graph call the agent opened 57 source files and **zero** test
    files, so those blocks were pure budget;
  * where a symbol is popular the effect is severe: one `ref` set had 309
    callers, 290 of them tests.

The fixes, each switchable, are documented at the function that implements
them and summarised in `acr_repograph_fix.md`: drop test neighbours, add the
out-edge (callee) section the release never queries, rank by proximity instead
of path order, give each section a character share, suggest spellings on a
miss, and accept several terms per call.  Nothing outside this file's retrieval
behaviour changes -- the ACR search loop, dispatch and patch selection are the
original code, byte for byte.
"""

from __future__ import annotations

import ast
import bisect
import builtins
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# configuration (all overridable through the environment)
# --------------------------------------------------------------------------- #

DEFAULT_INDEX_DIR = os.path.expanduser("~/Albert/_albert_final/RepoGraph/index")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


# Safety valve for pathological checkouts (e.g. a vendored node_modules that is
# somehow full of .py files).  Tagging is linear, so this is generous.
MAX_FILES = _env_int("REPOGRAPH_MAX_FILES", 20000)


def enabled() -> bool:
    return os.environ.get("ACR_REPOGRAPH", "1").strip().lower() not in ("0", "false", "no", "off")


def default_depth() -> int:
    return max(1, min(_env_int("REPOGRAPH_DEPTH", 1), 2))


def max_chars() -> int:
    return _env_int("REPOGRAPH_MAX_CHARS", 12000)


def item_head() -> int:
    return _env_int("REPOGRAPH_ITEM_HEAD_LINES", 60)


def item_tail() -> int:
    return _env_int("REPOGRAPH_ITEM_TAIL_LINES", 15)


def tagger_mode() -> str:
    return os.environ.get("REPOGRAPH_TAGGER", "auto").strip().lower()


def caller_sig_lines() -> int:
    """Hard ceiling on a caller declaration's length.

    This is a safety valve for malformed blocks, not a typical length: real
    signatures run 1-4 lines, but a heavily parametrised one is longer
    (`pytest.Function.__init__` needs 12) and must still reach its closing
    colon or the declaration comes out truncated mid-parameter.
    """
    return max(2, _env_int("REPOGRAPH_CALLER_SIG_LINES", 20))


def payload_mode() -> str:
    """`signature` (default) or `full`.

    `signature` keeps only the declaration of a neighbour, on the reasoning that
    the graph's job is to say *where* a dependency lives and the agent already
    has `view_code` / `locate_snippet_in_file` to open it.  `full` restores the
    pre-L0 shape where every neighbour carried up to `head+tail` lines of
    source.  Kept as an env switch so the two payload shapes can be compared
    without touching the code path that builds them.
    """
    mode = os.environ.get("REPOGRAPH_PAYLOAD", "signature").strip().lower()
    return "full" if mode in ("full", "all", "body") else "signature"


# --------------------------------------------------------------------------- #
# fix-arm additions
#
# Everything below this line exists only in the `auto-code-rover_fix` arm; the
# upstream adapter stops at `payload_mode()`.  Each knob is documented with the
# measurement that motivated it, and every one of them can be switched off to
# recover the pre-fix behaviour.  The full write-up, including the numbers, is
# in `acr_repograph_fix.md` next to the repository root.
# --------------------------------------------------------------------------- #


def drop_test_callers() -> bool:
    """Skip call sites that live in test files (default: on).

    Measured on the 300-instance baseline (`runs/lite300/acr_repograph`,
    43 instances used the graph, 268 rendered blocks):

      * 34.5% of all payload characters came from test files -- 204,520 of
        592k chars for a single longest-payload per instance;
      * resolving every `ref` tag to its enclosing function gives 342 caller
        entities across a 12-instance deep sample, of which 308 (90.1%) sit
        under `tests/` or in `test_*.py`;
      * the pathological case is a popular symbol: one `ref` set held 309
        callers of which 290 were tests, i.e. the 12k character budget was
        spent almost entirely on test code;
      * after the graph call the agent opened 57 source files and **0** test
        files.  The test blocks were never read.

    ACR's own system prompt for the search agent says "Do not worry about test
    files"; the graph was handing it test files anyway.  Dropping them raises
    the signal density of the section that remains (`REPOGRAPH_DROP_TEST_CALLERS=0`
    restores the old behaviour for ablation).
    """
    return os.environ.get("REPOGRAPH_DROP_TEST_CALLERS", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def add_dependencies() -> bool:
    """Emit the out-edge (callee) section (default: on).

    The release's action answers "who uses this symbol" -- an in-edge query.
    For the actual job (deciding *where* to patch) the out-edges matter more:
    to fix `_separable` you need `_operators` and `_coord_matrix`, which the
    caller list never mentions and which no other ACR action can enumerate
    without reading the body first.  Offline check on 12 real queries from the
    baseline: 9/12 have non-empty out-edges, median 4 callees, median 286 chars
    when rendered as declarations, so the section costs one definition body and
    fits well inside the existing budget.  `REPOGRAPH_DEPS=0` disables it.
    """
    return os.environ.get("REPOGRAPH_DEPS", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def max_defs() -> int:
    """Cap on the definition section.

    Deliberately loose.  A first draft capped it at 3 and *lost* gold files:
    `id_for_label`, `has_key` and `_print_Sum` each have 7-12 same-named
    definitions (one per widget/cache backend/printer), the gold file sits in
    the middle of the alphabetical run, and the cap silently dropped it -- DEF
    hit rate fell 86.5% -> 78.4% on the 40 real queries.  The section budget
    below is the real limiter; this is only a guard against a pathological
    duplicate-name explosion.
    """
    return max(1, _env_int("REPOGRAPH_MAX_DEFS", 12))


def section_share(name: str, default: float) -> float:
    """Fraction of the character budget a section may take.

    Without a per-section share the first section eats the budget and the later
    ones degrade to a truncation notice.  The splits bias towards the definition
    (the only section that carries source) and guarantee the dependency section
    survives, because that is the information no other ACR action provides.
    """
    raw = os.environ.get(f"REPOGRAPH_SHARE_{name.upper()}", "").strip()
    try:
        val = float(raw) if raw else default
    except ValueError:
        val = default
    return min(1.0, max(0.05, val))


def dedupe_per_name() -> int:
    """How many definitions to keep per symbol name in DEPENDENCY / CALLER.

    0 (default) keeps every one.  A name resolves to *every* definition with
    that name, so `model.check()` in a body yields four `check` blocks
    (`BaseModelAdminChecks`, `ModelAdminChecks`, `InlineModelAdminChecks`, ...).
    Capping that looked like an easy win, and it does cut the section by ~20%
    (289 -> 231 blocks over 40 real queries), but it also dropped DEPENDENCY's
    gold-file hit rate from 61.8% to 55.9%: the definition that mattered was the
    one being culled.  Since the payload peaks at 9.6k of the 12k budget, there
    is no pressure to save the space, so the default is off.  Set
    `REPOGRAPH_DEDUPE_NAMES=2` to trade recall for compactness.
    """
    return max(0, _env_int("REPOGRAPH_DEDUPE_NAMES", 0))


def max_callers() -> int:
    """Cap on the caller section.

    Caller counts are extremely long-tailed (median 2, max 309 in the same
    sample).  A cap keeps one popular symbol from consuming the whole budget.
    """
    return max(1, _env_int("REPOGRAPH_MAX_CALLERS", 12))


def max_callees() -> int:
    return max(1, _env_int("REPOGRAPH_MAX_CALLEES", 12))


def suggest_limit() -> int:
    return max(0, _env_int("REPOGRAPH_SUGGEST", 5))


def multi_term_enabled() -> bool:
    """Allow `search_term` to carry several comma-separated symbols."""
    return os.environ.get("REPOGRAPH_MULTI_TERM", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


_TEST_PATH_RE = re.compile(
    r"(^|/)(tests?|testing|test_[^/]*)/"
    r"|(^|/)test_[^/]+\.py$"
    r"|_tests?\.py$"
    r"|(^|/)conftest\.py$"
)


def is_test_path(rel: str) -> bool:
    """True for test/CI-only paths, by the usual SWE-bench repository layouts."""
    return bool(_TEST_PATH_RE.search(rel.replace("\\", "/")))


PROMPT_LINE = (
    "trace_graph(search_term: str): searches in the current repository with a "
    "specific function or class, and returns its graph neighbourhood -- the definition "
    "with its source, the functions/methods that definition CALLS (its dependencies), "
    "and the functions/methods that reference or call it (its callers), each with "
    "file:line and declaration. Several related symbols may be looked up in one call, "
    "separated by commas, e.g. trace_graph(\"parse_date, _parse_date_token\"). "
    "Always try to use the most "
    "related and key FUNCTIONS or CLASSES as search terms, and look up related context "
    "with it before settling on bug locations."
)
# Wording is taken from the RepoGraph release's own SWE-agent prompt
# (`SWE-agent/config/default.yaml`):
#   search_repo:
#     docstring: searches in the current repository with a specific function or
#                class, and returns the def and ref relations for the search term.
#   instruction 6: "Before you proceed to edit, always look up for related
#                   context using `search_repo` commands."
#   instruction 7: "Always try to use the most related and key FUNCTIONS or
#                   CLASSES as search terms when leveraging search commands."
# Keeping the same wording keeps the ACR arm comparable to the released
# SWE-agent arm instead of inventing a stronger/weaker advertisement.
#
# One deliberate departure.  The release's docstring stops at "def and ref
# relations" and promises nothing about the payload; an earlier draft of this
# line added "with source code", which the pre-L0 payload honoured by rendering
# up to 75 lines per neighbour.  Now that a definition carries its body and a
# neighbour carries only its declaration, the sentence has to say so: a model
# told "with source code" would keep reading for bodies that are not there
# instead of issuing the `view_code` call that fetches one.


def select_snippet() -> str:
    """Extra line for `agent_search.SELECT_PROMPT` (bullet list style)."""
    return "\n- " + PROMPT_LINE if enabled() else ""


def select_instruction() -> str:
    """The release's own nudge, appended to ACR's instruction block.

    `SWE-agent/config/default.yaml` instruction 6 reads, verbatim: "Before you
    proceed to edit, always look up for related context using `search_repo`
    commands."  The action alone (a ninth bullet in a menu of familiar tools)
    was selected in 1 of 24 instances / 199 dispatched calls, so the released
    instruction is ported too instead of being paraphrased weaker.
    """
    if not enabled():
        return ""
    return (
        "\n\nBefore you proceed to edit, always look up for related context using "
        "`trace_graph` commands."
    )


def analyze_select_nudge() -> str:
    """Nudge appended to `agent_search.ANALYZE_AND_SELECT_PROMPT`.

    The first-round menu and the release's instruction are already in place, so
    why another line?  Because only the *first* round carries them: from round
    two on, the selector sees `ANALYZE_AND_SELECT_PROMPT` ("construct search API
    calls ..."), which names no action at all, and the graph is the newest and
    least familiar of the nine.  The three probing runs measure the effect of
    saying it vs. not:
        runs/lite300/acr_repograph_trigger   1/24 instances used the graph (4.2%)
        runs/lite300/acr_repograph_trigger2  1/24 (4.2%)
        runs/lite300/acr_repograph_trigger3  5/24 (20.8%)  <- instruction added
    Same model, same tasks, same payload; the only difference was that the
    graph was named in the prompt.  Restating it in the later rounds targets the
    remaining gap without touching how ACR chooses or executes actions.
    """
    if not enabled():
        return ""
    return (
        "\n\nIf the context so far still does not show how a function connects to the "
        "rest of the code, look its name up with trace_graph: it returns the "
        "definition together with what that definition calls and what calls it, in one "
        "call. Do this before settling on the bug locations."
    )


def proxy_snippet() -> str:
    """Extra line for `agent_proxy.PROXY_PROMPT` (bare signature list style)."""
    return "\ntrace_graph(search_term: str)" if enabled() else ""


# --------------------------------------------------------------------------- #
# NOTE: provider-native tool-call markup is deliberately left alone
# --------------------------------------------------------------------------- #
#
# The DeepSeek endpoint used here often answers in its own tool-call syntax
# (a wrapper element carrying `invoke name="trace_graph"`, either with
# `parameter` sub-elements or with the whole call inside the name attribute).
# An earlier draft of this module rewrote that markup into plain `name(args)`
# text before it reached `agent_proxy`.  Measurement on the 300-instance
# baseline run (`runs/lite300/acr`, 1483 search rounds) shows the rewrite is
# unnecessary, and any rewrite would perturb the baseline arm of the A/B:
#
#   * 1115/1483 rounds (75%) end with such markup in the last assistant
#     message (535 inline form, 580 parameter form);
#   * of those, 1101 extract *exactly* as many calls as the model wrote,
#     4 lose one, 9 gain one (3451 written -> 3099 extracted, 98.7% exact);
#   * zero markup rounds end with `API_calls: []`.
#
# So `agent_proxy` reads the markup fine and the text is passed through as-is.
#
# There is a separate, pre-existing loss that is *not* about markup: the search
# loop never proxies the **analyze** response, so a call the model writes only
# there is dropped unless the following select response repeats it (measured:
# 475 such rounds, 360 recovered, 242 losing >=1 call).  That is identical for
# every action, i.e. part of AutoCodeRover's own behaviour, so it is left
# untouched -- see `analyze_hoist.py` for the measurement.

# --------------------------------------------------------------------------- #
# data model
# --------------------------------------------------------------------------- #

BUILTIN_NAMES = (
    set(dir(builtins))
    | set(dir(list))
    | set(dir(dict))
    | set(dir(set))
    | set(dir(str))
    | set(dir(tuple))
    | set(dir(object))
)


def _norm_lines(value) -> list[int]:
    """Normalise a tag's `line` field to a list of positive ints.

    Upstream is inconsistent here: `get_tags_raw()` yields `line` as an int in
    some paths, as a **list of ints** when it aggregates several reference lines
    under one tag, and as `-1` for the pygments-only fallback.  Anything that
    stores a raw `line` must go through this first.
    """
    if isinstance(value, bool):
        return []
    if isinstance(value, int):
        return [value] if value > 0 else []
    if isinstance(value, (list, tuple, set)):
        return sorted({x for x in value if isinstance(x, int) and not isinstance(x, bool) and x > 0})
    return []


@dataclass
class Entity:
    """A definition node: function, method or class, with its source lines."""

    rel: str
    name: str
    kind: str  # "class" | "function" | "method"
    start: int
    end: int
    owner: str
    lines: list[str]

    @property
    def key(self) -> tuple[str, int, str]:
        return (self.rel, self.start, self.name)


def _signature(ent: Entity, max_lines: int | None = None) -> str:
    """The declaration line(s) of `ent`: everything up to the closing colon.

    Multi-line signatures (`def f(\\n  a,\\n  b,\\n):`) are followed until the
    bracket depth returns to zero, capped at `max_lines` so a malformed block
    cannot drag its whole body in.  Comments are stripped before the `:` check
    because `def f(x):  # noqa` is far more common than a wrapped signature.
    """
    limit = max_lines or caller_sig_lines()
    picked: list[str] = []
    depth = 0
    for ln in ent.lines:
        picked.append(ln)
        depth += sum(ln.count(c) for c in "([{") - sum(ln.count(c) for c in ")]}")
        if depth <= 0 and ln.split("#", 1)[0].rstrip().endswith(":"):
            break
        if len(picked) >= limit:
            if len(ent.lines) > len(picked):
                picked.append("    ...")
            break
    if not picked:
        return ent.lines[0] if ent.lines else ""
    return "\n".join(picked)


def _parse_python_file(rel: str, text: str) -> list[Entity]:
    """Port of upstream `repograph/utils.py::parse_python_file`.

    Same semantics (classes with nested methods, top-level functions, 1-based
    inclusive line ranges), but tolerant of `async def` and of a missing
    `end_lineno`.
    """
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []

    lines = text.splitlines()
    out: list[Entity] = []
    method_ids: set[int] = set()

    def src(start: int, end: int) -> list[str]:
        start = max(1, start)
        end = min(len(lines), max(end, start))
        return lines[start - 1 : end]

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            end = getattr(node, "end_lineno", None) or node.lineno
            out.append(
                Entity(rel, node.name, "class", node.lineno, end, "", src(node.lineno, end))
            )
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    s_end = getattr(sub, "end_lineno", None) or sub.lineno
                    method_ids.add(id(sub))
                    out.append(
                        Entity(
                            rel,
                            sub.name,
                            "method",
                            sub.lineno,
                            s_end,
                            node.name,
                            src(sub.lineno, s_end),
                        )
                    )

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if id(node) in method_ids:
                continue
            end = getattr(node, "end_lineno", None) or node.lineno
            out.append(
                Entity(rel, node.name, "function", node.lineno, end, "", src(node.lineno, end))
            )

    return out


# --------------------------------------------------------------------------- #
# tag production: tree-sitter (port of upstream's query), with an ast fallback
# --------------------------------------------------------------------------- #

# Verbatim from upstream `construct_graph.CodeGraph.get_tags_raw`.
_TAGS_QUERY = """
(class_definition
  name: (identifier) @name.definition.class) @definition.class

(function_definition
  name: (identifier) @name.definition.function) @definition.function

(call
  function: [
      (identifier) @name.reference.call
      (attribute
          attribute: (identifier) @name.reference.call)
  ]) @reference.call
"""

# Directories that never contain project source worth indexing.
_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".tox",
    ".nox",
    ".mypy_cache",
    ".pytest_cache",
    "node_modules",
    "build",
    "dist",
    "_build",
    "venv",
    ".venv",
    "site-packages",
}


def _py_files(root: str) -> list[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fn in filenames:
            if fn.endswith(".py"):
                out.append(os.path.join(dirpath, fn))
    return sorted(out)


def _stdlib_names(text: str) -> set[str]:
    """Names imported from the standard library (static, no `exec`).

    Upstream's `std_proj_funcs()` `eval()`s the target repository's import
    statements, i.e. it executes untrusted code inside the agent's process.  The
    same information is available statically, and that is what `REPOGRAPH_STD_FILTER=1`
    uses when filtering reference tags.
    """
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return set()
    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in stdlib:
                    names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in stdlib:
                for alias in node.names:
                    names.add(alias.asname or alias.name)
    return names


def _tags_one_file(path: str, rel: str) -> list[dict]:
    """Tags for one file, mirroring upstream's `get_tags_raw()` semantics."""
    from grep_ast import filename_to_lang  # noqa: PLC0415
    from tree_sitter_languages import get_language, get_parser  # noqa: PLC0415

    lang = filename_to_lang(path)
    if not lang:
        return []

    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    if not text:
        return []

    # Upstream rewrites a handful of tokens before parsing (py2-isms, `print`
    # statements, `except (A as B)`).  It keeps a separate 1-based file-lines
    # list for reporting; we take line numbers from the parsed node itself, so
    # only the parse input needs patching.
    src = text
    src = src.replace("\ufeff", "")
    src = src.replace("constants.False", "_False").replace("constants.True", "_True")
    src = src.replace("False", "_False").replace("True", "_True")
    src = src.replace("DOMAIN\\username", "DOMAIN\\\\username")
    src = src.replace("Error, ", "Error as ").replace("Exception, ", "Exception as ")
    src = src.replace("print ", "yield ")
    src = src.replace("raise AttributeError as aname", "raise AttributeError")

    language = get_language(lang)
    parser = get_parser(lang)
    tree = parser.parse(bytes(src, "utf-8"))
    query = language.query(_TAGS_QUERY)

    std_names = _stdlib_names(text) if os.environ.get("REPOGRAPH_STD_FILTER", "0").strip() == "1" else set()

    tags: list[dict] = []
    saw: set[str] = set()

    for node, capture in query.captures(tree.root_node):
        if capture.startswith("name.definition."):
            kind = "def"
        elif capture.startswith("name.reference."):
            kind = "ref"
        else:
            continue

        name = node.text.decode("utf-8", errors="replace")
        if not name or name in BUILTIN_NAMES or name in std_names:
            continue

        saw.add(kind)

        if kind == "def":
            # The captured identifier's parent IS the definition node, so its
            # range is the definition's range.  This replaces upstream's
            # `'class ' in line` heuristic (see module docstring, defect 3).
            stmt = node.parent
            if stmt is None:
                continue
            is_class = stmt.type == "class_definition"
            tags.append(
                {
                    "rel_fname": rel,
                    "name": name,
                    "kind": "def",
                    "category": "class" if is_class else "function",
                    "line": stmt.start_point[0] + 1,
                    "end_line": stmt.end_point[0] + 1,
                }
            )
        else:
            tags.append(
                {
                    "rel_fname": rel,
                    "name": name,
                    "kind": "ref",
                    "category": "function",
                    "line": node.start_point[0] + 1,
                }
            )

    if "ref" in saw or "def" not in saw:
        return tags

    # A file with definitions but no recognisable call (pure data module, or a
    # language whose grammar has no `call` node): backfill references with
    # pygments, exactly as upstream does.
    try:
        from pygments.lexers import guess_lexer_for_filename  # noqa: PLC0415
        from pygments.token import Token  # noqa: PLC0415
        from pygments.util import ClassNotFound  # noqa: PLC0415

        lexer = guess_lexer_for_filename(path, text)
    except Exception:  # noqa: BLE001 - lexer guess is best effort
        return tags

    for token_type, token_text in lexer.get_tokens(text):
        if token_type in Token.Name and token_text and token_text not in BUILTIN_NAMES:
            tags.append(
                {
                    "rel_fname": rel,
                    "name": token_text,
                    "kind": "ref",
                    "category": "function",
                    "line": -1,  # unknown; dropped by _norm_lines
                }
            )
    return tags


def _tags_via_treesitter(root: str) -> list[dict]:
    """Run the ported tag stage, isolating failures per file."""
    files = _py_files(root)
    if not files:
        return []
    if len(files) > MAX_FILES:
        raise RuntimeError(f"{len(files)} python files exceeds REPOGRAPH_MAX_FILES={MAX_FILES}")

    tags: list[dict] = []
    failures: list[str] = []
    for path in files:
        rel = os.path.relpath(path, root)
        try:
            tags.extend(_tags_one_file(path, rel))
        except Exception as exc:  # noqa: BLE001 - one bad file must not kill the build
            failures.append(f"{rel}: {exc!r}")

    if failures:
        print(
            f"[repograph] tree-sitter tagger: {len(failures)}/{len(files)} file(s) failed, "
            f"first={failures[0]}",
            file=sys.stderr,
        )
    if not tags:
        raise RuntimeError(f"tree-sitter tagger produced no tags ({len(failures)} file failures)")
    return tags


def _tags_via_ast(root: str) -> list[dict]:
    """Dependency-free fallback tagger (defs + name references).

    Only used when tree-sitter is unavailable, when `REPOGRAPH_TAGGER=ast` is
    requested, or when the checkout exceeds `REPOGRAPH_MAX_FILES`.  It is much
    noisier than the tree-sitter path -- every `Name`/`Attribute` load becomes a
    reference, so calls cannot be distinguished from mentions -- which is why
    `auto` prefers tree-sitter even on large repositories.
    """
    tags: list[dict] = []
    for path in _py_files(root):
        rel = os.path.relpath(path, root)
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(text)
        except (OSError, SyntaxError, ValueError):
            continue

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                is_class = isinstance(node, ast.ClassDef)
                tags.append(
                    {
                        "rel_fname": rel,
                        "name": node.name,
                        "kind": "def",
                        "category": "class" if is_class else "function",
                        "line": node.lineno,
                        "end_line": getattr(node, "end_lineno", None) or node.lineno,
                    }
                )
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id in BUILTIN_NAMES:
                    continue
                tags.append(
                    {
                        "rel_fname": rel,
                        "name": node.id,
                        "kind": "ref",
                        "category": "function",
                        "line": node.lineno,
                    }
                )
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                if node.attr in BUILTIN_NAMES:
                    continue
                tags.append(
                    {
                        "rel_fname": rel,
                        "name": node.attr,
                        "kind": "ref",
                        "category": "function",
                        "line": node.lineno,
                    }
                )
    return tags


def build_tags(root: str) -> tuple[list[dict], str]:
    """Return (tags, tagger_name).

    `REPOGRAPH_TAGGER`:
      * `auto` (default) -- tree-sitter when importable, else pure ast
      * `upstream` / `treesitter` -- force tree-sitter (kept for the name used by
        the RepoGraph release)
      * `ast` -- force the dependency-free fallback
    """
    root = os.path.normpath(os.path.abspath(root))
    mode = tagger_mode()

    if mode in ("ast", "none"):
        return _tags_via_ast(root), "ast"

    try:
        return _tags_via_treesitter(root), "treesitter"
    except Exception as exc:  # noqa: BLE001 - degrade, never break a run
        if mode in ("upstream", "treesitter"):
            raise
        print(f"[repograph] tree-sitter tagger failed ({exc!r}); falling back to ast", file=sys.stderr)
        return _tags_via_ast(root), "ast"


# --------------------------------------------------------------------------- #
# index
# --------------------------------------------------------------------------- #


def _repo_key(root: str) -> str:
    name = os.path.basename(os.path.normpath(root)) or "repo"
    try:
        sha = subprocess.run(
            ["git", "-C", root, "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        sha = ""
    if not sha:
        sha = "wt%d" % int(os.path.getmtime(root))
    return f"{name}__{sha}"


@dataclass
class RepoGraphIndex:
    root: str
    tags: list[dict]
    entities: dict[str, list[Entity]]
    tagger: str = "unknown"

    def __post_init__(self) -> None:
        self._defs: dict[str, list[dict]] = defaultdict(list)
        self._refs: dict[str, list[dict]] = defaultdict(list)
        for t in self.tags:
            lines = _norm_lines(t.get("line"))
            if not lines:
                continue
            if t.get("kind") == "def":
                self._defs[t["name"]].append({**t, "line": lines[0]})
            else:
                # a tag may carry several reference lines (upstream aggregates)
                for ln in lines:
                    self._refs[t["name"]].append({**t, "line": ln})
        self._by_file: dict[str, list[Entity]] = {
            rel: sorted(ents, key=lambda e: (e.start, -e.end)) for rel, ents in self.entities.items()
        }
        # Built on first out-edge query: a (line -> name) inverted index per
        # file.  Lazy because sympy-scale indexes hold ~800k ref tags and most
        # queries never need the reverse direction.
        self._refs_by_file: dict[str, tuple[list[int], list[tuple[int, str]]]] | None = None

    # -- basic lookups ----------------------------------------------------- #

    def enclosing(self, rel: str, line: int) -> Entity | None:
        """Innermost definition containing `line` in file `rel`."""
        best = None
        for ent in self._by_file.get(rel, ()):  # type: ignore[union-attr]
            if ent.start <= line <= ent.end:
                if best is None or (ent.end - ent.start) < (best.end - best.start):
                    best = ent
        return best

    def definition_entities(self, name: str) -> list[Entity]:
        out, seen = [], set()
        for t in self._defs.get(name, []):
            ent = self.enclosing(t["rel_fname"], t["line"])
            if ent is None:
                cands = [e for e in self._by_file.get(t["rel_fname"], ()) if e.start == t["line"]]
                ent = cands[0] if cands else None
            if ent is not None and ent.key not in seen:
                seen.add(ent.key)
                out.append(ent)
        return out

    def callers(self, name: str, exclude: set | None = None) -> list[Entity]:
        """Functions/methods that reference `name` (in-edges of the graph)."""
        out, seen = [], set(exclude or ())
        for t in self._refs.get(name, []):
            rel, line = t["rel_fname"], t["line"]
            if not isinstance(line, int) or line <= 0:
                continue
            ent = self.enclosing(rel, line)
            if ent is None or ent.name == name:
                continue
            if ent.key in seen:
                continue
            seen.add(ent.key)
            out.append(ent)
        return out

    # -- fix-arm queries: out-edges, ranking, spelling suggestions ---------- #

    def _ref_index(self) -> dict[str, tuple[list[int], list[tuple[int, str]]]]:
        """`rel -> (sorted lines, [(line, name)])`, built once on demand."""
        if self._refs_by_file is None:
            inv: dict[str, list[tuple[int, str]]] = defaultdict(list)
            for name, tags in self._refs.items():
                for t in tags:
                    ln = t.get("line")
                    if isinstance(ln, int) and ln > 0:
                        inv[t["rel_fname"]].append((ln, name))
            built: dict[str, tuple[list[int], list[tuple[int, str]]]] = {}
            for rel, rows in inv.items():
                rows.sort()
                built[rel] = ([r[0] for r in rows], rows)
            self._refs_by_file = built
        return self._refs_by_file

    def dependencies(self, ent: Entity) -> list[Entity]:
        """Definitions referenced from inside `ent`'s own line range (out-edges).

        The graph is built from `ref` tags that already carry `(rel_fname,
        line)`, so this direction needs no re-tagging: every ref whose line
        falls inside the enclosing definition is a name the body mentions, and
        each name resolves to its own definition.  Upstream never queries this
        direction, which is why the released `search_repo` cannot answer "what
        does this function rely on".
        """
        hit = self._ref_index().get(ent.rel)
        if not hit:
            return []
        lines, rows = hit
        lo = bisect.bisect_left(lines, ent.start)
        hi = bisect.bisect_right(lines, ent.end)
        out, keys, seen = [], set(), set()
        for _, name in rows[lo:hi]:
            if name in seen:
                continue
            seen.add(name)
            for cand in self.definition_entities(name):
                if cand.key == ent.key or cand.key in keys:
                    continue
                keys.add(cand.key)
                out.append(cand)
        return out

    @staticmethod
    def _dedupe_names(items: list[Entity], per_name: int = 2) -> list[Entity]:
        """Keep at most `per_name` definitions per symbol name (0 = unlimited).

        See `dedupe_per_name()` for the measurement behind the default.
        """
        if per_name <= 0:
            return items
        kept: list[Entity] = []
        counts: dict[str, int] = {}
        for ent in items:
            n = counts.get(ent.name, 0)
            if n >= per_name:
                continue
            counts[ent.name] = n + 1
            kept.append(ent)
        return kept

    @staticmethod
    def _rank(items: list[Entity], base: Entity | None) -> list[Entity]:
        """Order neighbours by how likely they are to explain the bug.

        The tag store hands them back in file-walk order, i.e. alphabetically
        by path, which puts `astropy/modeling/tests/...` ahead of the module
        under repair.  Since the budget cuts the tail, the order decides what
        survives: source before test, same file before same directory before the
        rest, and nearest-by-line inside a file.
        """
        base_dir = os.path.dirname(base.rel) if base is not None else ""

        def key(ent: Entity):
            if base is None:
                tier = 0
            elif ent.rel == base.rel:
                tier = 0
            elif os.path.dirname(ent.rel) == base_dir:
                tier = 1
            else:
                tier = 2
            dist = abs(ent.start - base.start) if base is not None and ent.rel == base.rel else 1 << 30
            return (1 if is_test_path(ent.rel) else 0, tier, dist, ent.rel, ent.start)

        return sorted(items, key=key)

    def suggest(self, term: str, limit: int | None = None) -> list[str]:
        """Symbol names close to `term`, for the "nothing matched" path.

        Cheap on purpose: prefix / substring containment, then shortest length
        difference.  A miss currently wastes a whole search round because the
        selector has no way to learn the correct spelling from the reply.
        """
        limit = suggest_limit() if limit is None else limit
        if limit <= 0 or not term:
            return []
        low = term.lower()
        scored: list[tuple[int, int, str]] = []
        for name in set(self._defs) | set(self._refs):
            if not name:
                continue
            nl = name.lower()
            if nl.startswith(low):
                score = 0
            elif low in nl:
                score = 1
            elif nl in low:
                score = 2
            else:
                continue
            scored.append((score, abs(len(name) - len(term)), name))
        scored.sort()
        return [s[2] for s in scored[:limit]]

    # -- serialisation ----------------------------------------------------- #

    @staticmethod
    def _render(ent: Entity, max_body: int, with_body: bool = True) -> str:
        owner = f"\nowner: {ent.owner}" if ent.owner else ""
        head = (
            f"location: {ent.rel}:{ent.start}-{ent.end}\n"
            f"name: {ent.name}\n"
            f"kind: {ent.kind}{owner}"
        )
        if not with_body:
            return f"{head}\ndeclaration:\n{_signature(ent)}"
        body = ent.lines
        if len(body) > max_body:
            body = body[: max_body - 4] + ["    ... (%d lines omitted) ..." % (len(ent.lines) - max_body)] + body[-3:]
        return f"{head}\ncontents:\n" + "\n".join(body)

    def search(self, term: str, depth: int = 1, budget: int | None = None) -> str:
        budget = budget or max_chars()
        head_n, tail_n = item_head(), item_tail()

        defs = self.definition_entities(term)
        refs = [t for t in self._refs.get(term, []) if isinstance(t.get("line"), int) and t["line"] > 0]

        if not defs and not refs:
            msg = (
                f"RepoGraph: no node named `{term}` in the repository graph. "
                f"Try another search term (an existing function, method or class name), "
                f"or fall back to locate_snippet/read_function."
            )
            alt = self.suggest(term)
            if alt:
                # A miss used to cost a whole round trip: the selector would
                # re-guess the same spelling, or give up on the action.  Naming
                # the near misses lets it retry in the same round.
                msg += "\nclosest names present in the graph: " + ", ".join(f"`{a}`" for a in alt)
            return msg

        # L0 payload split: definitions are reading material, neighbours are
        # identifiers.  Rendering 75 lines per neighbour (~1.6k chars) meant a
        # 12k budget bought ~6 nodes and 71% of searches ended in "... omitted"
        # (measured on runs/lite300/acr_repograph: 314 blocks, median 10,829
        # chars, mean 6.6 entities).  Signature mode fits roughly 13x more nodes
        # for the same budget.  REPOGRAPH_PAYLOAD=full restores the old shape.
        neighbour_body = payload_mode() == "full"

        chunks: list[str] = []
        used = 0
        header = (
            f"RepoGraph context for `{term}`\n"
            f"graph: {len(defs)} definition(s), {len(refs)} reference line(s); "
            f"edges are def->ref (callers)\n"
        )
        if not neighbour_body:
            header += (
                "format: a DEF carries its source; a DEPENDENCY (something this "
                "definition calls) and a CALLER (something that calls it) carry "
                "file:line and their declaration only -- open one with "
                "read_around_line or locate_snippet_in_file when you need the "
                "body\n"
            )
        chunks.append(header)
        used += len(header)

        def emit(section: str, items: list[Entity], kind: str,
                 with_body: bool = True, cap: int | None = None,
                 cap_chars: int | None = None) -> int:
            nonlocal used
            if not items:
                return 0
            total = len(items)
            if cap is not None and total > cap:
                items = items[:cap]
            limit = budget if cap_chars is None else min(budget, used + cap_chars)
            chunks.append(f"\n{section}\n")
            used += len(section) + 2
            n = 0
            for ent in items:
                block = self._render(ent, head_n + tail_n, with_body)
                block = f"--- [{kind}] ---\n{block}\n"
                if used + len(block) > limit:
                    if n == 0:
                        # Never hand back an empty section: fall back to a
                        # location-only peek of the first item so the caller
                        # still learns *where* the symbol lives.
                        minimal = self._render(ent, 24, False)
                        minimal = f"--- [{kind}] (truncated to fit budget) ---\n{minimal}\n"
                        if used + len(minimal) <= limit:
                            chunks.append(minimal)
                            used += len(minimal)
                            n += 1
                    chunks.append(f"\n... (budget reached, {total - n} more {kind.lower()} item(s) omitted) ...\n")
                    return n
                chunks.append(block)
                used += len(block)
                n += 1
            if total > n:
                chunks.append(
                    f"\n... ({total - n} more {kind.lower()} item(s) omitted to keep the "
                    f"payload focused) ...\n"
                )
            return n

        defs = self._rank(defs, defs[0] if defs else None)
        emit(f"### definitions of `{term}`", defs, "DEF", True, max_defs(),
             int(budget * section_share("def", 0.55)))

        # -- out-edges: what this definition uses --------------------------- #
        # The release only queries in-edges.  For "where do I patch", the
        # out-edges are strictly new information: the caller list says who
        # depends on the symbol (mostly tests and public entry points), while
        # the callee list names the helpers the body actually leans on -- which
        # no other ACR action can enumerate without reading the body first.
        deps: list[Entity] = []
        if add_dependencies() and defs:
            seen = {e.key for e in defs}
            for d in defs[:max_defs()]:
                for cand in self.dependencies(d):
                    if cand.key in seen:
                        continue
                    seen.add(cand.key)
                    deps.append(cand)
            if drop_test_callers():
                deps = [e for e in deps if not is_test_path(e.rel)]
            deps = self._dedupe_names(self._rank(deps, defs[0] if defs else None), dedupe_per_name())
        emit(f"### dependencies (called from inside `{term}`)", deps, "DEPENDENCY",
             neighbour_body, max_callees(),
             int(budget * section_share("dep", 0.30)))

        # -- in-edges: who uses it ------------------------------------------ #
        hop1 = self.callers(term)
        raw_hop1 = len(hop1)
        if drop_test_callers():
            hop1 = [e for e in hop1 if not is_test_path(e.rel)]
        hop1 = self._dedupe_names(self._rank(hop1, defs[0] if defs else None), dedupe_per_name())
        emit(f"### referenced by (callers of `{term}`)", hop1, "CALLER",
             neighbour_body, max_callers())

        if depth >= 2 and hop1:
            hop2: list[Entity] = []
            seen = {e.key for e in defs} | {e.key for e in hop1}
            for e in hop1:
                for caller in self.callers(e.name, exclude=seen):
                    seen.add(caller.key)
                    hop2.append(caller)
            if drop_test_callers():
                hop2 = [e for e in hop2 if not is_test_path(e.rel)]
            hop2 = self._dedupe_names(self._rank(hop2, defs[0] if defs else None), dedupe_per_name())
            emit(
                f"### 2-hop callers (callers of the callers of `{term}`)",
                hop2,
                "CALLER-2HOP",
                neighbour_body,
                max_callers(),
            )

        if raw_hop1 == 0 and defs:
            chunks.append(
                f"\n(no caller of `{term}` was found in this repository; it may be an entry "
                f"point, a public API, or referenced only dynamically)\n"
            )
        elif raw_hop1 and not hop1 and drop_test_callers():
            chunks.append(
                f"\n(all {raw_hop1} caller(s) of `{term}` live in test files and were "
                f"omitted; use the DEPENDENCY section above, or read the body)\n"
            )

        return "".join(chunks)


# --------------------------------------------------------------------------- #
# public API used by AutoCodeRover
# --------------------------------------------------------------------------- #

_CACHE: dict[str, RepoGraphIndex | None] = {}


def _cache_dir() -> Path:
    d = Path(os.environ.get("REPOGRAPH_INDEX_DIR", DEFAULT_INDEX_DIR))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _persist_tags(tags: list[dict]) -> list[dict]:
    """Drop the fields the index never reads (keeps the cache small).

    `fname` is redundant with `root` + `rel_fname`; upstream's `info` holds a
    copy of the enclosing source block, which we re-read from the file when
    rendering, so persisting it would triple the cache size for nothing.
    """
    keep = ("rel_fname", "name", "kind", "category", "line")
    return [{k: t[k] for k in keep if k in t} for t in tags]


def load_index(project_path: str, allow_build: bool = True, force_build: bool = False) -> RepoGraphIndex | None:
    """Load (or build + cache) the graph index for a repository checkout."""
    root = os.path.normpath(os.path.abspath(project_path))
    if not os.path.isdir(root):
        return None

    try:
        key = _repo_key(root)
    except OSError:
        return None
    if key in _CACHE and not force_build:
        return _CACHE[key]

    cdir = _cache_dir() / key
    tags_file = cdir / "tags.json"
    if force_build:
        tags_file.unlink(missing_ok=True)

    tags = None
    tagger = "cached"
    if tags_file.is_file():
        try:
            payload = json.loads(tags_file.read_text(encoding="utf-8"))
            tags = payload["tags"]
            tagger = payload.get("tagger", "cached")
        except (OSError, ValueError, KeyError):
            tags, tagger = None, "cached"
            tags_file.unlink(missing_ok=True)

    if tags is None:
        if not allow_build or os.environ.get("REPOGRAPH_BUILD", "1").strip() in ("0", "false", "no"):
            _CACHE[key] = None
            return None
        try:
            tags, tagger = build_tags(root)
        except Exception as exc:  # noqa: BLE001
            print(f"[repograph] build failed for {root}: {exc!r}", file=sys.stderr)
            _CACHE[key] = None
            return None
        cdir.mkdir(parents=True, exist_ok=True)
        tags = _persist_tags(tags)
        tags_file.write_text(
            json.dumps({"root": root, "tagger": tagger, "n_tags": len(tags), "tags": tags}),
            encoding="utf-8",
        )

    entities: dict[str, list[Entity]] = {}
    for path in _py_files(root):
        rel = os.path.relpath(path, root)
        try:
            entities[rel] = _parse_python_file(rel, Path(path).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue

    idx = RepoGraphIndex(root=root, tags=tags or [], entities=entities, tagger=tagger)
    _CACHE[key] = idx
    return idx


def split_terms(term: str) -> list[str]:
    """Split a multi-symbol query (`a, b, c` / `a; b` / `a|b`) into terms.

    Measured on the baseline: all 48 graph calls used exactly one symbol, while
    bug localisation routinely needs two or three (`_separable` *and*
    `_operators` *and* `CompoundModel`).  Each extra symbol used to cost a whole
    select round, so the action rarely earned its keep.  A single term keeps the
    old behaviour byte for byte.
    """
    if not multi_term_enabled():
        return [term]
    parts = [p.strip().strip("`'\"") for p in re.split(r"[,;|]", term)]
    out: list[str] = []
    for p in parts:
        if p and p not in out:
            out.append(p)
    return out or [term]


def trace_graph(project_path: str, term: str, depth: int | None = None, budget: int | None = None) -> str:
    """Entry point: ego-graph of `term` (or of several comma-separated terms)."""
    term = (term or "").strip()
    if not term:
        return "RepoGraph: empty search term."
    idx = load_index(project_path)
    if idx is None:
        return (
            "RepoGraph index is not available for this repository "
            "(build disabled or failed). Fall back to the other search APIs."
        )
    terms = split_terms(term)
    if len(terms) == 1:
        return idx.search(terms[0], depth=depth or default_depth(), budget=budget)

    # Share one budget across the terms so a multi-symbol query cannot return
    # more context than a single-symbol one would.
    total = budget or max_chars()
    share = max(1200, total // len(terms))
    out = [
        f"RepoGraph: {len(terms)} terms in one query ({', '.join('`' + t + '`' for t in terms)}); "
        f"each block is budgeted at {share} characters\n"
    ]
    for t in terms:
        out.append("\n" + idx.search(t, depth=depth or default_depth(), budget=share))
    return "".join(out)



# --------------------------------------------------------------------------- #
# CLI (offline prebuild / debugging, no LLM involved)
# --------------------------------------------------------------------------- #


def _main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="RepoGraph index builder / query tool")
    ap.add_argument("repo", help="repository checkout path")
    ap.add_argument("--build", action="store_true", help="build (or rebuild) and cache the index, then exit")
    ap.add_argument("--query", help="symbol name to expand")
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args(argv)

    if args.build or args.stats:
        idx = load_index(args.repo, allow_build=True, force_build=args.build)
        if idx is None:
            print("failed to build index")
            return 1
        files_with_tags = len({t["rel_fname"] for t in idx.tags})
        print(
            json.dumps(
                {
                    "root": idx.root,
                    "tagger": idx.tagger,
                    "files_with_tags": files_with_tags,
                    "files_parsed": len(idx.entities),
                    "tags": len(idx.tags),
                    "def_tags": sum(1 for t in idx.tags if t.get("kind") == "def"),
                    "ref_tags": sum(1 for t in idx.tags if t.get("kind") == "ref"),
                    "entities": sum(len(v) for v in idx.entities.values()),
                    "index_dir": str(_cache_dir()),
                },
                indent=2,
            )
        )
    if args.query:
        print(trace_graph(args.repo, args.query, depth=args.depth, budget=args.budget))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
