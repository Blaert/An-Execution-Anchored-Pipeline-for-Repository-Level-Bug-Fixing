"""Native tool-call surface for the search stage.

AutoCodeRover localizes in two LLM hops that exist only because the first one
cannot emit structured calls:

1. ``agent_search`` -- the model *writes* calls as free text, e.g.
   ``locate_snippet("_separable")`` inside a paragraph of reasoning;
2. ``agent_proxy``  -- a second model transcribes that text into
   ``{"API_calls": [...], "bug_locations": [...]}``, validated with up to five
   retries.

With a provider that supports function calling, one hop suffices: the actions
are declared as tools, the model emits ``tool_calls``, and the backend executes
the arguments it receives.  This removes the transcription step together with
its failure modes (calls the model wrote but the proxy dropped, wrong argument
counts, calls that only appear in the analysis text and never reach the backend).

The schemas are derived from ``SearchBackend``'s own signatures rather than from
the prose menu in the old ``SELECT_PROMPT``.  The two disagree --
``read_function_in_file`` takes ``file_name``, not ``file_path``;
``read_around_line`` takes ``line_no_str``/``window_size_str`` -- which was
harmless while calls were positional (``agent_proxy`` emitted positional
arguments only) but is fatal for a model that names its arguments.  Deriving
from ``inspect`` means this file cannot drift from the implementation: rename a
parameter in the backend and the schema follows on the next call.

Naming (v9).  The whole ``search_*`` family was renamed -- in the backend and in
every prompt, not only on this surface -- so that a reader comparing tool-call
logs, backend methods and prompt text sees one vocabulary.  The names are
verb-led and describe what the call *returns* rather than how it is computed:

    outline_class           signature + method list of a class (never its body)
    read_class              whole class body, in one file
    read_function           every definition of that name, with file/class
    read_function_in_file   one definition, one file
    read_function_in_class  one definition, one class
    locate_snippet          the function containing a literal fragment
    locate_snippet_in_file  same, pinned to one file
    read_around_line        window around a line, plus its enclosing symbol
    trace_graph             graph neighbourhood of one or more symbols
    submit_locations        terminal: hand back the bug locations

Because the backend method names are the tool names, ``dispatch`` is a plain
``getattr`` -- but behind a fixed allow-list.  Without the list, a model that
guessed ``get_file_content`` or ``_build_index`` would reach a backend method
that is not a tool; with it, only advertised actions can run, and the upstream
names are refused like any other unknown one.  Only those upstream names
survive, in ``LEGACY_TOOL_NAMES``, and they are never dispatched -- see
``looks_like_textual_call``.

The textual arm (``agent_search`` / ``agent_proxy``) uses the same names.  It
resolves a name from prose straight against the backend, so it has no mapping
layer that could have absorbed a partial rename.
"""

import inspect
import json
from typing import Any

from loguru import logger

from app.search.repograph_backend import enabled as repograph_enabled
from app.search.search_backend import SearchBackend

# The one action that is not a query: the model declares it is done and hands
# back the bug locations.  Without it the loop would have to parse free text
# again, which is precisely what this module exists to avoid.
SUBMIT_TOOL = "submit_locations"

BUILTIN_TOOL_NAMES = (
    "outline_class",
    "read_class",
    "read_function_in_file",
    "read_function_in_class",
    "read_function",
    "locate_snippet",
    "locate_snippet_in_file",
    "read_around_line",
)

def query_tool_names() -> tuple[str, ...]:
    """The tools `dispatch` may run: exactly what `tool_specs()` advertises.

    These were two separate lists.  `trace_graph` sat in the allow-list
    unconditionally while `tool_specs()` appended it only when
    `repograph_enabled()` was true, so with `ACR_REPOGRAPH=0` the tool was
    hidden from the model but still executable if the model named it.  That is
    the configuration of the no-graph ablation (`SEARCH_TOOLCALL=1
    ACR_REPOGRAPH=0`): one call emitted from habit would put graph evidence
    back into the run, and no artefact would show it -- the call would look
    like any other search in `tool_calls_round_*.json`, and the resulting patch
    would be scored as if the graph had never been there.

    Deriving the allow-list from the same switch that builds the tool list
    makes "not advertised" and "not executable" one fact.
    """
    if repograph_enabled():
        return (*BUILTIN_TOOL_NAMES, "trace_graph")
    return BUILTIN_TOOL_NAMES

# Upstream AutoCodeRover / RepoGraph names, kept only for recognising a call the
# model *wrote* from habit.  Nothing resolves these: a provider trained on the
# original interface may emit `search_code(...)` in prose, and without this the
# loop would not notice that the round was a lost call.  See
# `looks_like_textual_call`.
LEGACY_TOOL_NAMES = (
    "search_class",
    "search_class_in_file",
    "search_method_in_file",
    "search_method_in_class",
    "search_method",
    "search_code",
    "search_code_in_file",
    "get_code_around_line",
    "search_repograph",
    "submit_bug_locations",
)

# name -> (tool description, {parameter: description}).  Parameter descriptions
# are keyed by the *real* parameter name; a name that is missing here still gets
# a schema entry (falling back to the bare name), so adding a parameter to a
# backend method can never make the tool surface invalid.
_TOOL_DESCRIPTIONS: dict[str, tuple[str, dict[str, str]]] = {
    "outline_class": (
        "Search for a class in the codebase. Returns the class signature: the "
        "class name, its base classes, and the signatures of all of its "
        "methods and properties. Use this to see what a class offers without "
        "reading its whole body.",
        {
            "class_name": "Name of the class to search for.",
        },
    ),
    "read_class": (
        "Search for a class in a given file. Returns the source code of the "
        "entire class definition. Use this when the same class name exists in "
        "several files and you already know which file matters.",
        {
            "class_name": "Name of the class to search for.",
            "file_name": "The python file to search in. A path relative to the "
            "project root or just the file name.",
        },
    ),
    "read_function_in_file": (
        "Search for a method or function in a given file. Returns the source "
        "code of the method, including its docstring.",
        {
            "function_name": "Name of the function or method to search for.",
            "file_name": "The python file to search in. A path relative to the "
            "project root or just the file name.",
        },
    ),
    "read_function_in_class": (
        "Search for a method in a given class. Returns the source code of the "
        "method. Use this when several classes define a method with the same "
        "name and you know which class owns the one you need.",
        {
            "function_name": "Name of the function or method to search for.",
            "class_name": "Consider only methods defined in this class.",
        },
    ),
    "read_function": (
        "Search for a method or function in the entire codebase. Returns the "
        "source code of every definition found, and tells you which file and "
        "class each one lives in.",
        {
            "function_name": "Name of the function or method to search for.",
        },
    ),
    "locate_snippet": (
        "Search for a code snippet in the entire codebase. If the snippet is "
        "inside a method, that method is returned; otherwise the surrounding "
        "region of code is returned. Use this when you know a distinctive line "
        "such as an error message, a constant or an expression, but not the "
        "symbol that contains it.",
        {
            "code_str": "The code fragment to search for, as it appears in the "
            "source (a substring match, not a regex).",
        },
    ),
    "locate_snippet_in_file": (
        "Search for a code snippet in a given file. Returns the method that "
        "contains the snippet. Use this to pin a distinctive line to one file "
        "when a codebase-wide search would return too many hits.",
        {
            "code_str": "The code fragment to search for.",
            "file_name": "The python file to search in. A path relative to the "
            "project root or just the file name.",
        },
    ),
    "read_around_line": (
        "Get the region of code around a given line in a file. Returns that "
        "region together with the name of the class and function it falls in, "
        "and the full source of the enclosing function. Use this after a "
        "traceback, a stack frame or a search hit told you a line number.",
        {
            "file_name": "The python file to read.",
            "line_no_str": "The 1-based line number to look around.",
            "window_size_str": "How many lines before and after the line to "
            "return.",
        },
    ),
}

# trace_graph lives on SearchBackend as well, but is only advertised when the
# graph is enabled -- otherwise the model would call an action whose answer is
# always "index is not available".
_REPOGRAPH_DESCRIPTION = (
    "Search the repository-level code graph and return the neighbourhood of one "
    "or more symbols in a single call: the definition with its source (DEF), the "
    "functions/methods that definition calls (DEPENDENCY), and the "
    "functions/methods that reference or call it (CALLER), the last two as "
    "file:line plus declaration. Several related symbols may be looked up in one "
    'call, separated by commas, e.g. trace_graph("parse_date, '
    '_parse_date_token"). Always try to use the most related and key FUNCTIONS '
    "or CLASSES as search terms, and look up related context with it before "
    "settling on bug locations."
)
_REPOGRAPH_PARAMS = {
    "search_term": "Function or class name, or several names separated by "
    "commas/semicolons/pipes.",
}

SUBMIT_SCHEMA_DOC = (
    "Declare the bug locations and finish the search stage. Call this once you "
    "have enough context; you may keep calling search tools instead if you do "
    "not. Each location must name at least one of file, class or function, plus "
    "the intended behavior of the code there. If you add a new method, give only "
    "the file and class and describe the new method in intended_behavior. If two "
    "methods of the same class are buggy, submit two locations."
)


def _unwrap(func: Any) -> Any:
    """Strip decorators such as ``@catch_all_and_log`` to reach the signature."""
    while "__wrapped__" in getattr(func, "__dict__", {}):
        func = func.__wrapped__
    return func


def _parameters(name: str) -> list[tuple[str, str]]:
    """[(parameter name, JSON Schema type)] for a backend method, minus ``self``.

    Names come from the implementation, not from any prompt text: the tool name
    *is* the method name, so this is a single lookup with nothing to keep in
    sync.
    """
    func = _unwrap(getattr(SearchBackend, name))
    params = list(inspect.signature(func).parameters.items())[1:]  # drop self
    out: list[tuple[str, str]] = []
    for param_name, param in params:
        annotation = param.annotation
        # ints are declared as integers (`read_around_line` accepts a str too,
        # it calls int() on the value, so either JSON type works).
        json_type = "integer" if annotation is int else "string"
        out.append((param_name, json_type))
    return out


def _function_schema(name: str) -> dict:
    """Schema for one tool; parameters are read from the method of that name."""
    description, param_docs = _TOOL_DESCRIPTIONS.get(name, ("", {}))
    if name == "trace_graph":
        description = _REPOGRAPH_DESCRIPTION
        param_docs = _REPOGRAPH_PARAMS

    properties: dict[str, dict] = {}
    required: list[str] = []
    for param_name, json_type in _parameters(name):
        properties[param_name] = {
            "type": json_type,
            "description": param_docs.get(param_name, param_name),
        }
        required.append(param_name)

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def _submit_schema() -> dict:
    return {
        "type": "function",
        "function": {
            "name": SUBMIT_TOOL,
            "description": SUBMIT_SCHEMA_DOC,
            "parameters": {
                "type": "object",
                "properties": {
                    "bug_locations": {
                        "type": "array",
                        "description": "The buggy locations, most important "
                        "first. Only include locations that need to change.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "file": {
                                    "type": "string",
                                    "description": "Path of the file relative to "
                                    "the project root.",
                                },
                                "class": {
                                    "type": "string",
                                    "description": "Class that contains the buggy "
                                    "code, if any.",
                                },
                                "function": {
                                    "type": "string",
                                    "description": "Function or method that "
                                    "contains the buggy code, if any.",
                                },
                                "intended_behavior": {
                                    "type": "string",
                                    "description": "What the code at this "
                                    "location should do to resolve the issue, "
                                    "preserving existing functionality.",
                                },
                            },
                            "required": ["intended_behavior"],
                        },
                    },
                },
                "required": ["bug_locations"],
            },
        },
    }


def tool_specs() -> list[dict]:
    """The tool list handed to the model each round.

    Built from `query_tool_names()`, the same function `dispatch` checks, so the
    advertised surface and the runnable surface cannot drift apart.
    """
    return [_function_schema(name) for name in query_tool_names()] + [
        _submit_schema()
    ]


def tool_names() -> list[str]:
    return [spec["function"]["name"] for spec in tool_specs()]


# Markers of a call written as text instead of emitted as a tool call.  The
# endpoint used here does this by habit: on the textual arm 75% of 1483 rounds
# end in its own `invoke name=...` markup, which `agent_proxy` used to
# transcribe.  Nothing transcribes it here, so the loop only needs to recognise
# the case well enough to say so -- it must not try to parse it.
_TEXTUAL_CALL_MARKERS = ("invoke name=", "<tool_call", "<function=", "```tool_call")


def looks_like_textual_call(text: str) -> bool:
    """Whether a tool-free reply still talks about calling a tool by name.

    Legacy names are matched too: a provider with the original interface in its
    priors may write ``search_code(...)`` even though no such tool is advertised,
    and that round is as lost as one that writes ``locate_snippet(...)``.
    """
    if not text:
        return False
    if any(marker in text for marker in _TEXTUAL_CALL_MARKERS):
        return True
    return any(
        f"{name}(" in text
        for name in (
            *BUILTIN_TOOL_NAMES,
            "trace_graph",
            SUBMIT_TOOL,
            *LEGACY_TOOL_NAMES,
        )
    )


def submit_tool_choice() -> dict:
    """`tool_choice` value that forces the terminal call.

    Used for the last round of the loop.  Measured on this endpoint: forcing by
    name returns a `submit_locations` call, while `"required"` picks whichever
    tool the model was about to call anyway -- so it has to be named.  Without
    this, both smoke runs spent the whole budget searching and never submitted
    (27 calls, 0 locations).
    """
    return {"type": "function", "function": {"name": SUBMIT_TOOL}}


def dispatch(backend: SearchBackend, name: str, args: dict) -> tuple[str, bool]:
    """Run one search tool. Always returns text -- errors go back to the model.

    Never raises: every emitted ``tool_call`` must get a matching tool message,
    otherwise the next request to the provider is malformed.  A mistake in the
    arguments is therefore reported as the tool result and the model corrects
    itself on the next round, which replaces ``agent_proxy``'s five retries.

    ``name`` is both the advertised tool name and the backend method name.  It
    is checked against ``query_tool_names()`` before the lookup, so a name the
    backend happens to have but does not advertise is refused too.  A legacy
    name is *not* silently redirected -- reporting it keeps the measurement
    honest, and the message tells the model what to call instead.
    """
    if name not in query_tool_names():
        return (
            f"Error: there is no tool named `{name}`. Available tools: "
            f"{', '.join(tool_names())}.",
            False,
        )
    func = getattr(backend, name, None)
    if func is None:
        return (
            f"Error: there is no tool named `{name}`. Available tools: "
            f"{', '.join(tool_names())}.",
            False,
        )

    expected = [param for param, _ in _parameters(name)]
    missing = [param for param in expected if param not in args]
    unexpected = [key for key in args if key not in expected]
    if missing or unexpected:
        # Both halves are reported together: the usual mistake is a wrong *name*
        # (file_path instead of file_name), which shows up as one missing and one
        # unexpected argument, and naming only the missing one hides the cause.
        signature = ", ".join(f"{param}: {jtype}" for param, jtype in _parameters(name))
        problems = []
        if missing:
            problems.append(f"is missing the argument(s) {', '.join(missing)}")
        if unexpected:
            problems.append(f"does not take the argument(s) {', '.join(unexpected)}")
        return (
            f"Error: `{name}` {' and '.join(problems)}. "
            f"The signature is {name}({signature}).",
            False,
        )

    try:
        text, _search_results, call_ok = func(**args)
    except Exception as exc:  # noqa: BLE001 - reported to the model, not raised
        logger.exception("Search tool {} failed with args {}", name, args)
        return (f"Error: `{name}` raised {type(exc).__name__}: {exc}", False)

    return text, bool(call_ok)


def parse_arguments(call: Any) -> tuple[dict, str | None]:
    """Turn a tool call's JSON argument string into a dict.

    Some providers emit an empty string for a no-argument call, and a malformed
    fragment now and then; both are reported instead of raising, for the same
    reason as in ``dispatch``.
    """
    raw = call.function.arguments or ""
    if not raw.strip():
        return {}, None
    try:
        parsed = json.loads(raw, strict=False)
    except json.JSONDecodeError as exc:
        return (
            {},
            f"Error: the arguments of `{call.function.name}` are not valid JSON "
            f"({exc}). Emit one JSON object with the documented keys.",
        )
    if not isinstance(parsed, dict):
        return {}, "Error: the arguments must be a JSON object."
    return parsed, None
