"""The search agent in native tool-call form.

Same job as ``agent_search``: read the issue, decide what code to look at, and
end up with bug locations.  What changes is the channel.  Instead of asking the
model to *write* calls as text and running a second model over that text, the
actions are declared as tools (``app.search.search_tools``) and the model calls
them directly.

The prompt therefore no longer describes the nine actions in prose -- the tool
definitions carry the signatures, which is both shorter and unambiguous -- and no
longer asks for two answers in one message ("API calls" and "bug locations").
Those two answers are now two channels: tool calls, and a final
``submit_locations`` call.
"""

from app.agents.agent_search import prepare_issue_prompt
from app.data_structures import MessageThread

SYSTEM_PROMPT = """You are a software developer maintaining a large project.
You are working on an issue submitted to your project.
The issue contains a description marked between <issue> and </issue>.
Your task is to call the provided search tools to gather sufficient code context for resolving the issue.
The collected context will later be sent to your colleague for writing a patch.
Do not worry about test files or writing tests; you are only interested in what the patch has to change.
When you are confident about where the bug is, call submit_locations.
"""

INITIAL_INSTRUCTION = """Analyze the issue, then call the search tools to get more context of the project.

- Use the tools directly. Do not write calls as text and do not describe a call you did not make.
- You may call several tools in one turn; they are executed in the order you emit them.
- Every call must have concrete arguments (a real class name, method name, file path or code string).
- If a call returns nothing useful, adjust the arguments and call again instead of repeating it.
- Base your decisions on the results you have actually received, not on what you expect the code to look like.
- After each round of results, say briefly what the code you just read does and how it relates to the issue; that is what the next round builds on.
"""

# Only present when the graph is enabled, because `tool_specs()` drops the tool
# in that case.  This is the v4 paragraph (`repograph_backend.select_instruction`
# plus `analyze_select_nudge`), kept because the tool definition alone is not
# enough: on the first run of this tree over 10 instances, `search_repograph`
# was called **0 times in 176 calls**, and the string "repograph" appeared
# nowhere in the conversations.  v4's own note records the same effect -- as one
# more entry among familiar actions it was picked in 1 of 24 instances (4.2%),
# and naming it in the instruction raised that to 20.8%.  A description inside a
# long tool list does not carry the weight of an instruction, so the instruction
# stays.  The noun is "tool" rather than v4's "commands" for the obvious reason.
REPOGRAPH_INSTRUCTION = """

Before you settle on the bug locations, look up related context with the `trace_graph` tool.
It takes one or more function or class names and returns, in a single call, the definition with its
source together with what that definition calls and what calls it. Use it on the key symbol you
have found before you submit.
"""

SUBMIT_INSTRUCTION = """When the locations that need to change are clear, call submit_locations.
Only submit locations that the patch would actually modify.
"""

# Appended when the model answers without calling anything: it either forgot the
# tool interface or thinks it is done.  Both are resolved by naming the two
# options explicitly; a third silent round would just burn context.
NO_TOOL_NUDGE = """You did not call any tool, so nothing was searched or submitted.
If you still need context, call the search tools now.
If you have already found the buggy locations, call submit_locations with them.
Do not answer with prose alone: either call a search tool, or call submit_locations.
"""

# The textual arm of ACR shows why this one is needed at all: the endpoint used
# here writes calls as *text* by habit (75% of the baseline's 1483 rounds end in
# its own invoke markup), and `agent_proxy` used to transcribe that text.  With
# tool calls nothing transcribes it, so a reply that names a search tool in prose
# is a lost round unless the model is told what went wrong.
TEXTUAL_CALL_NUDGE = """Your message names or writes a search call as text, but no tool was actually called,
so nothing was executed. Writing `locate_snippet(...)` in a message does not run it.
Call the tool through the tool interface instead -- the arguments go in the structured call, not in prose.
"""


# Appended before the last round, which also forces the submission tool.  Two
# smoke runs (27 calls) never submitted on their own: with every search tool in
# reach the model keeps looking.  Saying that the budget is over, and making the
# submission the only way to answer, ends the stage with the evidence it has --
# the same evidence the textual path had in its final round.
WRAP_UP_NUDGE = """You are out of search rounds. Call submit_locations now.
Submit the location or locations you consider most likely to need the change, based on what you have already read.
Name only files, classes and methods you have actually seen in the results; do not guess a path.
If you are unsure, submit the single most likely location instead of searching again.
"""


def build_thread(
    issue_stmt: str, sbfl_result: str, reproducer_result: str
) -> MessageThread:
    """The initial conversation, up to (and including) the instruction.

    The issue text, the SBFL block and the reproducer block are byte-identical to
    what ``agent_search.generator`` puts in front of the model, so that the only
    difference between the two arms is the tool interface itself.
    """
    msg_thread = MessageThread()
    msg_thread.add_system(SYSTEM_PROMPT)

    issue_prompt = prepare_issue_prompt(issue_stmt)
    msg_thread.add_user(issue_prompt)

    # Imported here rather than at module import: `config` is mutated by the CLI
    # after this module is loaded, and reading the flag at call time is what the
    # legacy path does too.
    from app import config
    from app.search.repograph_backend import enabled as repograph_enabled

    if config.enable_sbfl:
        sbfl_prompt = "An external analysis tool has been deployed to identify the suspicious code to be fixed. You can choose to use the results from this tool, if you think they are useful."
        sbfl_prompt += "The tool output is as follows:\n"
        sbfl_prompt += sbfl_result
        msg_thread.add_user(sbfl_prompt)

    if config.reproduce_and_review and reproducer_result:
        reproducer_prompt = "An external analysis tool has been deployed to construct tests that reproduce the issue. You can choose to use the results from this tool, if you think they are useful."
        reproducer_prompt += "The tool output is as follows:\n"
        reproducer_prompt += reproducer_result
        msg_thread.add_user(reproducer_prompt)

    instruction = INITIAL_INSTRUCTION
    if repograph_enabled():
        instruction += REPOGRAPH_INSTRUCTION
    instruction += SUBMIT_INSTRUCTION
    msg_thread.add_user(instruction)

    return msg_thread
