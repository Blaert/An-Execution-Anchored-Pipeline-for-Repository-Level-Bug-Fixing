import inspect
import json
import os
from collections.abc import Mapping
from os.path import join as pjoin
from pathlib import Path

from loguru import logger

from app import config
from app.agents import agent_proxy, agent_search, agent_search_tool
from app.data_structures import BugLocation, MessageThread
from app.log import print_acr, print_banner, print_retrieval
from app.model import common
from app.search import search_tools
from app.search.search_backend import SearchBackend
from app.task import Task
from app.utils import parse_function_invocation

# Rounds the model may answer without calling anything before the loop gives up.
# Two is enough to recover from a forgotten tool interface; a third such round
# only buys more of the same answer.
_MAX_EMPTY_ROUNDS = 2


def toolcall_enabled() -> bool:
    """Whether the search stage runs on native tool calls.

    Two conditions, both needed:

    * the selected model can carry `tools` in its request (the litellm and
      claude wrappers ignore the field, so advertising tools there would leave
      the model with no way to call anything);
    * `SEARCH_TOOLCALL` is not 0, which is how the textual path stays reachable
      in this same tree for an A/B.

    A model that is not set at all -- as in tests that patch the collaborators
    directly -- takes the textual path, which needs no model of its own.
    """
    if os.environ.get("SEARCH_TOOLCALL", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    model = getattr(common, "SELECTED_MODEL", None)
    return bool(getattr(model, "supports_tools", False))


def _with_complete_tool_groups(thread: MessageThread) -> MessageThread:
    """Make every assistant `tool_calls` message be answered by one tool message.

    Two paths leave a group open: the loop returns as soon as
    `submit_locations` resolves, so any call emitted after it in the same
    turn never runs; and the round limit can cut a turn short.  The thread is
    written to `search_round_<n>.json`, and it becomes the patch context when
    *no* location resolves (`agent_write_patch._construct_init_thread` takes the
    thread verbatim in that case).  A provider rejects a request in which an
    assistant `tool_calls` message is not fully answered -- so the missing ones
    are filled in here rather than dropped.  When locations do resolve, the
    patch stage builds its own thread from the code snippets and this one is
    only kept for analysis.
    """
    messages = thread.messages
    repaired: list[dict] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        repaired.append(message)
        index += 1

        if message.get("role") != "assistant" or not message.get("tool_calls"):
            continue

        answered = set()
        while index < len(messages) and messages[index].get("role") == "tool":
            answered.add(messages[index].get("tool_call_id"))
            repaired.append(messages[index])
            index += 1

        for call in message["tool_calls"]:
            if call.get("id") not in answered:
                repaired.append(
                    {
                        "role": "tool",
                        "content": "(not executed)",
                        "tool_call_id": call.get("id"),
                    }
                )

    thread.messages = repaired
    return thread


class SearchManager:
    def __init__(self, project_path: str, output_dir: str):
        # output dir for writing search-related things
        self.output_dir = pjoin(output_dir, "search")
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        # record the search APIs being used, in each layer
        self.tool_call_layers: list[list[Mapping]] = []

        self.backend: SearchBackend = SearchBackend(project_path)

    def search_iterative(
        self,
        task: Task,
        sbfl_result: str,
        reproducer_result: str,
        reproduced_test_content: str | None,
    ) -> tuple[list[BugLocation], MessageThread]:
        """
        Main entry point of the search manager.
        Returns:
            - Bug location info, which is a list of (code, intended behavior)
            - The message thread that contains the search conversation.
        """
        if toolcall_enabled():
            return self.search_iterative_toolcall(
                task, sbfl_result, reproducer_result, reproduced_test_content
            )
        return self.search_iterative_textual(
            task, sbfl_result, reproducer_result, reproduced_test_content
        )

    # ------------------------------------------------------------------ #
    # native tool calls
    # ------------------------------------------------------------------ #
    def search_iterative_toolcall(
        self,
        task: Task,
        sbfl_result: str,
        reproducer_result: str,
        reproduced_test_content: str | None,
    ) -> tuple[list[BugLocation], MessageThread]:
        """One model hop per round: the model calls tools, we run them.

        This replaces the pair `agent_search` (model writes calls as text) +
        `agent_proxy` (a second model transcribes that text into JSON, with five
        retries).  Here the calls arrive structured, so there is nothing to
        transcribe and nothing to re-ask on a parse failure: a bad call comes
        back to the model as the tool's own result, and the next round is the
        retry.  The loop ends when the model calls `submit_locations`, when
        it stops calling anything twice in a row, or when the round limit is hit.
        """
        thread = agent_search_tool.build_thread(
            task.get_issue_statement(), sbfl_result, reproducer_result
        )
        tools = search_tools.tool_specs()
        logger.debug(
            "<Agent search> tool-call search with {} tools: {}",
            len(tools),
            ", ".join(spec["function"]["name"] for spec in tools),
        )

        empty_rounds = 0
        last_round = config.conv_round_limit - 1
        for round_no in range(config.conv_round_limit):
            self.start_new_tool_call_layer()

            print_banner(f"CONTEXT RETRIEVAL ROUND {round_no}")

            # The final round is reserved for the answer: the model is told the
            # budget is gone and the submission tool is forced, so the stage ends
            # with the evidence it has instead of one more search.  `last_round > 0`
            # keeps a limit of one working as a plain single round.
            call_kwargs = {}
            if round_no == last_round and last_round > 0:
                thread.add_user(agent_search_tool.WRAP_UP_NUDGE)
                call_kwargs["tool_choice"] = search_tools.submit_tool_choice()
                logger.debug("<Agent search> last round: forcing the submission tool")

            reply = common.SELECTED_MODEL.call(
                thread.to_msg(), tools=tools, **call_kwargs
            )
            res_text, raw_tool_calls = reply[0], reply[1]
            tool_calls = list(raw_tool_calls or [])

            if res_text:
                print_retrieval(res_text, f"round {round_no} (assistant)")

            if not tool_calls:
                # No structured call: either the model thinks it is done (but
                # did not submit) or it wrote the call as text.  Say which one,
                # and stop if it keeps answering without calling anything.
                thread.add_model(res_text)
                logger.debug(
                    "<Agent search> round {} produced no tool call; nudging",
                    round_no,
                )
                empty_rounds += 1
                if empty_rounds >= _MAX_EMPTY_ROUNDS:
                    logger.info(
                        "Agent search stopped calling tools after {} empty rounds; "
                        "continuing without bug locations.",
                        empty_rounds,
                    )
                    self._dump_round(thread, round_no, [])
                    return [], thread   # no open tool group: the reply had none
                thread.add_user(
                    agent_search_tool.TEXTUAL_CALL_NUDGE
                    if search_tools.looks_like_textual_call(res_text)
                    else agent_search_tool.NO_TOOL_NUDGE
                )
                self._dump_round(thread, round_no, [])
                continue

            empty_rounds = 0
            thread.add_model(res_text, tool_calls)

            # (1) Run every search call first, in the order emitted.  The submit
            # call is skipped here and handled below, so that a submission never
            # truncates the searches written before it.
            results: dict[str, tuple[str, bool]] = {}
            rows: list[dict] = []
            collated = ""
            for call in tool_calls:
                if call.function.name == search_tools.SUBMIT_TOOL:
                    continue

                args, parse_error = search_tools.parse_arguments(call)
                if parse_error:
                    text, call_ok = parse_error, False
                else:
                    text, call_ok = search_tools.dispatch(
                        self.backend, call.function.name, args
                    )
                    self.add_tool_call_to_curr_layer(call.function.name, args, call_ok)

                results[call.id] = (text, call_ok)
                collated += f"Result of {call.function.name}({args}):\n\n{text}\n\n"
                rows.append(
                    {
                        "id": call.id,
                        "name": call.function.name,
                        "arguments": args,
                        "parse_error": parse_error,
                        "result": text,
                        "call_ok": call_ok,
                    }
                )

            # One block per round, like the textual path prints, so the two arms
            # produce consoles of the same shape.
            if collated:
                print_acr(collated, f"context retrieval round {round_no}")

            # (2) Answer in the order emitted, and finish on a valid submission.
            for position, call in enumerate(tool_calls):
                if call.function.name != search_tools.SUBMIT_TOOL:
                    thread.add_tool(results[call.id][0], call.id)
                    continue

                args, parse_error = search_tools.parse_arguments(call)
                locations, message = self._resolve_submitted_locations(args, parse_error)
                thread.add_tool(message, call.id)

                if locations:
                    print_acr(message, "bug locations accepted")
                    # The calls written after the submission already ran in step
                    # (1); answer them before returning so that the thread can be
                    # handed to patch generation as it is.
                    for later in tool_calls[position + 1 :]:
                        if later.id in results:
                            thread.add_tool(results[later.id][0], later.id)
                    # Repair before dumping, so the saved conversation is the
                    # same thread that is handed on -- a stored file with an
                    # open tool group cannot be replayed against the provider.
                    _with_complete_tool_groups(thread)
                    self._dump_round(thread, round_no, rows)
                    return locations, thread

                logger.debug(
                    "<Agent search> submission rejected ({}); continuing", message
                )
                print_acr(message, "bug locations rejected")

            self._dump_round(thread, round_no, rows)

        # used up all the rounds, but could not return the buggy locations
        logger.info("Too many rounds. Try writing patch anyway.")
        return [], _with_complete_tool_groups(thread)

    def _resolve_submitted_locations(
        self, args: dict, parse_error: str | None = None
    ) -> tuple[list[BugLocation], str]:
        """Turn a `submit_locations` call into resolved bug locations.

        The validation the proxy used to perform (`is_valid_response`) lives
        here: every location must name at least one of file/class/function, and
        the location must resolve to real code.  Both failures are returned as
        the tool result instead of ending the task, so the model can correct
        itself in the next round.
        """
        if parse_error:
            return [], parse_error

        submitted = args.get("bug_locations")
        if not isinstance(submitted, list) or not submitted:
            return (
                [],
                "Error: `bug_locations` must be a non-empty list of objects.",
            )

        cleaned: list[dict[str, str]] = []
        for location in submitted:
            if not isinstance(location, dict):
                return [], "Error: every entry of `bug_locations` must be an object."
            if not any(location.get(key) for key in ("file", "class", "function")):
                return (
                    [],
                    "Error: each bug location must contain at least one of "
                    "file, class or function.",
                )
            cleaned.append({key: str(value) for key, value in location.items() if value})

        Path(self.output_dir, "bug_locations_before_process.json").write_text(
            json.dumps(cleaned, indent=4)
        )

        new_bug_locations: list[BugLocation] = []
        for location in cleaned:
            try:
                new_bug_locations.extend(self.backend.get_bug_loc_snippets_new(location))
            except Exception:  # noqa: BLE001 - one bad location must not end the run
                logger.exception("Could not resolve submitted location {}", location)

        unique_bug_locations: list[BugLocation] = []
        for location in new_bug_locations:
            if location not in unique_bug_locations:
                unique_bug_locations.append(location)

        if not unique_bug_locations:
            return (
                [],
                "Failed to retrieve code from all bug locations. Check whether the "
                "arguments are correct, or issue more search calls and submit again.",
            )

        Path(self.output_dir, "bug_locations_after_process.json").write_text(
            json.dumps([loc.to_dict() for loc in unique_bug_locations], indent=4)
        )
        logger.debug("Bug location extracted successfully: {}", unique_bug_locations)

        return (
            unique_bug_locations,
            f"Recorded {len(unique_bug_locations)} bug location(s). "
            "The search stage is finished.",
        )

    def _dump_round(
        self, thread: MessageThread, round_no: int, rows: list[dict]
    ) -> None:
        """Persist the conversation and the calls this round produced.

        `search_round_<n>.json` keeps the name the textual path writes, so the
        analysis scripts read both arms the same way; the calls go to a separate
        file because there is no proxy response to log anymore.
        """
        thread.save_to_file(Path(self.output_dir, f"search_round_{round_no}.json"))
        Path(self.output_dir, f"tool_calls_round_{round_no}.json").write_text(
            json.dumps(rows, indent=4)
        )

    # ------------------------------------------------------------------ #
    # textual path: model writes calls, agent_proxy turns them into JSON
    # ------------------------------------------------------------------ #
    def search_iterative_textual(
        self,
        task: Task,
        sbfl_result: str,
        reproducer_result: str,
        reproduced_test_content: str | None,
    ) -> tuple[list[BugLocation], MessageThread]:
        """Main entry point of the search manager, textual variant.

        Kept verbatim so that the tool-call arm has a baseline in the same tree
        (`SEARCH_TOOLCALL=0`).  Returns:
            - Bug location info, which is a list of (code, intended behavior)
            - Class context code as string, or None if there is no context
            - The message thread that contains the search conversation.
        """
        search_api_generator = agent_search.generator(
            task.get_issue_statement(), sbfl_result, reproducer_result
        )
        # input to generator, should be (search_result_msg, re_search)
        # the first item is the results of search sent from backend
        # the second item is whether the agent should select APIs again, or proceed to analysis
        generator_input = None

        round_no = 0

        search_msg_thread: MessageThread | None = None  # for typing

        # TODO: change the global number to be local, since it's only for search
        for round_no in range(config.conv_round_limit):
            self.start_new_tool_call_layer()

            print_banner(f"CONTEXT RETRIEVAL ROUND {round_no}")

            # invoke agent search to choose search APIs
            agent_search_response, search_msg_thread = search_api_generator.send(
                generator_input
            )
            # print_retrieval(agent_search_response, f"round {round_no}")

            conversation_file = Path(self.output_dir, f"search_round_{round_no}.json")
            # save current state before starting a new round
            search_msg_thread.save_to_file(conversation_file)

            # extract json API calls from the raw response.
            selected_apis, proxy_threads = agent_proxy.run_with_retries(
                agent_search_response
            )

            logger.debug("Agent proxy return the following json: {}", selected_apis)

            proxy_msg_log = Path(self.output_dir, f"agent_proxy_{round_no}.json")
            proxy_messages = [thread.to_msg() for thread in proxy_threads]
            proxy_msg_log.write_text(json.dumps(proxy_messages, indent=4))

            if selected_apis is None:
                # agent search response could not be propagated to backend;
                # ask it to retry
                logger.debug(
                    "Could not extract API calls from agent search response, asking search agent to re-generate response."
                )
                search_result_msg = "The search API calls seem not valid. Please check the arguments you give carefully and try again."
                generator_input = (search_result_msg, True)
                continue

            # there are valid search APIs - parse them
            selected_apis_json: dict = json.loads(selected_apis)

            json_api_calls = selected_apis_json.get("API_calls", [])
            buggy_locations = selected_apis_json.get("bug_locations", [])

            formatted = []
            if json_api_calls:
                formatted.append("API calls:")
                for call in json_api_calls:
                    formatted.extend([f"\n- `{call}`"])

            if buggy_locations:
                formatted.append("\n\nBug locations")
                for location in buggy_locations:
                    s = ", ".join(f"{k}: `{v}`" for k, v in location.items())
                    formatted.extend([f"\n- {s}"])

            print_acr("\n".join(formatted), "Agent-selected API calls")

            # locations are confirmed by the agent - let's see whether the bug
            # locations are valid/precise
            if buggy_locations and (not json_api_calls):
                # dump the locations for debugging
                bug_loc_file = Path(
                    self.output_dir, "bug_locations_before_process.json"
                )
                bug_loc_file.write_text(json.dumps(buggy_locations, indent=4))

                new_bug_locations: list[BugLocation] = list()

                for loc in buggy_locations:
                    # this is the transformed bug location
                    new_bug_locations.extend(self.backend.get_bug_loc_snippets_new(loc))

                # remove duplicates in the bug locations
                unique_bug_locations: list[BugLocation] = []
                for loc in new_bug_locations:
                    if loc not in unique_bug_locations:
                        unique_bug_locations.append(loc)

                if new_bug_locations:

                    # some locations can be extracted, good to proceed to patch gen
                    bug_loc_file_processed = Path(
                        self.output_dir, "bug_locations_after_process.json"
                    )

                    json_obj = [loc.to_dict() for loc in new_bug_locations]
                    bug_loc_file_processed.write_text(json.dumps(json_obj, indent=4))

                    logger.debug(
                        f"Bug location extracted successfully: {new_bug_locations}"
                    )

                    return new_bug_locations, search_msg_thread

                # bug location is not precise enough to go into patch gen
                # let's prepare some message to be send to agent search
                # and go into next round
                logger.debug(
                    "Failed to retrieve code from all bug locations. Asking search agent to re-generate response."
                )
                search_result_msg = "Failed to retrieve code from all bug locations. You may need to check whether the arguments are correct or issue more search API calls."
                generator_input = (search_result_msg, True)
                continue

            # location not confirmed by the search agent - send backend result and go to next round
            collated_search_res_str = ""

            for api_call in json_api_calls:
                func_name, func_args = parse_function_invocation(api_call)
                # TODO: there are currently duplicated code here and in agent_proxy.
                func_unwrapped = getattr(self.backend, func_name)
                while "__wrapped__" in func_unwrapped.__dict__:
                    func_unwrapped = func_unwrapped.__wrapped__
                arg_spec = inspect.getfullargspec(func_unwrapped)
                arg_names = arg_spec.args[1:]  # first parameter is self

                assert len(func_args) == len(
                    arg_names
                ), f"Number of argument is wrong in API call: {api_call}"

                kwargs = dict(zip(arg_names, func_args))

                function = getattr(self.backend, func_name)
                result_str, _, call_ok = function(**kwargs)
                collated_search_res_str += f"Result of {api_call}:\n\n"
                collated_search_res_str += result_str + "\n\n"

                # record the api calls made and the call status
                self.add_tool_call_to_curr_layer(func_name, kwargs, call_ok)

            print_acr(collated_search_res_str, f"context retrieval round {round_no}")
            # send the results back to the search agent
            logger.debug(
                "Obtained search results from API invocation. Going into next retrieval round."
            )
            search_result_msg = collated_search_res_str
            generator_input = (search_result_msg, False)

        # used up all the rounds, but could not return the buggy locations
        logger.info("Too many rounds. Try writing patch anyway.")
        assert search_msg_thread is not None
        return [], search_msg_thread

    def start_new_tool_call_layer(self):
        self.tool_call_layers.append([])

    def add_tool_call_to_curr_layer(
        self, func_name: str, args: dict[str, str], result: bool
    ):
        self.tool_call_layers[-1].append(
            {
                "func_name": func_name,
                "arguments": args,
                "call_ok": result,
            }
        )

    def dump_tool_call_layers_to_file(self):
        """Dump the layers of tool calls to a file."""
        tool_call_file = Path(self.output_dir, "tool_call_layers.json")
        tool_call_file.write_text(json.dumps(self.tool_call_layers, indent=4))


# if __name__ == "__main__":
#     manager = SearchManager("/tmp", "/tmp/one")
#     func_name = "locate_snippet"
#     func_args = {"code_str": "_separable"}

#     # func_name = "outline_class"
#     # func_args = {"class_name": "ABC"}

#     function = getattr(manager.backend, func_name)

#     while "__wrapped__" in function.__dict__:
#         function = function.__wrapped__
#     arg_spec = inspect.getfullargspec(function)

#     print(arg_spec)
#     arg_names = arg_spec.args[1:]  # first parameter is self
#     kwargs = func_args

#     orig_func = getattr(manager.backend, func_name)
#     search_result, _, call_ok = orig_func(**kwargs)
