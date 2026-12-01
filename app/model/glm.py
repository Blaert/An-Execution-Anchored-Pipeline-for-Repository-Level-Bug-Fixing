"""
Interfacing with Zhipu GLM models（open.bigmodel.cn，OpenAI 兼容端点）。

本文件是 v9 的 deepseek.py 派生版本，**保留了全部 tool call 处理**
（请求里转发 tools / tool_choice，响应里把 tool_calls 解析成
FunctionCallIntent）。v9 的检索阶段（SEARCH_TOOLCALL=1）依赖这条路径，
所以不能直接用 auto-code-rover/app/model/glm.py —— 那份是所有 agent 都走
文本解析时期的实现，`call()` 收了 tools 但不转发，模型根本看不到工具 schema。

与 DeepSeek 的三个差异，都是 GLM-5.3 的硬约束：

1. **思考模式强制开启**
   GLM-5.3 不支持 `thinking={"type": "disabled"}`，传了请求直接失败。
   必须 `thinking={"type": "enabled"}` + `reasoning_effort` 调档；
   本实验统一 `low`（GLM_EFFORT=high|max 可覆盖）。

2. **默认输出预算 16384**
   思考 token 计入 `usage.completion_tokens` 且占用 `max_tokens`；
   沿用 8192 时较长的抽取调用会被思考吃光，表现为
   `finish_reason="length"` 且 content 为空。

3. **剥离历史里的 reasoning_content**
   与 DeepSeek 同样处理：历史 assistant 消息带该字段会被拒绝。
"""

import json
import os
import sys
from typing import Literal

from loguru import logger
from openai import BadRequestError, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
)
from tenacity import retry, stop_after_attempt, wait_random_exponential

from app.data_structures import FunctionCallIntent
from app.log import log_and_print
from app.model import common
from app.model.common import Model

DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"

# GLM-5.3 挂牌价折算（美元 / token）：输入 1.40 / 百万，输出 4.40 / 百万。
# 智谱国内站以人民币计价，要按人民币口径算成本时用
# GLM_COST_INPUT / GLM_COST_OUTPUT 覆盖成对应美元等价。
DEFAULT_COST_INPUT = 1.40 / 1_000_000
DEFAULT_COST_OUTPUT = 4.40 / 1_000_000


def get_api_key() -> str:
    """按优先级取 key，方便和已有环境变量共存。"""
    for var in ("GLM_API_KEY", "ZHIPU_API_KEY", "BIGMODEL_API_KEY", "OPENAI_KEY"):
        key = os.getenv(var)
        if key:
            return key
    print("Please set the GLM_API_KEY env var (or ZHIPU_API_KEY / BIGMODEL_API_KEY)")
    sys.exit(1)


def get_base_url() -> str:
    return os.getenv("GLM_API_BASE_URL") or DEFAULT_BASE_URL


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        log_and_print(f"Ignoring invalid {name}={raw!r}, fallback to {default}")
        return default


def thinking_extra_body() -> dict:
    """
    GLM-5.3 的思考模式**不能关闭**：传 thinking={"type": "disabled"} 会被服务端
    直接拒绝。所以这里恒发 enabled，只用 reasoning_effort 调强度。

    GLM_EFFORT=low（默认）| high | max。实测 low 档 reasoning_tokens=0
    （服务端不返回 reasoning_content），high 档才返回，且延迟差约 5 倍；
    本实验取 low。注意 low/high 下响应里**没有** reasoning_content 属于正常现象，
    不能当成"没开思考"。
    """
    effort = os.getenv("GLM_EFFORT", "low").strip().lower()
    if effort not in ("low", "high", "max"):
        log_and_print(f"Ignoring invalid GLM_EFFORT={effort!r}, fallback to low")
        effort = "low"
    return {"thinking": {"type": "enabled"}, "reasoning_effort": effort}


def strip_reasoning_content(messages: list[dict]) -> list[dict]:
    """GLM 不接受历史 assistant 消息里的 reasoning_content。"""
    cleaned = []
    for msg in messages:
        if isinstance(msg, dict) and "reasoning_content" in msg:
            msg = {k: v for k, v in msg.items() if k != "reasoning_content"}
        cleaned.append(msg)
    return cleaned


class GlmModel(Model):
    """
    GLM 模型基类（每个子类一个单例，和 OpenaiModel 一致）。
    """

    _instances = {}

    def __new__(cls):
        if cls not in cls._instances:
            cls._instances[cls] = super().__new__(cls)
            cls._instances[cls]._initialized = False
        return cls._instances[cls]

    def __init__(
        self,
        name: str,
        max_output_token: int,
        cost_per_input: float,
        cost_per_output: float,
        parallel_tool_call: bool = False,
    ):
        if self._initialized:
            return
        super().__init__(
            name,
            cost_per_input,
            cost_per_output,
            parallel_tool_call,
            # `call()` below forwards `tools` to the OpenAI-compatible endpoint
            # and returns `message.tool_calls`, so search can rely on it.
            supports_tools=True,
        )
        self.max_output_token = max_output_token
        self.client: OpenAI | None = None
        self._initialized = True

    def setup(self) -> None:
        if self.client is None:
            self.client = OpenAI(api_key=get_api_key(), base_url=get_base_url())

    def check_api_key(self) -> str:
        return get_api_key()

    def _max_tokens(self) -> int:
        return int(_env_float("GLM_MAX_TOKENS", float(self.max_output_token)))

    def _create(
        self,
        messages: list[dict],
        top_p: float,
        temperature: float,
        response_format: str,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
    ):
        assert self.client is not None
        extra_body = thinking_extra_body()
        kwargs = dict(
            model=self.name,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            top_p=top_p,
            max_tokens=self._max_tokens(),
            stream=False,
            extra_body=extra_body,
        )
        if response_format in ("text", "json_object"):
            kwargs["response_format"] = {"type": response_format}
        # Only sent when there is something to advertise: an empty list is
        # rejected by some OpenAI-compatible gateways, and `tool_choice` without
        # `tools` is meaningless.
        if tools:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        return self.client.chat.completions.create(**kwargs)

    def _build_result(self, response: ChatCompletion):
        usage_stats = response.usage
        assert usage_stats is not None

        input_tokens = int(usage_stats.prompt_tokens)
        output_tokens = int(usage_stats.completion_tokens)
        cost = self.calc_cost(input_tokens, output_tokens)

        common.thread_cost.process_cost += cost
        common.thread_cost.process_input_tokens += input_tokens
        common.thread_cost.process_output_tokens += output_tokens

        choice = response.choices[0]
        raw_response: ChatCompletionMessage = choice.message
        content = raw_response.content or ""
        if not content and choice.finish_reason == "length":
            log_and_print(
                f"GLM returned empty content with finish_reason=length "
                f"(max_tokens={self._max_tokens()}, effort={os.getenv('GLM_EFFORT', 'low')}). "
                f"提高 GLM_MAX_TOKENS，或降低 GLM_EFFORT（别设 max）。"
            )
        raw_tool_calls: list[ChatCompletionMessageToolCall] | None = raw_response.tool_calls

        # Mirror the OpenAI wrapper: turn the raw calls into intents as well, so
        # that a caller can use either form without special-casing DeepSeek.
        func_call_intents: list[FunctionCallIntent] = []
        for call in raw_tool_calls or []:
            try:
                arguments = json.loads(call.function.arguments or "{}", strict=False)
            except json.JSONDecodeError:
                logger.warning(
                    "Tool call {} carried unparsable arguments: {}",
                    call.function.name,
                    call.function.arguments,
                )
                arguments = {}
            func_call_intents.append(
                FunctionCallIntent(call.function.name, arguments, call.function)
            )

        return (
            content,
            raw_tool_calls,
            func_call_intents,
            cost,
            input_tokens,
            output_tokens,
        )

    # FIXME: the returned type contains OpenAI specific Types, which should be avoided
    @retry(wait=wait_random_exponential(min=30, max=600), stop=stop_after_attempt(6))
    def call(
        self,
        messages: list[dict],
        top_p: float = 1,
        tools: list[dict] | None = None,
        response_format: Literal["text", "json_object"] = "text",
        temperature: float | None = None,
        tool_choice: str | dict | None = None,
        **kwargs,
    ) -> tuple[
        str,
        list[ChatCompletionMessageToolCall] | None,
        list[FunctionCallIntent],
        float,
        int,
        int,
    ]:
        if temperature is None:
            temperature = common.MODEL_TEMP

        prepared = strip_reasoning_content(messages)
        try:
            response = self._create(
                prepared, top_p, temperature, response_format, tools, tool_choice
            )
        except BadRequestError as e:
            # GLM 的 json_object 模式要求 prompt 里出现 "json" 字样，
            # 个别模板不满足时会 400；此时退化成纯文本请求，靠上层解析兜底。
            if response_format == "json_object":
                logger.debug("json_object rejected by GLM ({}), retrying as text", e)
                response = self._create(
                    prepared, top_p, temperature, "text", tools, tool_choice
                )
            else:
                log_and_print(f"BadRequestError: {e.code} {e.message}")
                raise
        return self._build_result(response)


class Glm53(GlmModel):
    """GLM-5.3。上下文 1M，最大输出 128K，思考强制开启（默认 low）。"""

    def __init__(self):
        super().__init__(
            os.getenv("GLM_MODEL", "glm-5.3"),
            16384,
            _env_float("GLM_COST_INPUT", DEFAULT_COST_INPUT),
            _env_float("GLM_COST_OUTPUT", DEFAULT_COST_OUTPUT),
            parallel_tool_call=True,
        )
        self.note = (
            "GLM-5.3. 思考强制开启（thinking.type=enabled），"
            "强度由 GLM_EFFORT 控制，默认 low。"
        )
