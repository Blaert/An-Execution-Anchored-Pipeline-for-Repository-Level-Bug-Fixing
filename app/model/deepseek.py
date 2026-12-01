"""
Interfacing with DeepSeek models.

DeepSeek 官方 API 完全兼容 OpenAI 协议，因此这里直接复用 openai SDK，
只额外处理两件 DeepSeek 特有的事：

1. **关闭思考模式（默认）**
   deepseek-flash 是混合思考模型（服务端默认开启思考）。开启时响应里会带
   `reasoning_content`，而且这部分 token 计入 `usage.completion_tokens`。
   ACR 各 agent 只需要确定性的 JSON 抽取 / patch 生成，思考没有收益，还会把
   `max_tokens` 吃光（`finish_reason="length"` 且 `content` 为空），因此默认
   发送 `thinking={"type": "disabled"}`。注意该字段必须是**对象**，
   传布尔 `false` 会返回 422。

2. **剥离历史里的 reasoning_content**
   DeepSeek 收到历史消息里带 `reasoning_content` 的 assistant 消息会报错，
   发请求前统一剔除（该字段在 SDK 里落在 `model_extra`，不是标准字段）。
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

DEFAULT_BASE_URL = "https://api.deepseek.com"

# DeepSeek-V4.1-Flash 官方价（美元 / token，按空闲时段缓存未命中价，高峰翻倍）：
#   输入 0.15 美元 / 百万 token，输出 0.60 美元 / 百万 token
# 想算得更准可用 DEEPSEEK_COST_INPUT / DEEPSEEK_COST_OUTPUT 覆盖。
DEFAULT_COST_INPUT = 0.15 / 1_000_000
DEFAULT_COST_OUTPUT = 0.60 / 1_000_000


def get_api_key() -> str:
    """按优先级取 key，方便和已有环境变量共存。"""
    for var in ("DEEPSEEK_API_KEY", "DEEPSEEK_KEY", "OPENAI_KEY"):
        key = os.getenv(var)
        if key:
            return key
    print("Please set the DEEPSEEK_API_KEY env var (or DEEPSEEK_KEY / OPENAI_KEY)")
    sys.exit(1)


def get_base_url() -> str:
    return (
        os.getenv("DEEPSEEK_API_BASE_URL")
        or os.getenv("DEEPSEEK_BASE_URL")
        or DEFAULT_BASE_URL
    )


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
    构造 DeepSeek 的非标准请求字段。

    DEEPSEEK_THINKING=disabled（默认）→ 关闭思考，输出更短、更快、更便宜。
    DEEPSEEK_THINKING=enabled          → 开启思考，配合 DEEPSEEK_EFFORT(low/high/max)。
    """
    mode = os.getenv("DEEPSEEK_THINKING", "disabled").strip().lower()
    if mode in ("enabled", "on", "true", "yes", "1"):
        effort = os.getenv("DEEPSEEK_EFFORT", "low").strip().lower()
        body = {"thinking": {"type": "enabled"}}
        if effort:
            body["reasoning_effort"] = effort
        return body
    return {"thinking": {"type": "disabled"}}


def strip_reasoning_content(messages: list[dict]) -> list[dict]:
    """DeepSeek 不接受历史 assistant 消息里的 reasoning_content。"""
    cleaned = []
    for msg in messages:
        if isinstance(msg, dict) and "reasoning_content" in msg:
            msg = {k: v for k, v in msg.items() if k != "reasoning_content"}
        cleaned.append(msg)
    return cleaned


class DeepseekModel(Model):
    """
    DeepSeek 模型基类（每个子类一个单例，和 OpenaiModel 一致）。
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
        return int(_env_float("DEEPSEEK_MAX_TOKENS", float(self.max_output_token)))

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
                f"DeepSeek returned empty content with finish_reason=length "
                f"(max_tokens={self._max_tokens()}). 提高 DEEPSEEK_MAX_TOKENS，"
                f"或确认 DEEPSEEK_THINKING=disabled 生效。",
                style="red",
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
    @retry(wait=wait_random_exponential(min=30, max=600), stop=stop_after_attempt(3))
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
            # DeepSeek 的 json_object 模式要求 prompt 里出现 "json" 字样，
            # 个别模板不满足时会 400；此时退化成纯文本请求，靠上层解析兜底。
            if response_format == "json_object":
                logger.debug("json_object rejected by DeepSeek ({}), retrying as text", e)
                response = self._create(
                    prepared, top_p, temperature, "text", tools, tool_choice
                )
            else:
                log_and_print(f"BadRequestError: {e.code} {e.message}", style="red")
                raise
        return self._build_result(response)


class DeepseekFlash(DeepseekModel):
    """deepseek-flash (DeepSeek-V4.1-Flash)。上下文 1M，最大输出 384K。"""

    def __init__(self):
        super().__init__(
            "deepseek-flash",
            8192,
            _env_float("DEEPSEEK_COST_INPUT", DEFAULT_COST_INPUT),
            _env_float("DEEPSEEK_COST_OUTPUT", DEFAULT_COST_OUTPUT),
            parallel_tool_call=True,
        )
        self.note = "DeepSeek-V4.1-Flash. 思考模式默认关闭（DEEPSEEK_THINKING=disabled）。"
