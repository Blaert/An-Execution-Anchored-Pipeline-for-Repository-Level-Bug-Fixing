#!/usr/bin/env python3
"""v9 工具面自检：名字、参数、映射分发、旧名拒绝、文本调用检测。

在 v9 根目录下用 .venv_acr 的 python 执行：
    ~/Albert/_albert_final/.venv_acr/bin/python check_v9_tools.py
"""
import os
import sys

ROOT = os.environ.get(
    "V9ROOT", "/home/wch/Albert/_albert_final/RepoGraph/auto-code-rover_fix_v9"
)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from app.search import repograph_backend, search_tools  # noqa: E402

print("repograph_backend.enabled() =", repograph_backend.enabled())
# 强制把图工具也暴露出来，否则看不到 trace_graph
search_tools.repograph_enabled = lambda: True

specs = search_tools.tool_specs()
print("\n=== advertised tools ===")
for s in specs:
    f = s["function"]
    params = list(f["parameters"]["properties"])
    print(f'{f["name"]:24s} {params}')

print("\nnames:", search_tools.tool_names())
print("submit:", search_tools.SUBMIT_TOOL)
print("tool_choice:", search_tools.submit_tool_choice())


class Fake:
    """Records which backend method the dispatcher reached."""

    def __getattr__(self, name):
        def call(**kwargs):
            return (f"REACHED {name} with {sorted(kwargs)}", [], True)

        return call


fake = Fake()
print("\n=== dispatch (must reach the backend method of that name) ===")
bad = 0
for s in specs:
    f = s["function"]
    name = f["name"]
    if name == search_tools.SUBMIT_TOOL:
        continue
    args = {k: "x" for k in f["parameters"]["properties"]}
    text, ok = search_tools.dispatch(fake, name, args)
    print(f"  {name:24s} -> {text}")
    if not text.startswith("REACHED"):
        bad += 1

print("\n=== legacy name must be refused, not redirected ===")
for legacy in ("search_code", "search_method_in_class", "search_repograph",
               "submit_bug_locations"):
    text, ok = search_tools.dispatch(fake, legacy, {"code_str": "x"})
    refused = "no tool named" in text
    print(f"  {legacy:24s} refused={refused} ok={ok} :: {text[:80]}")
    if not refused:
        bad += 1

print("\n=== textual-call detection ===")
cases = [
    ("I will call locate_snippet(foo)", True),
    ("I will call search_code(foo)", True),
    ("'invoke name=\"trace_graph\"'", True),
    ("The function returns None.", False),
    # 不带括号 = 自然语言提及，不是"写了调用语法"。v4–v8 一向如此，不改，
    # 否则重命名就不再是唯一变量。
    ("Please call submit_locations when done.", False),
]
for text, want in cases:
    got = search_tools.looks_like_textual_call(text)
    flag = "ok" if got == want else "FAIL"
    print(f"  [{flag}] want={want} got={got} :: {text[:60]}")
    if got != want:
        bad += 1

print("\n=== argument validation message ===")
text, ok = search_tools.dispatch(fake, "read_function_in_file",
                                 {"function_name": "f", "file_path": "a.py"})
print(text)
if "file_name" not in text or "file_path" not in text:
    bad += 1

print("\nRESULT:", "PASS" if bad == 0 else f"FAIL ({bad})")
sys.exit(0 if bad == 0 else 1)
