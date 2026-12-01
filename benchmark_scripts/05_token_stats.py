#!/usr/bin/env python3
"""
汇总 runs/<tag> 下 ACR / Agentless / ExpeRepair 及各自 RepoGraph 版本的 token 消耗与成本。

三个主项目（acr / agentless / expe）都有 deepseek-flash 与 glm-5.3 两个版本，
臂名带 `_glm` 后缀的是 GLM-5.3 版（`acr` / `acr_glm`、`expe` / `expe_glm`），
ACR 的 RepoGraph 系列同样遵循这个规则（`acr_repograph_fix_v9` /
`acr_repograph_fix_v9_glm`）。下面的 ACR 臂表由 _expand_glm 统一派生 _glm 变体，
所以新加一个臂只需要在主表里加一行。

哪些臂真能跑 GLM，取决于 RepoGraph/ 下有没有对应的 `_glm` 源码树：
  有    acr_repograph_fix_v9 -> auto-code-rover_fix_v9_glm
        （只多 app/model/glm.py + register.py 里的一行注册，其余逐字节同 v9）
        acr（项目自带模型层）、agentless*（api_requests.py 的 glm 分支）、expe
  没有  acr_repograph / acr_nograph 以及尚未派生的 v 版本 —— 02_run.sh 会直接
        拒绝（见「GLM 臂的源码树分流」），那些 `_glm` 臂选了只会得到"没有数据"。
        这不是代码限制，是"树还没派生"；派生完不用改本脚本，跑一次就有数据。

计价按臂名切：带 `_glm` 段的臂按 GLM 价，其余按 DeepSeek 价。ACR 的 cost.json
里另存了 input/output_cost_per_token，两边可交叉核对（GLM 1.4e-6 / DeepSeek 1.5e-7）。

单价按臂名切换：DeepSeek 0.15/0.60 美元每百万 token，GLM 1.40/4.40；
想按自己的口径算（比如智谱国内站的人民币价）用 TOKEN_PRICE_IN / TOKEN_PRICE_OUT
（美元 / token）覆盖。注意 `--method all` 是把所有臂相加，不是单臂成本。

数据来源（各项目落盘能力不同，这里统一成一个口径）：
  acr        每实例一份 cost.json（项目原生能力，最完整）
  acr_repograph
             同 acr 口径：RepoGraph 版 ACR 落在
             acr_repograph/applicable_patch/<iid>_<时间戳>/cost.json，
             与 ACR 完全同构，所以直接复用同一套解析
  acr_nograph
             同 acr 口径（关图对照臂，产物同样在 <iid>_<时间戳>/cost.json）
  acr_repograph_fix
             同 acr 口径（图检索优化臂，实现包是 RepoGraph/auto-code-rover_fix；
             ACR 只负责调度与落盘，产物目录结构与原臂同构，故共用 stats_acr）
  acr_repograph_fix_v2
             同 acr_repograph_fix，只是同一份源码换个臂名目录（02_run.sh 的
             RUN_SUFFIX=_v2）再跑一版，用于 v1/v2 并排比较
  acr_repograph_fix_v4
             同 acr 口径；实现包 RepoGraph/auto-code-rover_fix_v4（reproducer 当裁判）。
             一个实例可能生成多份补丁，token 全部累计在同一份 cost.json 里
  acr_repograph_fix_v5 / _v6
             同 acr 口径（v5 加既有测试护栏、v6 加严格判决与最终提交点复查）
  acr_repograph_fix_v7
             同 acr 口径（v7 = v4 + 原生 tool call 检索）。这个臂除了 token 表，还会
             多打一张「检索阶段形态」表：每个实例是 tool call 还是文本两跳、几轮、
             几次调用、几次失败、几次 search_repograph，以及 输入token/轮。
             tool call 臂的产物是 tool_calls_round_<n>.json，文本臂是 agent_proxy_<n>.json，
             两种形态的 token 结构完全不同（前者少了 proxy 转 JSON 的输出，多了每轮
             重发 tools schema 的输入），所以必须并排看轮数才能归因。
  acr_repograph_fix_v7_textual
             v7 的文本对照臂（SEARCH_TOOLCALL=0），按目录名自动落进 ACR 口径
  acr_repograph_fix_v10
             同 acr 口径（= v9 + 补丁本地判分）。一个实例最多生成 3 个候选补丁，
             三次尝试的 token 全部累加在同一份 cost.json 里，所以「总 token ÷ 候选数」
             才是单次尝试的代价；拿总额直接和 v9 比会把「多试两次」误读成「每次更贵」。
             这个臂额外打一张「候选补丁」表：每例几个候选、本地判决、每候选多少 token。
  acr_my_repograph / acr_my_repograph_toolcall / acr_my_repograph_toolcall_nograph
             同一棵 v9 派生源码（源码里关掉复现机制）上的三臂消融，只拨两个开关：
             检索接口（文本两跳 / 原生 tool call）与图工具（开 / 关）。
             三者共用 stats_acr 与「检索阶段形态」表；无图臂的 repograph 次数应为 0。
  agentless  jsonl 里 file_traj / related_loc_traj / edit_loc_traj / traj 的 usage 字段
  agentless_repograph
             同 agentless 口径；RepoGraph 版把 localize 三段压进了一个进程，
             跑完由 RepoGraph/assemble_agentless_runs.py 拆回
             file_level / related_elements / edit_locations 三个目录
  agentless_nograph
             同 agentless_repograph 口径（同一个驱动、同一份拆目录逻辑），
             唯一差别是 prompt 里没有图上下文，用于「图」这一个变量的消融对照
  expe       runs/<tag>/expe/tokens/*.jsonl（model/common.py 的 atexit/signal 钩子按 stage 追加）；
             老一轮没有 tokens/ 时才回落解析运行日志里的
             "input_tokens=.. output_tokens=.. cost=.." 行（validation 阶段不含在内）

用法：
    python3 scripts/05_token_stats.py --tag demo
    python3 scripts/05_token_stats.py --tag demo --method agentless
    python3 scripts/05_token_stats.py --tag lite300 --method acr_repograph
    python3 scripts/05_token_stats.py --tag lite300 --method acr_repograph_fix
    python3 scripts/05_token_stats.py --tag lite300 --method acr_repograph_fix_v2
    python3 scripts/05_token_stats.py --tag lite300 --method acr_repograph_fix_v9
    python3 scripts/05_token_stats.py --tag lite300 --method acr_repograph_fix_v9_glm
    python3 scripts/05_token_stats.py --tag lite300 --method acr_my_repograph
    python3 scripts/05_token_stats.py --tag lite300 --method acr_my_repograph_toolcall
    python3 scripts/05_token_stats.py --tag lite300 --method acr_my_repograph_toolcall_nograph
    python3 scripts/05_token_stats.py --tag lite300 --method acr_glm
    python3 scripts/05_token_stats.py --tag lite300 --method agentless_glm
    python3 scripts/05_token_stats.py --tag lite300 --method agentless_repograph
    python3 scripts/05_token_stats.py --tag lite300 --method agentless_nograph
    python3 scripts/05_token_stats.py --tag lite300 --method agentless_repograph_fix
    python3 scripts/05_token_stats.py --tag demo --expe-log logs/demo_expe.log
    python3 scripts/05_token_stats.py --tag demo --json out/token_stats_demo.json

去重说明（很重要，直接 glob 所有 jsonl 会重复计费）：
  Agentless 每个阶段的 loc_outputs.jsonl 只写本阶段那一项 traj，但
  edit_location_individual/loc_merged_*_outputs.jsonl 是 edit_locations 的整份复制，
  _combined/、used_locs.jsonl 也不是新的 API 调用。所以这里按「角色」而非按文件统计：
      file     -> file_level_irrelevant 优先，其次 file_level
      related  -> related_elements 优先，其次 edit_locations
      edit     -> edit_locations
      repair   -> repair_sample_*/output.jsonl 里的 traj[*]
  每个角色只取第一个命中的阶段，避免同一份数据被算多次。

ACR 同一个实例如果跑过多次（目录名带时间戳），只取最新一份，同样是为了不重复计费。
ACR 的四个臂（acr / acr_repograph / acr_nograph / acr_repograph_fix）目录结构完全一致，
共用同一套解析。
"""
import argparse
import glob
import json
import os
import re
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "runs")
LOGS = os.path.join(BASE, "logs")

# DeepSeek 官方价（美元 / token），与 ACR cost.json 里的 cost_per_token 一致
PRICE_IN = 1.5e-07
PRICE_OUT = 6e-07

# 每个 LLM 的单价（美元 / token）。DeepSeek 与 GLM 差近一个数量级，
# 所以必须按臂名切价 —— 否则 GLM 臂的成本会被按 DeepSeek 价算低约 9 倍。
#   deepseek-flash  0.15 / 0.60 美元每百万 token
#   glm-5.3         1.40 / 4.40 美元每百万 token（按 z.ai 挂牌价折算）
PRICES = {
    "deepseek": (PRICE_IN, PRICE_OUT),
    "glm": (1.4e-06, 4.4e-06),
}
_PRICE = PRICES["deepseek"]

# 本地判分「主动放弃」的 reason。这些记录同样写 resolved=false，但语义是「不可判」：
# 既不能算修好了，也不能算没修好。统计时必须单独归类，否则会凭空多出一堆「误杀」。
UNJUDGED_REASONS = {
    "inconclusive", "unparsable-log", "timeout", "baseline-timeout", "baseline-error",
    "baseline-unparsable", "repo-disabled-after-timeouts", "validation-unavailable",
    "test-patch-unapplicable",
}


def _set_price(method):
    """按臂名切价：`*_glm` 用 GLM 价，其余用 DeepSeek 价。

    智谱国内站是人民币计价，要按自己的口径算，用 TOKEN_PRICE_IN /
    TOKEN_PRICE_OUT（美元 / token）覆盖即可。
    """
    global _PRICE
    pin, pout = os.getenv("TOKEN_PRICE_IN"), os.getenv("TOKEN_PRICE_OUT")
    if pin and pout:
        _PRICE = (float(pin), float(pout))
        return
    _PRICE = PRICES["glm"] if "glm" in method.split("_") else PRICES["deepseek"]


def _fmt(n):
    return f"{n:,}" if isinstance(n, int) else str(n)


def _money(x):
    return f"${x:.4f}"


def _cost(i, o):
    """按当前 _PRICE 计价；只有项目没自己落盘 cost 的路径才会走到这里。"""
    return _PRICE[0] * i + _PRICE[1] * o


# ---------------------------------------------------------------- ACR

def stats_acr(run_dir):
    """从 cost.json 汇总。同一实例多份时取最新的那份。"""
    files = glob.glob(os.path.join(run_dir, "**", "cost.json"), recursive=True)
    if not files:
        return None

    # 目录名形如 <iid>_2026-10-26_14-18-26，把时间戳之前的部分当实例 key
    best = {}
    for f in files:
        parent = os.path.basename(os.path.dirname(f))
        m = re.match(r"(.+?)_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$", parent)
        key = m.group(1) if m else parent
        mtime = os.path.getmtime(f)
        if key not in best or mtime > best[key][0]:
            best[key] = (mtime, f)

    rows = []
    for iid, (_, f) in sorted(best.items()):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        i = int(d.get("total_input_tokens") or 0)
        o = int(d.get("total_output_tokens") or 0)
        rows.append({
            "instance_id": iid,
            "input": i,
            "output": o,
            "total": i + o,
            "cost": float(d.get("total_cost") or _cost(i, o)),
            "elapsed": float(d.get("elapsed_seconds") or 0),
            "requests": d.get("total_requests"),  # 项目原生没记，通常为 None
            "source": os.path.relpath(f, BASE),
        })
    return rows


def search_shape(run_dir):
    """每个实例的检索阶段「长什么样」：tool call 还是文本两跳、几轮、几次调用。

    v7 起同一棵 ACR 目录里可能有两种检索实现，区别只在产物文件名：
      tool call 臂   <iid>/output_0/search/tool_calls_round_<n>.json
      文本两跳臂     <iid>/output_0/search/agent_proxy_<n>.json
    token 结构也因此不同（tool 臂少了 proxy 转 JSON 的输出，多了每轮重发 tools
    schema 的输入）。只看总额会把两种效应混在一起，所以把轮数/调用数并排打出来。
    """
    layer_files = glob.glob(os.path.join(run_dir, "**", "tool_call_layers.json"), recursive=True)
    if not layer_files:
        return None

    # 同一实例跑过多次时取最新一份，与 stats_acr 同口径
    best = {}
    for f in layer_files:
        inst_dir = os.path.dirname(os.path.dirname(os.path.dirname(f)))
        parent = os.path.basename(inst_dir)
        m = re.match(r"(.+?)_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$", parent)
        key = m.group(1) if m else parent
        mtime = os.path.getmtime(f)
        if key not in best or mtime > best[key][0]:
            best[key] = (mtime, f)

    rows = []
    for iid, (_, f) in sorted(best.items()):
        search_dir = os.path.dirname(f)
        tool_rounds = glob.glob(os.path.join(search_dir, "tool_calls_round_*.json"))
        text_rounds = glob.glob(os.path.join(search_dir, "agent_proxy_*.json"))
        mode = "tool" if tool_rounds else ("text" if text_rounds else "?")
        calls = failed = repograph = 0
        try:
            layers = json.load(open(f, encoding="utf-8"))
        except Exception:
            layers = []
        for layer in layers:
            for c in layer:
                calls += 1
                if not c.get("call_ok"):
                    failed += 1
                # v9 起工具改名为 trace_graph（v8 及以前是 search_repograph），两个都算
                if c.get("func_name") in ("search_repograph", "trace_graph"):
                    repograph += 1
        rows.append({
            "instance_id": iid,
            "mode": mode,
            "rounds": len(tool_rounds) or len(text_rounds),
            "calls": calls,
            "failed": failed,
            "repograph": repograph,
        })
    return rows or None


def print_shape(name, rows, token_rows):
    """把形态表打在 token 表下面，附带 输入token/轮（衡量每轮重发历史的规模）。"""
    if not rows:
        return
    by_inst = {r["instance_id"]: r for r in (token_rows or [])}
    print(f"\n--- 检索阶段形态（{name}）---")
    head = (f"{'instance_id':38s} {'mode':>5s} {'rounds':>7s} {'calls':>6s} "
            f"{'failed':>7s} {'repoG':>6s} {'in/轮':>10s}")
    print(head)
    print("-" * len(head))
    for r in rows:
        tok = by_inst.get(r["instance_id"])
        per = f"{tok['input'] // r['rounds']:,}" if (tok and r["rounds"]) else "-"
        print(f"{r['instance_id']:38s} {r['mode']:>5s} {r['rounds']:>7d} {r['calls']:>6d} "
              f"{r['failed']:>7d} {r['repograph']:>6d} {per:>10s}")
    print("-" * len(head))
    print(f"{'合计':38s} {'':>5s} {sum(r['rounds'] for r in rows):>7d} "
          f"{sum(r['calls'] for r in rows):>6d} {sum(r['failed'] for r in rows):>7d} "
          f"{sum(r['repograph'] for r in rows):>6d}")
    print("  注：mode=tool 是原生 tool call（tool_calls_round_*.json），mode=text 是 v4 的"
          "两跳（agent_proxy_*.json）；calls/failed 取自 tool_call_layers.json；"
          "in/轮 = 该实例输入 token ÷ 轮次")


def check_nograph(key, rows):
    """关图臂的自证：形态表里 repograph 次数必须为 0。

    名字里带 nograph 的臂（acr_nograph / acr_my_repograph_toolcall_nograph）跑的是
    「没有图工具」这个条件。v9 系的允许清单曾经无条件带着 trace_graph，只置
    ACR_REPOGRAPH=0 时模型仍能调通它，而调用在 tool_call_layers.json 里与普通检索
    同形 —— 所以这里按臂名数一遍；不为 0 就直说，别让这一轮混进对照结果。
    """
    if "nograph" not in key or not rows:
        return
    total = sum(r.get("repograph", 0) for r in rows)
    if total:
        bad = [r["instance_id"] for r in rows if r.get("repograph")]
        print(f"[warn] {key} 声称关图，但 trace_graph 被调用了 {total} 次"
              f"（{len(bad)} 个实例，如 {', '.join(bad[:3])}）——"
              f"这一轮不是「无图」条件，不能并进对照结果")


def patch_shape(run_dir):
    """v10 起一个实例可能产出多个候选补丁：每例几个、判过几个、最好的判决是什么。

    cost.json 是**一个实例一份**，3 次尝试全部累计进去。所以「v10 比 v9 贵」有两种
    完全不同的来源：
      1) 候选变多（每个实例最多 3 个）；
      2) 每次尝试变贵（重写提示词要带上失败清单）。
    直接看总额分不开这两者，会得出「v10 每次调用更贵」的错误结论。这里给出候选数，
    配合 token 表的输入量就能算出「输入 token ÷ 候选数」。

    判决取自 regression_<n>.json：与该候选的 extracted_patch_<n>.diff 同目录、同序号，
    由 app/api/local_eval.py 在判分时写出。择优顺序与 inference.select_patch 一致。

    注意：判分自己放弃的轮次（环境跑不动、日志解析不出、超时）也会写 resolved=false，
    所以**必须先看 reason 再看 resolved**，否则「不可判」会被算成「本地否决」——
    全量 300 例里这类有 49 例，足以让「误杀」从 3 虚增到 24。
    """
    dirs = [d for d in glob.glob(os.path.join(run_dir, "*", "*"))
            if os.path.isdir(d) and "__" in os.path.basename(d)]
    if not dirs:
        return None

    # 同一实例重跑过就有多份目录，优先取含 selected_patch.json 的那份（与 stats_acr 同口径）
    best = {}
    for d in dirs:
        iid = os.path.basename(d).split("_2026-")[0]
        has = os.path.exists(os.path.join(d, "selected_patch.json"))
        if iid not in best or (has and not best[iid][1]):
            best[iid] = (d, has)

    rank_of = {"resolved": 0, "unresolved": 1, "unjudged": 2, "regression": 3, "no-judge": 4}
    rows = []
    for iid, (d, _has) in sorted(best.items()):
        cands = glob.glob(os.path.join(d, "output_*", "extracted_patch_*.diff"))
        regs = glob.glob(os.path.join(d, "output_*", "regression_*.json"))
        if not cands and not regs:
            continue
        verdict = "no-judge"
        for f in regs:
            try:
                det = json.load(open(f, encoding="utf-8"))
            except Exception:
                continue
            reason = str(det.get("reason") or "")
            if reason in UNJUDGED_REASONS or reason.startswith("baseline"):
                # 判分主动放行：不是「修好了」，也不是「没修好」
                v = "unjudged"
            elif det.get("resolved"):
                v = "resolved"
            elif det.get("no_additional_failure"):
                v = "unresolved"
            else:
                v = "regression"
            if rank_of[v] < rank_of[verdict]:
                verdict = v
        rows.append({
            "instance_id": iid,
            "candidates": len(cands),
            "judged": len(regs),
            "verdict": verdict,
        })
    return rows or None


def print_patch_shape(name, rows, token_rows):
    if not rows:
        return
    by = {r["instance_id"]: r for r in (token_rows or [])}
    print(f"\n--- 候选补丁（{name}）---")
    head = (f"{'instance_id':38s} {'cand':>5s} {'judged':>7s} {'verdict':>10s} "
            f"{'in/cand':>10s}")
    print(head)
    print("-" * len(head))
    for r in rows:
        tok = by.get(r["instance_id"])
        n = max(1, r["candidates"])
        per = f"{tok['input'] // n:,}" if tok else "-"
        print(f"{r['instance_id']:38s} {r['candidates']:>5d} {r['judged']:>7d} "
              f"{r['verdict']:>10s} {per:>10s}")
    print("-" * len(head))
    dist = {}
    for r in rows:
        key = f"{r['candidates']}个"
        dist[key] = dist.get(key, 0) + 1
    print(f"{'合计':38s} {sum(r['candidates'] for r in rows):>5d} "
          f"{sum(r['judged'] for r in rows):>7d}")
    print("  候选数分布: " + "  ".join(f"{k}={v}" for k, v in sorted(dist.items()))
          + "   |  判决分布: "
          + "  ".join(f"{k}={sum(1 for r in rows if r['verdict'] == k)}"
                       for k in ("resolved", "unresolved", "regression", "unjudged", "no-judge")
                       if any(r["verdict"] == k for r in rows)))
    print("  注：cand=候选补丁数，judged=有判分记录的候选数；verdict 是该实例最好的一个"
          "（resolved > unresolved > unjudged > regression）。")
    print("      unjudged = 判分主动放行（超时/环境跑不动/日志解析不出），不算修好也不算没修好。")
    print("      in/cand = 该实例输入 token ÷ 候选数，用它和 v9 的单次尝试直接比；"
          "用总额比会把「多试两次」算成「每次更贵」。")


def _expand_glm(methods):
    """每个臂再生成一个 `_glm` 变体（同一方法换 LLM=glm-5.3）。

    02_run.sh 在 LLM=glm-5.3 时把产物落在 `<method>_glm/`，所以这里按同样的
    命名规则派生，免得每加一个 LLM 就把下面的表手抄一遍。
    """
    out = []
    for key, title, note in methods:
        out.append((key, title, note))
        out.append((
            key + "_glm",
            title + "（GLM-5.3）",
            note + "；LLM 换成 glm-5.3（思考开启、强度 low），产物在 "
            + key + "_glm/",
        ))
    return out


# 四个 ACR 臂共用 stats_acr（目录结构同构：applicable_patch/<iid>_<ts>/cost.json）。
# 放在这里而不是 main() 里，是为了 --method 的 choices 与打印标题只用一份定义。
_BASE_ACR_METHODS = [
    ("acr",
     "ACR (auto-code-rover)",
     "来源 cost.json，是项目原生落盘，口径最准"),
    ("acr_repograph",
     "ACR + RepoGraph",
     "来源 applicable_patch/<iid>_<时间戳>/cost.json，与 ACR 完全同构；"
     "只统计真正产出 cost.json 的实例（跑挂的实例自然缺席）"),
    ("acr_nograph",
     "ACR（关图对照）",
     "同 ACR 口径；提示词里没有 search_repograph，用来做干净的 A/B 基线"),
    ("acr_repograph_fix",
     "ACR + RepoGraph（图检索优化）",
     "同 ACR 口径；实现包换成 RepoGraph/auto-code-rover_fix，产物目录结构不变，"
     "所以与 acr_repograph 直接可比"),
    # 同一份源码再跑一版（v2 = 宣传门控 + 6000 体积）。臂名不是 02_run.sh 的内置
    # 方法，而是 `RUN_SUFFIX=_v2 bash scripts/02_run.sh acr_repograph_fix ...`
    # 追加后缀得到的目录，所以 stats_acr 的递归 glob 照样能扫到。
    ("acr_repograph_fix_v2",
     "ACR + RepoGraph（图检索优化 v2：宣传门控）",
     "同 ACR 口径；产物在 acr_repograph_fix_v2/（RUN_SUFFIX=_v2），"
     "与 acr_repograph_fix 是同一份源码、不同环境变量，可直接并排比较"),
    ("acr_repograph_fix_v3",
     "ACR + RepoGraph（v3：旧轮次工具结果截断）",
     "同 ACR 口径；实现包 RepoGraph/auto-code-rover_fix_v3。截断只改「发给模型的"
     "消息列表」，落盘的 search_round_*.json 仍是完整原文"),
    ("acr_repograph_fix_v4",
     "ACR + RepoGraph（v4：reproducer 当裁判）",
     "同 ACR 口径；实现包 RepoGraph/auto-code-rover_fix_v4。一个实例可能生成多份"
     "补丁（每轮一次），token 全部累计在同一份 cost.json 里，所以与 fix 臂可直接比"),
    ("acr_repograph_fix_v5",
     "ACR + RepoGraph（v5：既有测试护栏）",
     "同 ACR 口径；实现包 RepoGraph/auto-code-rover_fix_v5。判据参数与 v4 同参，"
     "差异只有判决通过后那道 PASS_TO_PASS 检查"),
    ("acr_repograph_fix_v6",
     "ACR + RepoGraph（v6：严格判决 + 最终提交点复查）",
     "同 ACR 口径；实现包 RepoGraph/auto-code-rover_fix_v6"),
    ("acr_repograph_fix_v7",
     "ACR + RepoGraph（v7：原生 tool call 检索）",
     "同 ACR 口径；实现包 RepoGraph/auto-code-rover_fix_v7（= v4 的检索接口换成 "
     "tools=[...]，判据逻辑未改）。下面另有一张「检索阶段形态」表：轮数/调用数/失败数/"
     "repograph 次数，以及输入token÷轮数"),
    ("acr_repograph_fix_v7_textual",
     "ACR + RepoGraph（v7 的文本对照臂）",
     "同 ACR 口径；同一份源码 SEARCH_TOOLCALL=0，跑 v4 的两跳文本路径。"
     "形态表里应为 mode=text"),
    ("acr_repograph_fix_v8",
     "ACR + RepoGraph（v8：修父类方法检索传参）",
     "同 ACR 口径；实现包 RepoGraph/auto-code-rover_fix_v8（= v7 + 一行修复："
     "_get_inherited_methods 里改为 search_method_in_class(**super_call)）。"
     "与 v7 的差异只有这一个变量，可直接并排比较"),
    ("acr_repograph_fix_v8_textual",
     "ACR + RepoGraph（v8 的文本对照臂）",
     "同 ACR 口径；同一份源码 SEARCH_TOOLCALL=0。形态表里应为 mode=text"),
    ("acr_repograph_fix_v9",
     "ACR + RepoGraph（v9：工具名与方法名统一）",
     "同 ACR 口径；实现包 RepoGraph/auto-code-rover_fix_v9（= v8 + 全量改名："
     "search_* -> outline_class/read_*/locate_snippet，search_repograph -> trace_graph，"
     "submit_bug_locations -> submit_locations；backend 方法名与两条臂的 prompt 一并改，"
     "参数名未动）。与 v8 的差异只有命名这一个变量。"
     "带 _glm 的变体用 RepoGraph/auto-code-rover_fix_v9_glm：与 v9 除 "
     "app/model/glm.py + register.py 一行注册外逐字节相同，所以两臂之差只有模型层"),
    ("acr_repograph_fix_v9_textual",
     "ACR + RepoGraph（v9 的文本对照臂）",
     "同 ACR 口径；同一份源码 SEARCH_TOOLCALL=0。文本臂的 prose menu 也已换成同一套名字，"
     "所以形态表里 mode=text 且工具名与 v9 相同"),
    # v10 = v9 + 本地判分。一个实例最多 3 个候选补丁，token 全部累计在同一份 cost.json，
    # 所以它的「贵」有两种来源：候选变多、或每次尝试变贵（重写提示词带上了失败清单）。
    # 下面那张候选补丁表就是用来分开这两种来源的。
    ("acr_repograph_fix_v10",
     "ACR + RepoGraph（v10：补丁本地判分 + 重写回路）",
     "同 ACR 口径；实现包 RepoGraph/auto-code-rover_fix_v10（= v9 + 应用 test_patch 后按 "
     "FAIL_TO_PASS/PASS_TO_PASS 判分，不合格把失败清单喂回去重写，最多 3 个候选）。"
     "3 次尝试的 token 累计在同一份 cost.json，请用下面的「候选补丁」表按 token÷候选数 "
     "和 v9 的单次尝试对比"),
    ("acr_repograph_fix_v10_textual",
     "ACR + RepoGraph（v10 的文本对照臂）",
     "同 ACR 口径；同一份源码 SEARCH_TOOLCALL=0，判分参数与 tool call 臂完全同参"),
    # 三臂消融：同一棵 v9 派生源码、同样关掉复现机制，只拨两个开关
    # （检索接口 SEARCH_TOOLCALL / 图工具 ACR_REPOGRAPH），所以三者可直接并排比。
    ("acr_my_repograph",
     "ACR + RepoGraph（关复现器 + 文本两跳）",
     "同 ACR 口径；实现包 RepoGraph/acr_my_repograph（= v9 关掉复现机制，"
     "检索走 v4 的两跳：模型写调用文本 + proxy 转 JSON）。形态表里应为 mode=text"),
    ("acr_my_repograph_toolcall",
     "ACR + RepoGraph（关复现器 + 原生 tool call）",
     "同 ACR 口径；实现包 RepoGraph/acr_my_repograph_toolcall（= v9 关掉复现机制、"
     "保留原生 tool call 检索）。与 acr_my_repograph 的唯一差异是 SEARCH_TOOLCALL："
     "后者为 0 走文本两跳，本臂为 1，形态表里应为 mode=tool"),
    ("acr_repograph_fix_v9_nograph",
     "ACR + RepoGraph（v9 保留复现机制 + tool call + 无图工具）",
     "同 ACR 口径；实现包 RepoGraph/auto-code-rover_fix_v9_nograph（= auto-code-rover_fix_v9 "
     "的副本，dispatch 允许清单与 tool_specs 同源）。保留复现器与验收回路，仅关掉图工具 "
     "（ACR_REPOGRAPH=0）。形态表里应为 mode=tool 且 repograph 次数为 0"),
    ("acr_my_repograph_toolcall_nograph",
     "ACR + RepoGraph（关复现器 + tool call + 无图工具）",
     "同 ACR 口径；实现包 RepoGraph/acr_my_repograph_toolcall_nograph（= "
     "acr_my_repograph_toolcall 的副本，dispatch 的允许清单与 tool_specs 同源）。"
     "与上一臂的唯一差异是 ACR_REPOGRAPH=0：工具列表里没有 trace_graph，dispatch "
     "也不接受这个名字。形态表里应为 mode=tool 且 repograph 次数为 0 —— "
     "不为 0 说明这一轮并不是「无图」条件，不能拿来和上面两臂比"),
]
ACR_METHODS = _expand_glm(_BASE_ACR_METHODS)


# ---------------------------------------------------------- Agentless

# 角色 -> 要统计的 (阶段目录, traj 字段名, 是否可与同角色其它项累加)
#
# 依据 02_run.sh 的真实调用顺序判定「谁是新请求、谁是复制」：
#   file_level            独立调用 localize()            -> 真实
#   file_level_irrelevant 独立调用 localize_irrelevant() -> 真实（与上面是两个不同 prompt）
#   related_elements      独立调用 localize_function..() -> 真实
#   edit_locations        --start_file related_elements，其 related_loc_traj 是从上一步
#                         拷下来的（localize.py:158 直接 locs["related_loc_traj"]），不是新请求
#   edit_location_individual  --merge 产物，与 edit_locations 内容相同 -> 不算
AGENTLESS_RULES = [
    ("file", [(("file_level", "file_traj"), True),
              (("file_level_irrelevant", "file_traj"), True)]),
    ("related", [(("related_elements", "related_loc_traj"), True),
                 (("edit_locations", "related_loc_traj"), False)]),
    ("edit", [(("edit_locations", "edit_loc_traj"), True)]),
]


def _iter_usage(obj):
    """递归找 {usage: {prompt_tokens, completion_tokens}} 结构。"""
    if isinstance(obj, dict):
        u = obj.get("usage")
        if isinstance(u, dict) and ("prompt_tokens" in u or "completion_tokens" in u):
            yield u
        for v in obj.values():
            yield from _iter_usage(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_usage(v)


def _read_jsonl(path):
    out = []
    try:
        for line in open(path, encoding="utf-8", errors="ignore"):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    except Exception:
        pass
    return out


# Agentless 系四个臂共用 stats_agentless：产物形状同构（localize 三段 + repair_sample_1），
# 差别只在 prompt 里有没有图上下文。放在这里同样是为了 choices 与标题只定义一份。
_BASE_AGENTLESS_METHODS = [
    ("agentless",
     "Agentless",
     "来源各阶段 jsonl 的 traj.usage；已排除 edit_location_individual/"
     " 与 _combined/ 的副本，每个角色只取一个阶段"),
    ("agentless_repograph",
     "Agentless + RepoGraph",
     "来源各阶段 jsonl 的 traj.usage；localize 三段已由 "
     "assemble_agentless_runs.py 拆到 file_level / related_elements / "
     "edit_locations，repair 取 repair_sample_1/output.jsonl 的 traj"),
    ("agentless_nograph",
     "Agentless（关图对照）",
     "同 Agentless + RepoGraph 口径（同一个驱动、同一份拆目录逻辑）；"
     "差别只是 localize/repair 的 prompt 里没有图上下文"),
    ("agentless_repograph_fix",
     "Agentless-Fix（图检索改方向）",
     "同 Agentless + RepoGraph 口径；实现包换成 RepoGraph/agentless_fix，"
     "图上下文改为 1-hop 邻域 + 过滤测试 + 去重 + 总量封顶"),
]
AGENTLESS_METHODS = _expand_glm(_BASE_AGENTLESS_METHODS)


def _accumulate(inst_dir, stage, field):
    """统计单个 (阶段, 字段) 的 usage。返回 (input, output, requests, path)。"""
    p = os.path.join(inst_dir, stage, "loc_outputs.jsonl")
    if not os.path.exists(p):
        return 0, 0, 0, None
    recs = _read_jsonl(p)
    i = o = n = 0
    for r in recs:
        v = r.get(field)
        if v in (None, [], {}):
            continue
        for u in _iter_usage(v):
            i += int(u.get("prompt_tokens") or 0)
            o += int(u.get("completion_tokens") or 0)
            n += 1
    return (i, o, n, os.path.relpath(p, BASE)) if n else (0, 0, 0, None)


def stats_agentless(run_dir):
    inst_dirs = sorted(
        d for d in glob.glob(os.path.join(run_dir, "*"))
        if os.path.isdir(d) and "__" in os.path.basename(d)
    )
    if not inst_dirs:
        return None

    rows = []
    for d in inst_dirs:
        i = o = n = 0
        srcs = []
        for role, cands in AGENTLESS_RULES:
            role_n = 0
            for (stage, field), additive in cands:
                ri, ro, rn, used = _accumulate(d, stage, field)
                if not rn:
                    continue
                # additive=False 表示这份数据是从上游阶段拷下来的副本，
                # 只有在本角色尚无任何真实命中时才拿来兜底
                if not additive and role_n:
                    continue
                i += ri
                o += ro
                n += rn
                role_n += rn
                srcs.append(f"{role}:{stage}")

        # repair 阶段：output.jsonl 的 traj[*]（每个 sample 一次请求）
        ri = ro = rn = 0
        for p in sorted(glob.glob(os.path.join(d, "repair_sample_*", "output.jsonl"))):
            for r in _read_jsonl(p):
                for u in _iter_usage(r.get("traj") or []):
                    ri += int(u.get("prompt_tokens") or 0)
                    ro += int(u.get("completion_tokens") or 0)
                    rn += 1
        if rn:
            srcs.append("repair")
        i += ri
        o += ro
        n += rn

        if not n:
            continue
        rows.append({
            "instance_id": os.path.basename(d),
            "input": i,
            "output": o,
            "total": i + o,
            "cost": _cost(i, o),
            "requests": n,
            "elapsed": 0.0,
            "source": "+".join(srcs),
        })
    return rows


# -------------------------------------------------------- ExpeRepair

def stats_expe_tokens(run_dir):
    """读 model/common.py 落盘的 tokens/<iid>.jsonl（每个 stage 一行，追加写）。"""
    files = sorted(glob.glob(os.path.join(run_dir, "tokens", "*.jsonl")))
    if not files:
        return None

    rows = []
    for f in files:
        name = os.path.basename(f)[:-len(".jsonl")]
        per_stage = {}
        i = o = n = 0
        cost = 0.0
        for r in _read_jsonl(f):
            st = r.get("stage") or "?"
            per_stage[st] = per_stage.get(st, 0) + int(r.get("requests") or 0)
            i += int(r.get("input") or 0)
            o += int(r.get("output") or 0)
            n += int(r.get("requests") or 0)
            cost += float(r.get("cost") or 0)
        if not n:
            continue
        iid = "validation(全部实例)" if name.startswith("_") else name
        rows.append({
            "instance_id": iid,
            "input": i,
            "output": o,
            "total": i + o,
            "cost": cost,
            "requests": n,
            "elapsed": 0.0,
            "source": "tokens/" + name + ".jsonl[" +
                      ",".join(f"{k}:{v}" for k, v in per_stage.items()) + "]",
        })
    return rows or None


COST_LINE = re.compile(
    r"input_tokens=(\d+),\s*output_tokens=(\d+),\s*cost=([\d.eE+-]+)"
)


def stats_expe(log_path):
    """ExpeRepair 没有落盘，从日志解析。"""
    if not log_path or not os.path.exists(log_path):
        return None, 0

    per_inst = {}
    cur = "unknown"
    total_n = 0
    with open(log_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            # 02_run.sh 每个实例前会打 "########## <iid> (repo=...)"
            m = re.search(r"#{5,}\s+(\S+__\S+?)\s", line)
            if m:
                cur = m.group(1)
                per_inst.setdefault(cur, {"input": 0, "output": 0, "cost": 0.0, "requests": 0})
            m = COST_LINE.search(line)
            if m:
                d = per_inst.setdefault(cur, {"input": 0, "output": 0, "cost": 0.0, "requests": 0})
                d["input"] += int(m.group(1))
                d["output"] += int(m.group(2))
                d["cost"] += float(m.group(3))
                d["requests"] += 1
                total_n += 1

    # 日志里的 cost 行是 log_and_cprint 打的，同一条会出现在日志和终端，
    # 若日志里重复了两遍（重定向+tee），这里按请求数去不掉的，交给调用方看 requests 判断。
    rows = []
    for iid, d in sorted(per_inst.items()):
        if not d["requests"]:
            continue
        rows.append({
            "instance_id": iid,
            "input": d["input"],
            "output": d["output"],
            "total": d["input"] + d["output"],
            "cost": d["cost"] or _cost(d["input"], d["output"]),
            "requests": d["requests"],
            "elapsed": 0.0,
            "source": f"log:{os.path.basename(log_path)}",
        })
    return rows, total_n


def find_expe_log(tag):
    """优先找与本 tag 相关的日志；找不到则回落到最新的 expe 日志并标记 exact=False。

    返回 (path, exact)。exact=False 时说明这份日志可能是别的 tag 的，调用方要告警。
    """
    # 文件名里同时含 tag 和 expe 就算本 tag 的日志
    # （覆盖 demo_expe.log / expe1_fast.log / 2026-10-26_expe1.log 等命名习惯）
    hits = [
        f for f in glob.glob(os.path.join(LOGS, "*.log"))
        if "expe" in os.path.basename(f).lower() and tag in os.path.basename(f)
    ]
    if hits:
        return max(hits, key=os.path.getmtime), True

    hits = sorted(glob.glob(os.path.join(LOGS, "*expe*.log")), key=os.path.getmtime, reverse=True)
    return (hits[0], False) if hits else (None, False)


def _newest_mtime(d):
    """目录下所有文件里最新的 mtime（用于判断"这一轮是什么时候跑完的"）。"""
    t = 0.0
    for root, _dirs, files in os.walk(d):
        for f in files:
            try:
                t = max(t, os.path.getmtime(os.path.join(root, f)))
            except OSError:
                pass
    return t


def _expe_common_py():
    """定位 ExpeRepair 的 model/common.py（token 落盘补丁所在文件）。"""
    for c in (
        os.environ.get("EXPREP_COMMON_PY"),
        os.path.join(os.path.dirname(BASE), "ExpeRepair", "ExpeRepair-v1.0",
                     "model", "common.py"),
    ):
        if c and os.path.exists(c):
            return c
    return None


def diagnose_expe(run_dir, tag):
    """tokens/*.jsonl 拿不到时回答"为什么没有"，而不是只丢一句"没有数据"。"""
    lines = []
    arm_dir_name = os.path.basename(run_dir.rstrip("/"))
    if not os.path.isdir(run_dir):
        lines.append(f"runs/{tag}/{arm_dir_name}/ 不存在 —— 这个 tag 从来没跑过 expe 方法")
        return lines

    latest = _newest_mtime(run_dir)
    latest_s = time.strftime("%m-%d %H:%M", time.localtime(latest)) if latest else "?"

    if not os.path.isdir(os.path.join(run_dir, "tokens")):
        lines.append(f"runs/{tag}/{arm_dir_name}/tokens/ 不存在 —— 跑这一轮时环境变量 EXPREP_COST_JSON "
                     f"没有被导出（旧版 02_run.sh 的 expe 分支没有这一行）")
    else:
        lines.append(f"runs/{tag}/{arm_dir_name}/tokens/ 存在但没有任何 *.jsonl —— 进程在落盘前被 "
                     f"SIGKILL / OOM 直接杀掉（SIGTERM 有钩子，SIGKILL 拦不住）")

    common = _expe_common_py()
    if common:
        pt = os.path.getmtime(common)
        pt_s = time.strftime("%m-%d %H:%M", time.localtime(pt))
        rel = os.path.relpath(common, os.path.dirname(BASE))
        if latest and latest < pt:
            lines.append(f"时间线佐证：本轮 expe 产物最后写入 {latest_s}，而 {rel} 里的落盘补丁写于 "
                         f"{pt_s} —— 这一轮早于补丁，token 从未被记录过，事后无法回填")
        else:
            lines.append(f"时间线：本轮产物最后写入 {latest_s}，晚于补丁写入时间 {pt_s} —— "
                         f"补丁本该生效却没有文件，请检查该次运行的 02_run.sh 是否 export 了 "
                         f"EXPREP_COST_JSON（以及 $OUT/tokens 能否写）")

    lines.append("结论：ExpeRepair 的 usage 只在进程退出时由 atexit/signal 钩子落盘，"
                 "历史轮次补不回来；要拿到数字只能用当前脚本重跑该 tag 的 expe")
    return lines


# ------------------------------------------------------------- 输出

def print_table(name, rows, note=""):
    if not rows:
        print(f"\n[{name}] 没有数据")
        return
    ti = sum(r["input"] for r in rows)
    to = sum(r["output"] for r in rows)
    tc = sum(r["cost"] for r in rows)
    tn = sum(r["requests"] or 0 for r in rows)
    te = sum(r["elapsed"] for r in rows)

    # 全局桶（如 ExpeRepair 的 _validation.jsonl）不是实例，别算进实例数
    n_inst = sum(1 for r in rows if "__" in str(r["instance_id"]))
    n_glob = len(rows) - n_inst
    cnt = f"{n_inst} 个实例"
    if n_glob:
        cnt += f" + {n_glob} 条全局记录"
    print(f"\n=== {name} | {cnt} ===")
    head = f"{'instance_id':38s} {'requests':>8s} {'input':>10s} {'output':>9s} {'total':>10s} {'cost':>10s}"
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r['instance_id']:38s} "
              f"{(str(r['requests']) if r['requests'] else '-'):>8s} "
              f"{_fmt(r['input']):>10s} {_fmt(r['output']):>9s} "
              f"{_fmt(r['total']):>10s} {_money(r['cost']):>10s}")
    print("-" * len(head))
    print(f"{'合计':38s} {(str(tn) if tn else '-'):>8s} "
          f"{_fmt(ti):>10s} {_fmt(to):>9s} {_fmt(ti + to):>10s} {_money(tc):>10s}")
    if te:
        print(f"  墙钟总耗时 {te/60:.1f} 分钟（并行时不能直接相加，仅参考）")
    if note:
        print(f"  注：{note}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tag", required=True, help="runs/<tag> 的 tag 名")
    # 已知臂由上面的列表派生；此外还接受「runs/<tag>/ 下真实存在的任意目录名」，
    # 这样用 RUN_SUFFIX=_r2 之类追加出来的臂不用回头改这张表。
    ap.add_argument("--method", default="all", metavar="METHOD",
                    help="臂名；已知臂见下方列表，也可以直接给 runs/<tag>/ 下的目录名")
    ap.add_argument("--expe-log", default=None,
                    help="ExpeRepair 运行日志路径（默认按 tag 自动找 logs/*expe*.log）")
    ap.add_argument("--json", default=None, help="把结果另存为 json")
    args = ap.parse_args()

    run_dir = os.path.join(RUNS, args.tag)
    if not os.path.isdir(run_dir):
        print(f"[error] 目录不存在: {run_dir}")
        sys.exit(2)

    # 未知臂名：若目录真实存在（含 cost.json）就按 ACR 口径临时注册
    known = (["all"]
             + [k for k, _, _ in ACR_METHODS + AGENTLESS_METHODS]
             + ["expe", "expe_glm"])
    if args.method not in known:
        cand = os.path.join(run_dir, args.method)
        if os.path.isdir(cand) and glob.glob(os.path.join(cand, "**", "cost.json"), recursive=True):
            ACR_METHODS.insert(0, (
                args.method,
                f"ACR 臂：{args.method}",
                f"不在预置表里，按「runs/{args.tag}/{args.method}/ 下存在 cost.json」"
                f"临时按 ACR 口径统计（通常是 RUN_SUFFIX 追加出来的臂）",
            ))
        elif args.method.startswith("expe") and os.path.isdir(cand):
            # ExpeRepair 臂没有 cost.json，落盘是 tokens/*.jsonl；
            # RUN_SUFFIX 追加出来的 expe_r2 / expe_glm_r2 走这里，交给下面的 expe 分支。
            pass
        elif args.method.startswith("agentless") and os.path.isdir(cand):
            # Agentless 臂也没有 cost.json，token 在各阶段 jsonl 的 traj.usage 里。
            # RUN_SUFFIX 追加出来的 agentless_glm_smoke / agentless_glm_r2 走这里
            # （预置表里只有不带后缀的 agentless_glm）。计价按 _set_price 的
            # "glm" in method.split("_") 判定，所以带 _glm_ 段仍按 GLM 价。
            AGENTLESS_METHODS.insert(0, (
                args.method,
                f"Agentless 臂：{args.method}",
                f"不在预置表里，按 runs/{args.tag}/{args.method}/ 各阶段 jsonl 的 "
                f"traj.usage 统计（通常是 RUN_SUFFIX 追加出来的臂）",
            ))
        else:
            print(f"[error] 未知 method: {args.method}")
            print("  已知: " + ", ".join(known))
            print(f"  也可指定 runs/{args.tag}/ 下真实存在的臂目录；当前有：")
            for d in sorted(os.listdir(run_dir)):
                p = os.path.join(run_dir, d)
                if os.path.isdir(p) and d not in ("maps", "logs"):
                    print(f"    {d}")
            sys.exit(2)

    result = {"tag": args.tag, "price_per_token": {"input": PRICE_IN, "output": PRICE_OUT},
              "methods": {}, "shapes": {}}
    order, all_i, all_o, all_c = [], 0, 0, 0.0

    for key, title, note in ACR_METHODS:
        if args.method not in ("all", key):
            continue
        _set_price(key)
        rows = stats_acr(os.path.join(run_dir, key))
        if rows:
            print_table(title, rows, note)
            # 检索阶段形态（v7 的 tool call / v4 的文本两跳在同一张表里可直接看出）
            shape = search_shape(os.path.join(run_dir, key))
            if shape:
                print_shape(title, shape, rows)
                check_nograph(key, shape)
                result.setdefault("shapes", {})[key] = shape
            # 候选补丁（v10 起有）：把「候选变多」与「每次尝试变贵」分开
            patch = patch_shape(os.path.join(run_dir, key))
            if patch:
                print_patch_shape(title, patch, rows)
                result.setdefault("patches", {})[key] = patch
            result["methods"][key] = rows
            order.append((key, rows))
            all_i += sum(r["input"] for r in rows)
            all_o += sum(r["output"] for r in rows)
            all_c += sum(r["cost"] for r in rows)
        else:
            print(f"\n[{title}] 没有找到 cost.json"
                  f"（runs/{args.tag}/{key}/ 下没有 applicable_patch/*/cost.json，可能还没跑完）")

    for key, title, note in AGENTLESS_METHODS:
        if args.method not in ("all", key):
            continue
        _set_price(key)
        rows = stats_agentless(os.path.join(run_dir, key))
        if rows:
            print_table(title, rows, note)
            result["methods"][key] = rows
            order.append((key, rows))
            all_i += sum(r["input"] for r in rows)
            all_o += sum(r["output"] for r in rows)
            all_c += sum(r["cost"] for r in rows)
        else:
            print(f"\n[{title}] 没有找到带 usage 的产物"
                  f"（runs/{args.tag}/{key}/ 下没有 <iid>/<stage>/loc_outputs.jsonl，可能还没跑完）")

    # 要统计的 ExpeRepair 臂：
    #   --method all        -> 预置的 expe / expe_glm 两个
    #   --method expe_xxx   -> 就是它本人（RUN_SUFFIX 追加出来的 expe_r2 / expe_glm_r2 等）
    if args.method == "all":
        # 只统计真实存在的预置臂；两个都没有时仍走 expe 的报错，提示怎么排查
        expe_targets = [k for k in ("expe", "expe_glm")
                        if os.path.isdir(os.path.join(run_dir, k))] or ["expe"]
    elif args.method.startswith("expe"):
        expe_targets = [args.method]
    else:
        expe_targets = []

    for expe_key in expe_targets:
        # expe_glm 的产物在 runs/<tag>/expe_glm/（02_run.sh 按 LLM 加后缀）
        _set_price(expe_key)
        run_expe = os.path.join(run_dir, expe_key)
        title = "ExpeRepair" if expe_key == "expe" else f"ExpeRepair（{expe_key}）"
        rows = stats_expe_tokens(run_expe)
        explained = False
        if rows:
            print_table(title, rows,
                        "来源 runs/<tag>/<arm>/tokens/*.jsonl（model/common.py 的 atexit 钩子按 "
                        "stage 追加），覆盖 reproduce / localize / generate / validation 全阶段")
        elif expe_key not in ("expe", "expe_glm"):
            # 非预置臂（RUN_SUFFIX 变体）：没有 tokens 就直说，不去翻日志——日志里可能是
            # 同 tag 另一个 expe 臂的数据，张冠李戴比没有数字更糟。
            print(f"\n[{title}] 没有 tokens/*.jsonl（{run_expe}）：要么还没跑完，要么臂名不对")
            explained = True
        else:
            log, exact = (args.expe_log, True) if args.expe_log else find_expe_log(args.tag)
            rows, _ = stats_expe(log)
            if rows and exact:
                # 本 tag 自己的日志还能解析，属于"旧数据"路径
                print_table(f"{title}（旧数据：从日志解析）", rows,
                            f"解析 {os.path.relpath(log, BASE)} 的 cost 行；项目没有 cost 落盘文件，"
                            f"且 validation 阶段不计 token，数字偏低。"
                            f"用新版 02_run.sh 重跑即可拿到完整数据")
            else:
                print(f"\n[{title}] 没有 tag={args.tag} 的 token 数据，原因：")
                for ln in diagnose_expe(run_expe, args.tag):
                    print(f"  - {ln}")
                if rows and not exact:
                    tn = sum(r["requests"] or 0 for r in rows)
                    tot = sum(r["total"] for r in rows)
                    print(f"  参考（未计入合计）：{os.path.relpath(log, BASE)} 里有一份别的 tag 的数据 "
                          f"（{tn} 请求 / {_fmt(tot)} tokens / {_money(sum(r['cost'] for r in rows))}），"
                          f"不是 {args.tag} 的")
                elif not log:
                    print("  logs/ 下也没有任何 *expe*.log，连日志兜底都用不上"
                          "（重跑时记得 2>&1 | tee logs/<tag>_expe.log）")
                rows = None
                explained = True
        if rows:
            result["methods"][expe_key] = rows
            order.append((expe_key, rows))
            all_i += sum(r["input"] for r in rows)
            all_o += sum(r["output"] for r in rows)
            all_c += sum(r["cost"] for r in rows)
        elif not explained:
            print(f"\n[{title}] 没有可用的 token 数据（既无 tokens/*.jsonl，也无可信日志）")

    if len(order) > 1:
        # 注意：acr / acr_repograph / acr_nograph / acr_repograph_fix 是同一个任务的多个臂，
        # agentless / agentless_repograph / agentless_nograph 亦然。
        # --method all 时这里是把「所有臂」相加，
        # 是「跑完这些臂总共花了多少」，不是某一个方法的单臂成本。
        print(f"\n{'='*60}\n{len(order)} 个方法/臂合计：input={_fmt(all_i)}  output={_fmt(all_o)}  "
              f"total={_fmt(all_i + all_o)}  成本≈{_money(all_c)}")

    if args.json:
        result["total"] = {"input": all_i, "output": all_o,
                           "total": all_i + all_o, "cost": all_c}
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"已写出 {args.json}")


if __name__ == "__main__":
    main()

