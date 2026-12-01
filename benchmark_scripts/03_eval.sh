#!/bin/bash
# =============================================================================
# 03_eval.sh —— 用官方 SWE-bench harness 在 Docker 里给预测打分
#
#   用法： bash scripts/03_eval.sh <tag> <method> [run_id] [并行数]
#   臂名 = runs/<tag>/ 下的目录名。同一方法在不同 LLM 下是不同的臂：
#     LLM=deepseek-flash -> acr / acr_repograph / agentless / expe ...
#     LLM=glm-5.3        -> acr_glm / acr_repograph_glm / agentless_glm / expe_glm ...
#   本脚本按前缀（acr* / agentless* / expe*）判断预测文件位置，不需要改代码就能认新臂。
#
#   方法：
#     acr                  原版 AutoCodeRover
#     acr_repograph        AutoCodeRover + RepoGraph   （pred: predictions_for_swebench.json）
#     acr_nograph          同上但关图，A/B 对照         （pred: predictions_for_swebench.json）
#     acr_repograph_fix    AutoCodeRover 的图检索优化臂 （pred: predictions_for_swebench.json）
#     acr_repograph_fix_v7 v4 + 原生 tool call 检索          （pred: predictions_for_swebench.json）
#     acr_repograph_fix_v8 v7 + 修 super_call 传参（同形态校验）
#     acr_repograph_fix_v10
#                          v9 + 本地判分（pred: predictions_for_swebench.json）。
#                          评这个臂会多做两件事：① 评之前先数 regression_*.json，
#                          确认这一轮真的判过分（否则 v10 与 v9 同义，分数不该记它名下）；
#                          ② 评完打一张「本地判分 vs 官方 resolved」的对账表。
#                          明知没判分还要评（对照实验）时加 ALLOW_UNVALIDATED=1。
#     acr_repograph_fix_v11
#                          v9 + 合法回归闸（pred: predictions_for_swebench.json）。
#                          与 v10 的区别：v10 用 test_patch/F2P/P2P 当判据（oracle 泄漏），
#                          v11 只用**仓库 base commit 自带**的测试文件，测试文件由候选补丁
#                          改动的路径 + 仓库目录约定推导，不读那三个字段。
#                          评这个臂同样多做两件事：① 评前数 regression_*.json（复用 _v10_audit）；
#                          ② 评完打两张表：闸门判决 vs 官方、补丁来源 vs 官方。
#     acr_repograph_fix_v7_textual
#                          v7 的文本对照臂（SEARCH_TOOLCALL=0）（pred: 同上）
#     acr_my_repograph     v9 派生树，关掉复现机制、检索走文本两跳（pred: 同上）
#     acr_my_repograph_toolcall
#                          同一套关闭项 + 原生 tool call（pred: 同上，形态自证 EXPECT=tool）
#     acr_my_repograph_toolcall_nograph
#                          上一臂 + 关掉图工具（pred: 同上）。多一道断言：检索日志里
#                          trace_graph 的调用次数必须为 0，否则这轮不是「无图」条件，
#                          分数不能记在这个臂名下
#     agentless            原版 Agentless              （pred: preds.jsonl）
#     agentless_repograph  Agentless + RepoGraph       （pred: preds.jsonl）
#     agentless_nograph    同上但关图，A/B 对照          （pred: preds.jsonl）
#     agentless_repograph_fix  Agentless-Fix（改了图检索方向的副本），pred: preds.jsonl
#     expe                 ExpeRepair                  （pred: preds.jsonl）
#     gold                 数据集金标，用来验评测链路
#   例子： bash scripts/03_eval.sh demo acr
#          bash scripts/03_eval.sh demo acr demo_acr_2 4
#          bash scripts/03_eval.sh lite300 agentless_repograph
#          bash scripts/03_eval.sh lite300 agentless_nograph
#          bash scripts/03_eval.sh lite300 acr_repograph
#          bash scripts/03_eval.sh lite300 acr_repograph_fix
#          bash scripts/03_eval.sh lite300 acr_repograph_fix_v7
#          bash scripts/03_eval.sh lite300 acr_repograph_fix_v7_textual
#          bash scripts/03_eval.sh lite300 acr_glm
#          bash scripts/03_eval.sh lite300 agentless_glm
#          bash scripts/03_eval.sh lite300 acr_repograph_fix_v9_glm
#          bash scripts/03_eval.sh lite300 acr_repograph_fix_v9_nograph_glm
#
# 带 `_glm` 的 ACR 臂（目前有 acr_repograph_fix_v9_glm）：预测文件位置与 deepseek 版
# 完全一样（predictions_for_swebench.json），走 acr_repograph_fix_v9* 那个分支，
# 所以同样会做「检索形态自证」（EXPECT=tool）。额外多一道
# 「臂名 ↔ preds.model_name_or_path」一致性检查：_glm 臂的 preds 必须写着 glm-5.3，
# 否则说明这批产物是另一个模型跑的、只是被放错了目录。
#
# agentless_repograph / agentless_nograph 各有两份预测，默认读
# runs/<tag>/<method>/preds.jsonl（RepoGraph 的 rerank 口径）；想评「只用第 0 个采样」
# 的那份，加环境变量 AGENTLESS_REPOGRAPH_PREDS=preds.sample0.jsonl
# 不指定时若 preds.jsonl 不存在，会自动回退到 preds.sample0.jsonl 并打印提示。
#
# run_id 决定日志目录 logs/run_evaluation/<run_id>/ 与报告名 <model>.<run_id>.json。
# **同一个 run_id 重跑会复用上次的结果**（harness 会跳过已存在的 report.json），
# 想重新判分请换一个 run_id。
#
# 判分口径：FAIL_TO_PASS 全通过 且 PASS_TO_PASS 无回归 → resolved。
# =============================================================================
set -u

TAG=${1:?用法: bash scripts/03_eval.sh <tag> <method> [run_id] [并行数]}
METHOD=${2:?用法: bash scripts/03_eval.sh <tag> <method> [run_id] [并行数]}
RUN_ID=${3:-${TAG}_${METHOD}}
W=${4:-4}

BASE=${SWEBENCH_BASE:-$HOME/Albert/_albert_final/swebench}
source "$BASE/scripts/env.sh"
RUN=$BASE/runs/$TAG

# -----------------------------------------------------------------------------
# 两个探针，供下面按臂调用。都只读产物、不碰 docker，所以放前面失败得最快。
# -----------------------------------------------------------------------------

# 检索形态：v7 起同一棵 ACR 目录里可能有两种实现，靠产物文件名区分。
# 输出 "tool|text|none 轮次文件数 调用数 失败数 repograph数"
_shape_of() {
  python3 - "$1" <<'PY'
import glob, json, os, sys
arm = sys.argv[1]
tool = glob.glob(os.path.join(arm, "**", "tool_calls_round_*.json"), recursive=True)
text = glob.glob(os.path.join(arm, "**", "agent_proxy_*.json"), recursive=True)
mode = "tool" if tool else ("text" if text else "none")
rounds = len(tool) if mode == "tool" else len(text)
calls = failed = repograph = 0
for f in glob.glob(os.path.join(arm, "**", "tool_call_layers.json"), recursive=True):
    try:
        layers = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    for layer in layers:
        for c in layer:
            calls += 1
            if not c.get("call_ok"):
                failed += 1
            # v9 起工具改名为 trace_graph（v8 及以前是 search_repograph）。
            # 两个名字都算，否则新臂的图检索调用会被统计成 0，看着像「图没被用过」。
            if c.get("func_name") in ("search_repograph", "trace_graph"):
                repograph += 1
print(mode, rounds, calls, failed, repograph)
PY
}

# v10 的判分自检。
#
# v9 与 v10 是同一份检索代码，唯一的实质差别是「补丁生成后有没有被判分」。
# 而这个差别**在补丁内容上看不出来**：判分没跑时，v10 会退化成「每例只生成第一个
# 补丁、全部 accepted」，产物照旧齐全、退出码照旧 0。所以花 docker 时间之前先数一遍
# regression_*.json —— 它是「这一轮真的判过分」的唯一硬证据。
# 想评一轮明知没判分的产物（比如对照实验），用 ALLOW_UNVALIDATED=1 放行。
_v10_audit() {
  python3 - "$1" "${ALLOW_UNVALIDATED:-0}" "${2:-v10}" <<'PY'
import collections, glob, json, os, sys
arm, allow, label = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
dirs = [d for d in glob.glob(os.path.join(arm, "*", "*"))
        if os.path.isdir(d) and "__" in os.path.basename(d)]
if not dirs:
    print(f"[03_eval] {label} 自检: {arm} 下没有实例目录")
    raise SystemExit(3)
judged = sum(1 for d in dirs if glob.glob(os.path.join(d, "output_*", "regression_*.json")))
sel = sum(1 for d in dirs if os.path.exists(os.path.join(d, "selected_patch.json")))
cand = collections.Counter()
reason = collections.Counter()
for d in dirs:
    n = len(glob.glob(os.path.join(d, "output_*", "extracted_patch_*.diff")))
    if n:
        cand[min(n, 3)] += 1
    p = os.path.join(d, "selected_patch.json")
    if os.path.exists(p):
        try:
            reason[json.load(open(p, encoding="utf-8")).get("reason") or "?"] += 1
        except Exception:
            reason["<unreadable>"] += 1
rate = judged / max(1, len(dirs))
print(f"[03_eval] {label} 自检: 实例 {len(dirs)}  有提交 {sel}  判过分的 {judged}（{rate:.0%}）")
print(f"[03_eval] {label} 自检: 候选补丁 " + "  ".join(f"{k}个={v}" for k, v in sorted(cand.items()))
      + " | 选择理由 " + "  ".join(f"{k}={v}" for k, v in reason.most_common()))
if judged == 0:
    print("[03_eval] [error] 这个臂一个 regression_*.json 都没有 —— 跑的时候没有开启本地判分。")
    print("        典型原因: 直接调 RepoGraph/run_repograph_acr.sh 而没经 02_run.sh（ACR_VALIDATION 没置 1）")
    print(f"                  或 ACR_PKG 不是 *{label}*（驱动脚本按包名判断是否加 --enable-validation）")
    print(f"        判分结果按未处理，这一轮的 preds 与 v9 同义，别把分数记在 {label} 名下。")
    raise SystemExit(3 if not allow else 0)
if rate < 0.5:
    print(f"[03_eval] [warn] 只有 {rate:.0%} 的实例判过分，多数候选是「不可判」直接放行的；"
          f"分母不对时先看 info.log 里的 baseline-timeout / env_reliable")
PY
}


# 臂名即目录名，所以这里用前缀匹配而不是逐个列举：
# 同一个方法在不同 LLM 下是不同的臂（acr / acr_glm / agentless / agentless_glm ...），
# 02_run.sh 把 LLM 后缀写进目录名，这里只要认得「目录名 = 臂名」这一个规则。
case "$METHOD" in
  gold)
    # 金标对照：直接用数据集自带的 patch 判分，用来确认「Docker 评测链路是好的」
    PRED=$RUN/gold_preds.jsonl
    python3 - "$RUN/maps/tasks_map.json" "$RUN/maps/tasks.txt" "$PRED" <<'PY'
import json, sys
tasks_map, listf, out = sys.argv[1], sys.argv[2], sys.argv[3]
m = json.load(open(tasks_map, encoding="utf-8"))
ids = [l.strip() for l in open(listf, encoding="utf-8") if l.strip()]
with open(out, "w", encoding="utf-8") as f:
    for i in ids:
        f.write(json.dumps({"instance_id": i, "model_name_or_path": "gold",
                            "model_patch": m[i]["patch"]}, ensure_ascii=False) + "\n")
print(f"[03_eval] gold 预测写到 {out}（{len(ids)} 条）")
PY
    ;;
  acr_repograph_fix_v7*|acr_repograph_fix_v8*|acr_repograph_fix_v9*|acr_repograph_fix_v10*|acr_repograph_fix_v11*|acr_my_repograph*)
    # 匹配 acr_repograph_fix_v7 与 acr_repograph_fix_v7_textual，以及它们的 RUN_SUFFIX
    # 变体（acr_repograph_fix_v7_check 之类）——02_run.sh 的 METHOD 与落盘目录名
    # （ARM）是两回事，带后缀的目录也会走到这里。
    # 预测文件位置与其它 acr* 完全一样，但「检索阶段的形态」必须和臂名说得一致 ——
    # tool call 臂没有 tool_calls_round_*.json，说明跑的时候 SEARCH_TOOLCALL 被拨成了 0；
    # 反过来 textual 臂里出现 tool_calls_round_*.json，说明开关没生效。
    # 两种情况下补丁照样能判分，但结论会被张冠李戴（同名臂、不同实现，事后看日志才发现），
    # 所以在花 docker 时间之前先拦一次。
    PRED=$RUN/$METHOD/predictions_for_swebench.json
    case "$METHOD" in
      *textual*) EXPECT=text ;;
      # acr_my_repograph 这一族按名字里有没有 toolcall 分：带的是原生工具调用臂
      # （acr_my_repograph_toolcall / _nograph / _smoke10），不带的是文本两跳臂
      # （acr_my_repograph 以及 RUN_SUFFIX 追加出来的 _r2 之类）。
      acr_my_repograph*)
        case "$METHOD" in
          *toolcall*) EXPECT=tool ;;
          *)          EXPECT=text ;;
        esac
        ;;
      *)         EXPECT=tool ;;
    esac
    SHAPE=$(_shape_of "$RUN/$METHOD")
    read -r MODE ROUNDS CALLS FAILED REPOGRAPH <<< "${SHAPE:-none 0 0 0 0}"
    echo "[03_eval] $METHOD 检索形态=$MODE 轮次文件=$ROUNDS 工具调用=$CALLS 失败=$FAILED repograph=$REPOGRAPH"
    if [ "$MODE" = "none" ]; then
      echo "[error] $RUN/$METHOD 下没有任何检索产物（tool_calls_round_*.json / agent_proxy_*.json）"
      echo "        这个臂可能只跑了别的阶段，或 02_run.sh 提前失败；先确认目录内容"
      exit 1
    fi
    if [ "$MODE" != "$EXPECT" ]; then
      echo "[error] 臂名与产物形态不一致：$METHOD 预期 $EXPECT，实际 $MODE"
      echo "        tool 形态 = 原生 tool call（SEARCH_TOOLCALL=1，有 tool_calls_round_*.json）"
      echo "        text 形态 = v4 的文本两跳（SEARCH_TOOLCALL=0，有 agent_proxy_*.json）"
      echo "        这个目录是用另一种形态跑出来的，判分结论不能记在 $METHOD 名下。"
      echo "        要评它请把臂名改成对应的那个（*_v7 / *_v7_textual），或重跑。"
      exit 1
    fi
    # v10 / v11 再加一道：判分到底跑没跑（产物上看不出来，只有 regression_*.json 能证明）
    case "$METHOD" in
    *v10*) _v10_audit "$RUN/$METHOD" v10 || exit 1 ;;
    *v11*) _v10_audit "$RUN/$METHOD" v11 || exit 1 ;;
    esac
    # 关图臂再加一道：图工具必须一次都没被调用过。
    #
    # 这一条查的是「已经发生的事实」，补丁本身看不出来：v9 系的允许清单曾经无条件
    # 带着 trace_graph，只置 ACR_REPOGRAPH=0 时模型仍能调通它，产物里与普通检索
    # 同形。真要出现，这轮的分数就不能记在「无图」这个条件下 —— 而它和其他实例
    # 混在同一个 preds 里，只能在这里按臂名拦一道。
    case "$METHOD" in
    *nograph*)
      if [ "${REPOGRAPH:-0}" != "0" ]; then
        echo "[error] $METHOD 声称关图，但检索日志里有 $REPOGRAPH 次 trace_graph 调用"
        echo "        说明这条臂的 ACR_REPOGRAPH 没生效，或源码树的 dispatch 还允许图工具。"
        echo "        先跑 02_run.sh 对该臂的 leak 自检；确认前不要把分数记在「无图」名下。"
        exit 1
      fi
      echo "[03_eval] $METHOD 关图自证: trace_graph 调用 0 次（工具调用 $CALLS 次）"
      ;;
    esac
    ;;
  acr*)
    # acr / acr_repograph / acr_nograph / acr_repograph_fix 及其 _glm 变体：
    # ACR 直接产出 harness 格式的 predictions_for_swebench.json
    PRED=$RUN/$METHOD/predictions_for_swebench.json
    ;;
  agentless*)
    # 两份口径都可能存在；显式指定就严格照指定，不指定则优先 rerank 那份。
    # 每个臂目录各自独立，preds 里的 model 名也不同，
    # 所以报告 <model>.<run_id>.json 不会互相覆盖。
    if [ -n "${AGENTLESS_REPOGRAPH_PREDS:-}" ]; then
      PRED=$RUN/$METHOD/$AGENTLESS_REPOGRAPH_PREDS
    elif [ -s "$RUN/$METHOD/preds.jsonl" ]; then
      PRED=$RUN/$METHOD/preds.jsonl
    elif compgen -G "$RUN/$METHOD/preds.part*.jsonl" >/dev/null; then
      # 分片跑（start_al_glm_shards.sh）时各片写 preds.part<i>.jsonl。
      # 这里自动按 maps/tasks.txt 的顺序合并，省掉手工一步；
      # 合并脚本在实例没跑全时会返回 1，这里只提示、继续用已合并的部分。
      echo "[03_eval] 只有分片预测，先合并 preds.part*.jsonl -> preds.jsonl"
      python3 "$BASE/scripts/al_merge_preds.py" "$TAG" "$METHOD" \
        || echo "[03_eval] 合并报告有缺失（分片还没跑完），按已合并的部分继续"
      PRED=$RUN/$METHOD/preds.jsonl
    else
      PRED=$RUN/$METHOD/preds.sample0.jsonl
      echo "[03_eval] 注意：preds.jsonl 不存在，回退到 preds.sample0.jsonl（只用第 0 个采样）"
    fi
    ;;
  expe*)
    PRED=$RUN/$METHOD/preds.jsonl
    ;;
  *) echo "[error] 未知方法: $METHOD（acr* / agentless* / expe* / gold；LLM=glm-5.3 的臂名带 _glm 后缀）"; exit 2 ;;
esac

[ -s "$PRED" ] || { echo "[error] 预测文件不存在或为空: $PRED（先跑 02_run.sh）"; exit 1; }

# -----------------------------------------------------------------------------
# 臂名里的 LLM ↔ 预测文件里的 model_name_or_path 必须一致。
#
# 这是「数据落错目录」的最后一道拦截。同一个方法在两个 LLM 下是两个目录
# （acr_repograph_fix_v9 / acr_repograph_fix_v9_glm），两边补丁都合法、都能打分，
# 唯一的区别是目录名和 preds 里的 model 字段。一旦某次把 glm 的产物写进了不带
# _glm 的目录（或反过来），分数会被记在错的模型名下，而且**从补丁内容上完全看不
# 出来**——只能靠这个字段。cost.json 里的 input/output_cost_per_token 是同一份证据，
# 05_token_stats.py 也按臂名切价，两边口径因此对齐。
# 缺这个字段的老产物直接放行（老 ACR 没写 model 字段的轮次不该被拦）。
# -----------------------------------------------------------------------------
case "$METHOD" in
  gold) ;;
  *)
    python3 - "$PRED" "$METHOD" <<'PY' || exit 1
import json, sys
predp, method = sys.argv[1], sys.argv[2]
models = set()
try:
    with open(predp, encoding="utf-8") as f:
        txt = f.read().strip()
    rows = json.loads(txt) if txt.startswith("[") else [json.loads(l) for l in txt.splitlines() if l.strip()]
    for r in rows:
        m = r.get("model_name_or_path")
        if m:
            models.add(str(m))
except Exception as e:
    print(f"[03_eval] 读取 preds 失败（跳过模型一致性检查）: {e}")
    raise SystemExit(0)

if not models:
    print("[03_eval] preds 里没有 model_name_or_path，跳过模型一致性检查")
    raise SystemExit(0)

want_glm = "glm" in method.split("_")
have_glm = any("glm" in m.lower() for m in models)
if want_glm != have_glm:
    print(f"[error] 臂名与预测文件不一致：臂 {method} "
          f"（{'应该是' if want_glm else '不该是'} GLM），"
          f"但 preds 里的 model_name_or_path = {sorted(models)}")
    print("        说明这一批产物不是这个臂该有的模型跑的，分数不能记在它名下。")
    print("        查一下 02_run.sh 的 LLM= 与 run_repograph_acr.sh 的 ACR_MODEL，")
    print("        以及 cost.json 里的 input_cost_per_token（GLM=1.4e-6 / DeepSeek=1.5e-7）。")
    raise SystemExit(1)
print(f"[03_eval] 模型一致性 OK: 臂={method} preds.model={sorted(models)}")
PY
    ;;
esac

NPRED=$(python3 - "$PRED" <<'PY'
import json, sys
p = sys.argv[1]
if p.endswith(".json"):
    d = json.load(open(p, encoding="utf-8"))
    print(len(d))
else:
    print(sum(1 for l in open(p, encoding="utf-8") if l.strip()))
PY
)
echo "[03_eval] method=$METHOD tag=$TAG run_id=$RUN_ID preds=$NPRED -> $PRED"
echo "[03_eval] 本地已有的 sweb.eval 镜像数: $(docker images --format '{{.Repository}}' | grep -c '^sweb.eval' || true)"

cd "$BASE" || exit 1
# 这个环境里是 swebench 2.1.7（新接口）。换机器时用 SWEBENCH_EVAL_PYTHON 指定。
PY=${SWEBENCH_EVAL_PYTHON:-$HOME/anaconda3/envs/agentless/bin/python}

$PY -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-bench_Lite \
    --split test \
    --predictions_path "$PRED" \
    --max_workers "$W" \
    --run_id "$RUN_ID" \
    --cache_level env \
    --clean False 2>&1 | tail -40
# --cache_level env + --clean False：复用已构建的 sweb.eval.* 镜像，
# 只删除本次新构建的实例镜像（默认行为，写出来是为了别被改成 --clean True 把 300 个镜像清掉）

REPORT=$(ls -t "$BASE"/*."$RUN_ID".json 2>/dev/null | head -1)
if [ -z "$REPORT" ]; then
  echo "[error] 没找到报告 $BASE/<model>.$RUN_ID.json，看看上面的 harness 输出"
  exit 1
fi

python3 - "$REPORT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print()
print("================ 判分结果 ================")
print(f"报告文件      : {sys.argv[1]}")
print(f"总实例数      : {d.get('total_instances')}（数据集大小）")
print(f"提交评估      : {d.get('submitted_instances')}")
print(f"完成          : {d.get('completed_instances')}")
print(f"resolved      : {d.get('resolved_instances')}")
print(f"unresolved    : {d.get('unresolved_instances')}")
print(f"空补丁        : {d.get('empty_patch_instances')}")
print(f"error         : {d.get('error_instances')}")
print(f"未停止容器    : {d.get('unstopped_containers')}")
if d.get("resolved_ids"):
    print("resolved 列表 : " + ", ".join(d["resolved_ids"]))
if d.get("error_ids"):
    print("error 列表    : " + ", ".join(d["error_ids"]))
sub = d.get("submitted_instances") or 0
res = d.get("resolved_instances") or 0
if sub:
    print(f"resolved 率    : {res}/{sub} = {100.0 * res / sub:.1f}%")
PY

# -----------------------------------------------------------------------------
# v10：本地判分 vs 官方结果的逐例对账
#
# v10 的本地判分只决定「提交哪个候选 / 要不要重写」，最终成绩一律以 harness 为准。
# 但两边的偏差必须能一眼看到，因为两种偏差都在烧钱：
#   误判 resolved（本地说修好了、官方说没有）→ agent 提前收工，直接损失一例；
#   误杀        （本地说没修好、官方说过了）→ 白重写两轮，还多花 token。
# 2026-11-05 全量 300 例实测：250 个可判实例里误判 1（0.4%）、误杀 3（1.2%），
# 也就是说「它否掉的补丁，官方基本都确认不合格」——这是 v10 增益能兑现的前提。
# 每次评完自动打这张表，不用再另开脚本对账。
# -----------------------------------------------------------------------------
case "$METHOD" in
*v10*)
  python3 - "$RUN/$METHOD" "$REPORT" <<'PY'
import glob, json, os, sys

arm, reportp = sys.argv[1], sys.argv[2]
rep = json.load(open(reportp, encoding="utf-8"))
resolved = set(rep.get("resolved_ids") or [])
if not resolved:
    print("\n[v10 对账] 报告里没有 resolved_ids，跳过")
    raise SystemExit

# 判分「主动放弃」的这些 reason 也写 resolved=false，但语义是「不可判」。
# 不单独识别的话它们会全部落进「本地 rejected」，把误杀数从 3 虚增到 24
# （全量 300 例里这类 49 例：baseline-unparsable 19 / inconclusive 18 / unparsable-log 7 /
#  baseline-timeout 5）。这是这张表最容易出错的地方。
UNJUDGED = {
    "inconclusive", "unparsable-log", "timeout", "baseline-timeout", "baseline-error",
    "baseline-unparsable", "repo-disabled-after-timeouts", "validation-unavailable",
    "test-patch-unapplicable",
}

# 同一实例重跑过就会有多份目录：优先取含 selected_patch.json 的那份
best = {}
for d in glob.glob(os.path.join(arm, "*", "*")):
    if not os.path.isdir(d) or "__" not in os.path.basename(d):
        continue
    iid = os.path.basename(d).split("_2026-")[0]
    has = os.path.exists(os.path.join(d, "selected_patch.json"))
    if iid not in best or (has and not best[iid][1]):
        best[iid] = (d, has)

rows = []          # (iid, 本地判决, 官方是否 resolved)
for iid, (d, has) in sorted(best.items()):
    if not has:
        rows.append((iid, "no-patch", iid in resolved))
        continue
    try:
        sel = json.load(open(os.path.join(d, "selected_patch.json"), encoding="utf-8"))
    except Exception:
        rows.append((iid, "no-evidence", iid in resolved))
        continue
    rel = sel.get("selected_patch") or ""
    # selected_patch 形如 output_0/extracted_patch_0.diff，判分记录是同目录的 regression_0.json
    reg = os.path.join(d, os.path.dirname(rel),
                       os.path.basename(rel).replace("extracted_patch_", "regression_")
                       .rsplit(".diff", 1)[0] + ".json")
    try:
        det = json.load(open(reg, encoding="utf-8"))
    except Exception:
        rows.append((iid, "no-evidence", iid in resolved))
        continue
    if "resolved" not in det:
        verdict = "unjudged"
    elif str(det.get("reason") or "") in UNJUDGED or str(det.get("reason") or "").startswith("baseline"):
        # 超时 / 环境跑不动 / 日志解析不出：判分主动放行，不是它的结论
        verdict = "unjudged"
    elif det.get("resolved"):
        verdict = "resolved"
    elif det.get("no_additional_failure"):
        verdict = "unresolved"      # 没修好，但也没打挂既有测试
    else:
        verdict = "regression"      # 打挂了 PASS_TO_PASS
    rows.append((iid, verdict, iid in resolved))

judged = [r for r in rows if r[1] in ("resolved", "unresolved", "regression")]
tp = [r[0] for r in judged if r[1] == "resolved" and r[2]]
fp = [r[0] for r in judged if r[1] == "resolved" and not r[2]]
fn = [r[0] for r in judged if r[1] != "resolved" and r[2]]
tn = [r[0] for r in judged if r[1] != "resolved" and not r[2]]

print("\n================ v10 本地判分 vs 官方 ================")
print(f"{'':16s}{'官方 resolved':>14s}{'官方 unresolved':>17s}")
print(f"{'本地 accepted':16s}{len(tp):>14d}{len(fp):>17d}")
print(f"{'本地 rejected':16s}{len(fn):>14d}{len(tn):>17d}")
n = len(judged)
if n:
    print(f"可判实例 {n} 例：一致 {(len(tp) + len(tn)) / n:.1%}"
          f"（误判 resolved {len(fp)}，误杀 {len(fn)}）")
print("未纳入对账：" +
      "  ".join(f"{k}={sum(1 for r in rows if r[1] == k)}"
               for k in ("unjudged", "no-evidence", "no-patch")))
if fp:
    print("  误判 resolved（本地过、官方不过，最贵）: " + ", ".join(fp[:10]))
if fn:
    print("  误杀（本地否、官方过）: " + ", ".join(fn[:10]))
PY
  ;;
*v11*)
# -----------------------------------------------------------------------------
# v11 的对账和 v10 不是同一张表，因为两边的判据回答的不是同一个问题：
#   v10 问「这个补丁修好 bug 了吗」——它的答案直接等于官方口径（所以能算误判/误杀）；
#   v11 问「这个补丁打挂别的测试了吗」——这是一个**筛选**信号，不是判决信号。
# 所以 v11 要看的是「闸门这一刀切下去，官方 resolved 的比例有什么差别」：
#   clean 组和 broken 组的 resolved 率如果接近，说明闸门与正确性无关，白开；
#   如果 clean 组明显更高，说明「不打挂别人」确实是个有用的代理指标。
# 同时按补丁来源拆一次，用来回答「增益到底来自重写还是来自选择」。
# -----------------------------------------------------------------------------
  python3 - "$RUN/$METHOD" "$REPORT" <<'PY'
import collections, glob, json, os, sys

arm, reportp = sys.argv[1], sys.argv[2]
rep = json.load(open(reportp, encoding="utf-8"))
resolved = set(rep.get("resolved_ids") or [])
if not resolved:
    print("\n[v11 对账] 报告里没有 resolved_ids，跳过")
    raise SystemExit

# 同一实例重跑过就会有多份目录：优先取含 selected_patch.json 的那份
best = {}
for d in glob.glob(os.path.join(arm, "*", "*")):
    if not os.path.isdir(d) or "__" not in os.path.basename(d):
        continue
    iid = os.path.basename(d).split("_2026-")[0]
    has = os.path.exists(os.path.join(d, "selected_patch.json"))
    if iid not in best or (has and not best[iid][1]):
        best[iid] = (d, has)

rows = []      # (iid, 闸门判决, 选择理由, 有verdict, 官方resolved)
for iid, (d, has) in sorted(best.items()):
    if not has:
        rows.append((iid, "no-patch", "no-patch", False, iid in resolved))
        continue
    try:
        sel = json.load(open(os.path.join(d, "selected_patch.json"), encoding="utf-8"))
    except Exception:
        rows.append((iid, "unmeasured", "unreadable", False, iid in resolved))
        continue
    rel = sel.get("selected_patch") or ""
    vdir = os.path.join(d, os.path.dirname(rel))
    reg = os.path.join(vdir, os.path.basename(rel)
                       .replace("extracted_patch_", "regression_")
                       .rsplit(".diff", 1)[0] + ".json")
    try:
        det = json.load(open(reg, encoding="utf-8"))
    except Exception:
        det = None
    if det is None:
        gate = "unmeasured"
    elif det.get("reason"):
        gate = "unmeasured"          # baseline-unavailable / collected-nothing 等放行
    elif det.get("no_additional_failure"):
        gate = "clean"
    else:
        gate = "broken"
    hasv = bool(glob.glob(os.path.join(d, "output_*", "reproducer_judge.json")))
    rows.append((iid, gate, sel.get("reason") or "?", hasv, iid in resolved))

def table(title, keyf, universe):
    print(f"\n{title}")
    print(f"{'':34s}{'resolved':>10s}{'unresolved':>12s}{'rate':>8s}")
    for k in universe:
        sub = [r for r in rows if keyf(r) == k]
        if not sub:
            continue
        ok = sum(1 for r in sub if r[4])
        print(f"{k:34s}{ok:>10d}{len(sub) - ok:>12d}{ok / len(sub):>8.0%}")

print("\n================ v11 回归闸 vs 官方 ================")
table("按提交补丁的闸门判决：", lambda r: r[1],
      ["clean", "broken", "unmeasured", "no-patch"])
order = [k for k, _ in collections.Counter(r[2] for r in rows).most_common()]
table("按补丁来源（selected_patch.reason）：", lambda r: r[2], order)

n = len(rows)
ok = sum(1 for r in rows if r[4])
print(f"\n合计 {ok}/{n} = {ok / max(1, n):.1%}")
a = [r for r in rows if r[3]]
b = [r for r in rows if not r[3]]
for label, sub in (("有 reproducer 判决", a), ("无 reproducer（走重写分支）", b)):
    if sub:
        k = sum(1 for r in sub if r[4])
        print(f"  {label:26s} {k}/{len(sub)} = {k / len(sub):.1%}")
PY
  ;;
esac

