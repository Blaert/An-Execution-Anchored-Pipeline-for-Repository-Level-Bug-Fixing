#!/bin/bash
# =============================================================================
# 02_run.sh —— 在 SWE-bench Lite 子集上跑一个方法（LLM 可选 deepseek-flash / glm-5.3）
#
#   用法： bash scripts/02_run.sh <method> <tag> [并行数]
#   方法：
#     acr                   原版 AutoCodeRover
#     acr_repograph         AutoCodeRover + RepoGraph（提示词里多一个 search_repograph）
#     acr_nograph           同上但关掉图，用于 A/B 对照
#     acr_repograph_fix     同上但换用 RepoGraph 检索的优化实现（ACR_PKG=auto-code-rover_fix）
#     acr_repograph_fix_v4  同上，加「reproducer 当裁判」的补丁修复回路（ACR_REPRODUCER_JUDGE=1）
#     acr_repograph_fix_v5  v4 的一份副本，判据逻辑一行未改，只在判决通过后加
#                            「既有测试护栏」（ACR_P2P_GUARD=1）：补丁若打挂
#                            PASS_TO_PASS 就不接受，转重写或回退首个补丁。
#     acr_repograph_fix_v6  v5 的一份副本，护栏改两处（严格判决 + 最终提交点复查）。
#     acr_repograph_fix_v10 v9 的一份副本，加「补丁本地精确评测」：
#                            应用数据集的 test_patch 后按 FAIL_TO_PASS / PASS_TO_PASS
#                            判分（与 harness 同一套 parser），不合格就把失败清单喂回
#                            重写，最多 3 个候选。开关 ACR_VALIDATION=1 会转成
#                            --enable-validation，并自动带上 local_eval / local_regression。
#                            **不设这个臂就没有任何本地判分**（v9 就是这个状态：补丁
#                            从不被验证，打挂 P2P 也照样提交）。要关掉判分做消融，
#                            显式 ACR_VALIDATION=0 bash scripts/02_run.sh ...
#     acr_repograph_fix_v10_textual
#                            v10 的文本对照臂（SEARCH_TOOLCALL=0），判分完全同参
#     acr_repograph_fix_v7  v4 的一份副本，只把检索阶段从「模型选动作 + proxy 转
#                            JSON 并校验」换成原生 tool call（tools=[...] + tool_choice）。
#                            判据逻辑与 v4 逐字节相同，所以两臂只差检索接口这一个变量。
#                            开关 SEARCH_TOOLCALL（v7 里默认 1）：1=原生 tool call，
#                            0=退回 v4 的文本两跳。要跑文本对照请用下面的 *_textual 臂，
#                            别直接在同名目录上把开关拨到 0（两种形态的产物无法事后区分）。
#     acr_repograph_fix_v7_textual
#                            v7 的对照臂：同一份源码、SEARCH_TOOLCALL=0，跑 v4 那条
#                            文本路径。单独一个臂名=单独一个目录，不会和 tool call 臂混。
#     acr_my_repograph      v9 的一份派生副本，源码里关掉复现机制，检索走文本两跳
#     acr_my_repograph_toolcall
#                           同一套关闭项，检索换成原生 tool call（与上一臂只差这一个变量）
#     acr_my_repograph_toolcall_nograph
#                           上一臂 + **关掉图工具**（ACR_REPOGRAPH=0）。工具列表里没有
#                            trace_graph，dispatch 也不接受这个名字（那棵树是专门为此
#                            复制的一份，见其 NOGRAPH_ABLATION.md）。三臂合起来回答
#                            「接口」与「图工具」各自贡献多少。
#     agentless             原版 Agentless（8 阶段，含 embedding retrieve）
#     agentless_repograph   Agentless + RepoGraph（图检索替代 retrieve，5 阶段）
#     agentless_nograph     同上但关掉图，用于 A/B 对照（5 阶段，无 retrieve 也无图）
#     agentless_repograph_fix  Agentless 的图检索优化实现（AGENTLESS_PKG=agentless_fix）
#     expe                  ExpeRepair。第三个参数 W 现在是**真并行**：把实例轮转切成
#                           W 份，W 条 reproduce→localize→generate 流水线同时跑，
#                           validation 也按同一份切片并行；W 缺省 1 = 旧的串行行为。
#                           唯一被共享的经验库文件已改为原子写，多 worker 不会读到半截。
#                           时段闸门（默认开）：周一到周五 14:00–18:00 一律暂停，
#                           其余时间（含周末全天）继续跑。检查点在阶段边界，到点
#                           不再开下一段，手上的 stage 跑完为止，不丢进度。
#                             GATE=0                    关掉闸门（旧行为）
#                             GATE_PAUSE="1-5:14-18"    改暂停区间（天:起-止，整点）
#                             GATE_CHECK=task           改成只在每个实例前检查
#                           例：GATE=0 bash scripts/02_run.sh expe lite300 8
#   LLM（环境变量，默认 deepseek-flash）：
#     LLM=deepseek-flash   思考关闭；产物落在 runs/<tag>/<method>，源码树 RepoGraph/<pkg>
#     LLM=glm-5.3          思考开启、强度 low；产物落在 runs/<tag>/<method>_glm，
#                          源码树换成 RepoGraph/<pkg>_glm（模型层那份独立副本）
#   哪些 method 能跑 GLM：能跑，前提是存在对应的 `_glm` 源码树。目前有
#     acr_repograph_fix_v9         -> RepoGraph/auto-code-rover_fix_v9_glm
#     acr_repograph_fix_v9_nograph -> RepoGraph/auto-code-rover_fix_v9_nograph_glm
#     acr / agentless* / expe  -> 各自接好的 GLM 分支或 _glm 目录
#     acr_repograph / acr_nograph  -> 没有 _glm 副本，直接拒绝（见「GLM 臂的源码树分流」）
#   例子： bash scripts/02_run.sh acr demo            # demo 标签，单进程
#          LLM=glm-5.3 bash scripts/02_run.sh acr lite300 8
#          LLM=glm-5.3 bash scripts/02_run.sh agentless lite300
#          LLM=glm-5.3 ONLY="django__django-11630" bash scripts/02_run.sh expe lite300
#          LLM=glm-5.3 bash scripts/02_run.sh acr_repograph_fix_v9 lite300 8
#                          # -> runs/lite300/acr_repograph_fix_v9_glm
#                          #    用 RepoGraph/auto-code-rover_fix_v9_glm 跑
#          bash scripts/02_run.sh acr demo 2          # 2 个实例并行
#          bash scripts/02_run.sh agentless demo
#          bash scripts/02_run.sh acr_repograph lite300 2
#          bash scripts/02_run.sh acr_repograph_fix lite300 8
#          bash scripts/02_run.sh acr_repograph_fix_v3 lite300 8   # 旧轮次截断臂
#          bash scripts/02_run.sh acr_repograph_fix_v4 lite300 8   # reproducer 当裁判臂
#          bash scripts/02_run.sh acr_repograph_fix_v7 lite300 8   # 原生 tool call 检索
#          ONLY="psf__requests-2317" bash scripts/02_run.sh acr_repograph_fix_v7 demo 1
#          bash scripts/02_run.sh acr_repograph_fix_v7_textual lite300 8   # 对照臂（文本两跳）
#          bash scripts/02_run.sh acr_repograph_fix_v8 lite300 8   # v7 + 修 super_call 传参
#          bash scripts/02_run.sh acr_repograph_fix_v9 lite300 8   # v8 + 工具名/方法名全量改名
#          bash scripts/02_run.sh acr_repograph_fix_v13 lite300 8  # v9 + 3 候选 + LLM 盲选
#          ACR_CANDIDATES=1 bash scripts/02_run.sh acr_repograph_fix_v13 lite300 8  # 候选池消融（退化为 v9）
#          bash scripts/02_run.sh acr_repograph_fix_v10 lite300 8  # v9 + 本地判分 + 重写回路
#          ACR_VALIDATION=0 bash scripts/02_run.sh acr_repograph_fix_v10 lite300 8  # 关判分消融
#          bash scripts/02_run.sh acr_my_repograph_toolcall_nograph lite300 8  # 工具调用 + 无图工具
#          bash scripts/02_run.sh agentless_repograph lite300
#          bash scripts/02_run.sh agentless_nograph lite300
#          ONLY="django__django-10924" bash scripts/02_run.sh expe demo
#          LLM=glm-5.3 bash scripts/02_run.sh expe lite300 8   # 8 条流水线并行（两臂可同时起）
#          GATE=0 bash scripts/02_run.sh expe lite300 8        # 关掉时段闸门（不按 14-18 点暂停）
#          GATE_PAUSE="1-5:14-18;6-7:0-10" bash scripts/02_run.sh expe lite300 8
#
#   所有 *_repograph/*_nograph 分支本身不含实现：它们转发到 RepoGraph/ 下的驱动脚本
#   （run_repograph_acr.sh / run_agentless_lite300.sh），保证「跑批只有一份逻辑」。
#   *nograph 就是把开关置 0（ACR_REPOGRAPH / AGENTLESS_REPOGRAPH），代码路径相同。
#   *_repograph_fix 走同一个驱动、只换实现包：
#     ACR       -> ACR_PKG=auto-code-rover_fix  （RepoGraph/auto-code-rover_fix）
#     Agentless -> AGENTLESS_PKG=agentless_fix  （RepoGraph/agentless_fix）
#   两棵 ACR 树共用 RepoGraph/index/（DEFAULT_INDEX_DIR 是绝对路径），换包不用重建索引。
#   agentless_* 额外认 LOC_JOBS / SHARDS / SAMPLES / AGENTLESS_PYTHON。
#
# 前置：先跑过 01_make_maps.py --tag <tag>，会读 runs/<tag>/maps/ 下的 map。
# 产物：runs/<tag>/<method>/            各阶段中间产物
#       runs/<tag>/<method>/preds.jsonl 统一的 {instance_id, model_name_or_path, model_patch}
#       ACR 另有 predictions_for_swebench.json（harness 直接吃它）
#
# 分片跑同一个臂（Agentless 串行很慢时用）：实例目录按片互不相交，只有 preds.jsonl
# 会互相覆盖，所以用 PREDS_OUT 把各片的预测分开放，最后再合并：
#   ONLY="$(sed -n '1,100p' maps/tasks.txt | tr '\n' ' ')" \
#   PREDS_OUT=runs/<tag>/<arm>/preds.part0.jsonl bash scripts/02_run.sh agentless <tag>
#   ...
#   cat preds.part*.jsonl > preds.jsonl   # 顺序按 maps/tasks.txt 重排后再交给 03
# # 下一步： bash scripts/03_eval.sh <tag> <method>
# =============================================================================
set -u

# 方法清单只维护这一处：参数校验、两处 case 分支、最后的报错提示都引它。
# 加一个臂时改这里 + 加一个 case 分支，不会再出现「某个分支认、用法提示不认」。
KNOWN="acr|acr_repograph|acr_nograph|acr_repograph_fix|acr_repograph_fix_v3|acr_repograph_fix_v4|acr_repograph_fix_v5|acr_repograph_fix_v6|acr_repograph_fix_v7|acr_repograph_fix_v7_textual|acr_repograph_fix_v8|acr_repograph_fix_v8_textual|acr_repograph_fix_v9|acr_repograph_fix_v9_textual|acr_repograph_fix_v9_nograph|acr_repograph_fix_v10|acr_repograph_fix_v10_textual|acr_repograph_fix_v11|acr_repograph_fix_v11_textual|acr_repograph_fix_v12|acr_repograph_fix_v12_textual|acr_repograph_fix_v13|acr_repograph_fix_v13_textual|agentless|agentless_repograph|agentless_nograph|agentless_repograph_fix|expe|acr_my_repograph|acr_my_repograph_toolcall|acr_my_repograph_toolcall_nograph"
USAGE="用法: bash scripts/02_run.sh <$KNOWN> <tag> [并行数]"

METHOD=${1:?$USAGE}
TAG=${2:?$USAGE}
W=${3:-1}
# 有没有显式给并行数。agentless_repograph / agentless_nograph 的默认并发是 16
# （单进程跑 300 例太慢），只有用户明确指定时才沿用 W，否则「不传」会被当成 1 而变得极慢。
W_GIVEN=${3:-}

# -----------------------------------------------------------------------------
# 路径根。历史脚本把整套目录写死成 $HOME/Albert/_albert_final；换一台机器
# （比如拷到本地 / 换个账号）跑时，只要改这两个变量，不用逐处 sed：
#     ACR_ROOT=/data/xxx  SWEBENCH_BASE=/data/xxx/swebench  bash scripts/02_run.sh ...
# 不设时与原来逐字节等价。
ROOT=${ACR_ROOT:-$HOME/Albert/_albert_final}
BASE=${SWEBENCH_BASE:-$ROOT/swebench}
source "$BASE/scripts/env.sh"

# -----------------------------------------------------------------------------
# conda 必须在 PATH 里。
# ACR 跑复现器 / 回归测试用的是 `conda run -n <env> python ...` 这条字面命令
# （app/utils.py::run_script_in_conda），只 export CONDA_EXE 是不管用的。
# 交互式 shell 有 conda init 所以平时不会发现；但 `ssh host 'bash scripts/...'`
# 这种非交互执行不加载 .bashrc，PATH 里没有 conda，表现为
#   Task xxx failed with exception: [Errno 2] No such file or directory: 'conda'
# 而且整题直接算失败（连补丁都不会生成）。这里显式兜底，幂等。
case ":$PATH:" in
  *":$HOME/anaconda3/bin:"*) ;;
  *) export PATH="$HOME/anaconda3/bin:$PATH" ;;
esac

# -----------------------------------------------------------------------------
# 选 LLM：LLM=deepseek-flash（默认）或 LLM=glm-5.3
#
# 两个模型的请求形态是相反的，所以这里不只是改个名字：
#   deepseek-flash  思考**关闭**（thinking={"type":"disabled"}），便宜、快
#   glm-5.3         思考**强制开启**，强度用 reasoning_effort 调到 low
#                   （GLM-5.3 不支持关闭思考，传 disabled 会直接请求失败）
# 另外思考 token 计入 completion_tokens 且占用 max_tokens，所以 GLM 侧的
# max_tokens 默认抬到 16384（DeepSeek 侧仍是 8192）。
#
# 产物目录按 LLM 分开，避免两套数据互相覆盖：
#   LLM=deepseek-flash → runs/<tag>/<method>          （保持原有目录，历史数据不动）
#   LLM=glm-5.3        → runs/<tag>/<method>_glm
# 03_eval.sh / 05_token_stats.py 直接吃带 _glm 后缀的臂名，不需要再传 LLM。
# -----------------------------------------------------------------------------
LLM=${LLM:-deepseek-flash}
case "$LLM" in
  deepseek-flash|deepseek)
    LLM=deepseek-flash
    MODEL=deepseek-flash          # 传给各项目 --model 的名字
    BACKEND=deepseek              # Agentless 的 --backend
    ARM_SUFFIX=""                 # 目录后缀（保持向后兼容）
    PKG_GLM=""                    # 源码树后缀（见下）
    ;;
  glm-5.3|glm)
    LLM=glm-5.3
    MODEL=glm-5.3
    BACKEND=glm
    ARM_SUFFIX="_glm"
    PKG_GLM="_glm"
    ;;
  *)
    echo "[error] 未知 LLM: $LLM（可选 deepseek-flash / glm-5.3）"
    exit 2
    ;;
esac
# PKG_GLM 是**源码树**后缀，与 ARM_SUFFIX（产物目录后缀）是两回事：
# 产物目录必须分开（否则两套数据互相覆盖），源码树也必须分开，因为 GLM 支持是在
# 模型层加的（app/model/glm.py + register.py 注册 glm-5.3），deepseek 版那棵树里
# 根本没有 glm-5.3 这个模型。所以 glm 臂必须指向 `auto-code-rover_*_glm` 这一份
# 独立副本：RepoGraph/auto-code-rover_fix_v9_glm 与 ..._fix_v9 除这两个文件外
# 逐字节相同，两臂的差异就只有模型层，可以直接并排比较。
# 对还没有 _glm 副本的版本，PKG_GLM 会让下面的目录自检直接失败（而不是拿
# deepseek 的树跑 glm 数据），见「GLM 源码树自检」。
#
# ARM 是「臂名」：真正落盘的目录名，也是 03_eval.sh / 05 要用的名字。
# 例如 METHOD=acr + LLM=glm-5.3 → ARM=acr_glm
# RUN_SUFFIX：可选臂名后缀，用来「同一方法再跑一版」而不动已完成的目录。
# 例： RUN_SUFFIX=_v2 bash scripts/02_run.sh acr_repograph_fix lite300 8
#      -> 落到 runs/lite300/acr_repograph_fix_v2，原 acr_repograph_fix 一个字节不动。
# 不设时为空串，行为与加这个变量之前完全一致。03_eval.sh 按前缀认臂（acr*），_v2 天然支持。
RUN_SUFFIX=${RUN_SUFFIX:-}
ARM="${METHOD}${ARM_SUFFIX}${RUN_SUFFIX}"

RUN=$BASE/runs/$TAG
MAPS=$RUN/maps
SETUP=$MAPS/setup_map.json
TASKS=$MAPS/tasks_map.json
LIST=$MAPS/tasks.txt
OUT=$RUN/$ARM

for f in "$SETUP" "$TASKS" "$LIST"; do
  [ -s "$f" ] || { echo "[error] 缺少 $f，先跑 python3 scripts/01_make_maps.py --tag $TAG ..."; exit 1; }
done

# 只跑其中几个实例（空格分隔），例如 ONLY="django__django-10924"
# 文件名带 $$：多个 02_run.sh 同时起（比如分片跑、或两个模型并行）时，
# 共用 _only.txt 会互相覆盖，导致某一片读到别人的实例列表（漏跑/重跑，事后极难发现）。
if [ -n "${ONLY:-}" ]; then
  LIST=$MAPS/_only.$$.txt
  printf '%s\n' $ONLY > "$LIST"
fi
INSTANCES=$(cat "$LIST")
[ -n "$INSTANCES" ] || { echo "[error] 实例列表为空"; exit 1; }

mkdir -p "$OUT"
echo "[02_run] method=$METHOD tag=$TAG instances=$(echo $INSTANCES | wc -w) out=$OUT"
echo "[02_run] llm=$LLM model=$MODEL backend=$BACKEND arm=$ARM"

# -----------------------------------------------------------------------------
# GLM 臂的源码树分流。
#
# RepoGraph 下的 ACR 源码树是**独立副本**，GLM 支持是逐棵树加的（模型层
# app/model/glm.py + register.py）。所以 LLM=glm-5.3 时必须换成 `_glm` 那棵树，
# 否则只有两种结局：① 树里没有 glm-5.3 这个模型，ACR 启动即报 unknown model；
# ② 更糟——驱动脚本把模型名写成 deepseek-flash，数据落进 *_glm 目录、内容其实是
# DeepSeek 跑的，事后几乎查不出来。所以这里不猜，直接按树的存在性做判断：
#   acr_repograph / acr_nograph   -> 只有 auto-code-rover 一棵树，没有 _glm 副本，拒绝
#   acr_repograph_fix* / my_*     -> 由下面各分支拼出 auto-code-rover_*_glm，缺目录即失败
# （Agentless 的 _glm 变体早就接好了：RepoGraph/agentless*/api_requests.py 有 glm 分支。）
case "$METHOD" in
  acr_repograph|acr_nograph)
    if [ -n "$ARM_SUFFIX" ]; then
      echo "[error] $METHOD 用的是 RepoGraph/auto-code-rover（原臂），没有 _glm 副本，跑不了 glm。"
      echo "        已有 GLM 支持的树：RepoGraph/auto-code-rover_fix_v9_glm（见 ls -d RepoGraph/*_glm）。"
      echo "        要用它请跑 acr_repograph_fix_v9；或先给 auto-code-rover 派生一份 auto-code-rover_glm。"
      exit 2
    fi
    ;;
esac

# -----------------------------------------------------------------------------
case "$METHOD" in
# -----------------------------------------------------------------------------
acr)
  cd "$ROOT/auto-code-rover" || exit 1
  export PYTHONPATH=.
  export ACR_SELECTOR_MODEL=$MODEL
  PY=$ROOT/.venv_acr/bin/python
  # 注意：ACR 的 --task-list-file 走的是 tasks_map 里的键，map 已按 tag 生成
  $PY -u app/main.py swe-bench \
      --model "$MODEL" --model-temperature 0.0 \
      --setup-map "$SETUP" --tasks-map "$TASKS" \
      --output-dir "$OUT" \
      --task-list-file "$LIST" \
      --num-processes "$W"
  rc=$?
  echo "[02_run] acr exit=$rc"
  echo "[02_run] 预测文件:"
  ls -l "$OUT/predictions_for_swebench.json" 2>/dev/null || echo "  (没生成，检查上面的日志)"
  echo "[02_run] 下一步: bash scripts/03_eval.sh $TAG $ARM"
  ;;

# -----------------------------------------------------------------------------
acr_repograph|acr_nograph|acr_repograph_fix|acr_repograph_fix_v*|acr_my_repograph|acr_my_repograph_toolcall|acr_my_repograph_toolcall_nograph)
  # RepoGraph × AutoCodeRover。实现只有一份，在 RepoGraph/run_repograph_acr.sh：
  # 它先按实例预建图索引（build_repograph_index.py，已建过会跳过），再起 ACR；
  # 图检索挂在 SearchBackend 上：文本路径由 SELECT_PROMPT 里的 search_repograph 触发，
  # tool call 路径（v7）由 tools=[...] 里的 search_repograph 触发。
  # acr_nograph 走同一份代码、只把 ACR_REPOGRAPH 置 0：提示词里不再出现
  # search_repograph，方法仍挂在类上（模型幻觉调用也不会崩），是干净的 A/B 对照。
  if [ "$METHOD" = "acr_nograph" ]; then
    export ACR_REPOGRAPH=${ACR_REPOGRAPH:-0}
  fi
  if [ "$METHOD" = "acr_repograph_fix" ]; then
    # 走 RepoGraph/auto-code-rover_fix：原臂的一份副本，只改图检索那一层
    # （补 callee 出边 / 过滤测试邻居 / 邻近度排序 / 分段预算 / 未命中给近似名）。
    # 原臂 auto-code-rover 一行未动，两条臂可以并排跑、并排评测。
    # 包名拼错或多删一层目录时这里直接失败，而不是静默地跑成原臂。
    export ACR_PKG="auto-code-rover_fix${PKG_GLM}"
    [ -d "$ROOT/RepoGraph/$ACR_PKG/app" ] \
      || { echo "[error] 找不到 RepoGraph/$ACR_PKG/app，检查目录是否被删/改名";
           [ -n "$PKG_GLM" ] && echo "        （LLM=glm-5.3 需要 _glm 副本；$METHOD 这一版可能还没派生）";
           exit 1; }
    # 方法名即语义：这个臂必须开图。外层若残留 ACR_REPOGRAPH=0（比如同一个 shell
    # 刚跑过 acr_nograph），数据会静默落进 fix 目录却跟 nograph 一样 —— 事后极难发现。
    if [ "${ACR_REPOGRAPH:-1}" = "0" ]; then
      echo "[02_run] 注意: ACR_REPOGRAPH=0 与 acr_repograph_fix 冲突，按方法名强制开图"
    fi
    export ACR_REPOGRAPH=1
  fi
  if [ "$METHOD" = "acr_repograph_fix_v3" ]; then
    # 走 RepoGraph/auto-code-rover_fix_v3：auto-code-rover_fix 的一份副本，
    # 只加「旧轮次工具结果截断」（app/history_prune.py + MessageThread.to_msg）。
    # 检索阶段每轮把完整会话重发，第 N 轮输入 ≈ 前 N-1 轮结果之和；实测这部分
    # 占全程输入 token 的 79%，占全部 token 的比例更高。截断只作用于「发给模型的
    # 消息列表」，search_round_*.json 落盘仍是完整原文，产物可与 fix 臂直接对照。
    export ACR_PKG="auto-code-rover_fix_v3${PKG_GLM}"
    [ -d "$ROOT/RepoGraph/$ACR_PKG/app" ] \
      || { echo "[error] 找不到 RepoGraph/$ACR_PKG/app，检查目录是否被删/改名";
           [ -n "$PKG_GLM" ] && echo "        （LLM=glm-5.3 需要 _glm 副本；$METHOD 这一版可能还没派生）";
           exit 1; }
    export ACR_REPOGRAPH=1
    # 截断参数：最近 2 轮完整，更早的每个结果块保留首尾 300 字符。
    # 关闭（ACR_PRUNE_HISTORY=0）时 v3 与 fix 的行为逐字节相同，可当开关自检。
    export ACR_PRUNE_HISTORY=${ACR_PRUNE_HISTORY:-1}
    export ACR_PRUNE_KEEP_ROUNDS=${ACR_PRUNE_KEEP_ROUNDS:-2}
    export ACR_PRUNE_HEAD=${ACR_PRUNE_HEAD:-300}
    export ACR_PRUNE_TAIL=${ACR_PRUNE_TAIL:-300}
    echo "[02_run] v3 history prune: on keep=$ACR_PRUNE_KEEP_ROUNDS head=$ACR_PRUNE_HEAD tail=$ACR_PRUNE_TAIL"
  fi
  if [ "$METHOD" = "acr_repograph_fix_v4" ]; then
    # 走 RepoGraph/auto-code-rover_fix_v4：auto-code-rover_fix 的一份副本，
    # 只加「reproducer 当裁判」的修复回路（app/api/reproducer_judge.py +
    # app/inference.py 里的两处接线）。**不带** v3 的旧轮次截断，保持单一变量：
    # 与 acr_repograph_fix 的差异只有「补丁生成后有/没有执行判据」。
    export ACR_PKG="auto-code-rover_fix_v4${PKG_GLM}"
    [ -d "$ROOT/RepoGraph/$ACR_PKG/app" ] \
      || { echo "[error] 找不到 RepoGraph/$ACR_PKG/app，检查目录是否被删/改名";
           [ -n "$PKG_GLM" ] && echo "        （LLM=glm-5.3 需要 _glm 副本；$METHOD 这一版可能还没派生）";
           exit 1; }
    export ACR_REPOGRAPH=1
    # 回路开关与轮数：轮数是「总共生成几个补丁」，第 1 个也算在内。
    # 关掉（ACR_REPRODUCER_JUDGE=0）时 v4 与 fix 的行为相同，可当开关自检。
    export ACR_REPRODUCER_JUDGE=${ACR_REPRODUCER_JUDGE:-1}
    export ACR_JUDGE_MAX_ROUNDS=${ACR_JUDGE_MAX_ROUNDS:-3}
    # 重写时能回看几次历史尝试。ACR 默认只看上一条，导致同一错误假设反复重来
    # （实测 django-11019 / matplotlib-24149 三轮开头是同一句话）。
    export ACR_JUDGE_MAX_FEEDBACKS=${ACR_JUDGE_MAX_FEEDBACKS:-3}
    # 复现器自身报错（NameError/ImportError/路径断言）时不再重写补丁，直接回退
    # 到第一个补丁。首轮实测 29 轮判决里 12 轮的最内层栈落在复现器脚本自己身上，
    # 这些轮次无论怎么改源码都不可能通过。
    export ACR_JUDGE_ABORT_ON_INVALID_REPRODUCER=${ACR_JUDGE_ABORT_ON_INVALID_REPRODUCER:-1}
    # 把 traceback 指向的项目源码片段注入重写提示词；0 表示关闭（退化为旧行为）。
    export ACR_JUDGE_CONTEXT_CHARS=${ACR_JUDGE_CONTEXT_CHARS:-6000}
    # 前置门：只有当「未打补丁的代码真的失败」时才能进回路。否则「补丁后 rc=0」
    # 无法归因于补丁 —— 首轮 django-11019 干净树连跑 5 次 rc 全 0，判据却记了
    # orig_rc=1，结果 accepted 的补丁实测只过 F2P 1/15。门关掉即退化为旧行为。
    export ACR_JUDGE_GATE=${ACR_JUDGE_GATE:-1}
    # 重写返回一字节不差的补丁时立刻停：再跑一轮只会在同一棵树上得到同一判决。
    # 首轮 flask-4992 连续三轮产出同一个 81479b26 的 diff，白烧两轮。
    export ACR_JUDGE_STOP_ON_UNCHANGED=${ACR_JUDGE_STOP_ON_UNCHANGED:-1}
    # 写复现器时是否附上仓库地图（目录结构 / 可导入包 / issue 提及的名字在哪些
    # 文件定义）。**默认关闭**：离线配对实测判据力没变（J 0.29→0.24），端到端
    # lite30 反而 15/29 < 18/30。留着开关是为了以后换任务类型时还能试。
    export ACR_REPRO_CONTEXT=${ACR_REPRO_CONTEXT:-0}
    echo "[02_run] v4 reproducer judge: on rounds=$ACR_JUDGE_MAX_ROUNDS feedbacks=$ACR_JUDGE_MAX_FEEDBACKS abort_invalid=$ACR_JUDGE_ABORT_ON_INVALID_REPRODUCER ctx=$ACR_JUDGE_CONTEXT_CHARS gate=$ACR_JUDGE_GATE stop_unchanged=$ACR_JUDGE_STOP_ON_UNCHANGED repro_context=$ACR_REPRO_CONTEXT"
  fi
  if [ "$METHOD" = "acr_repograph_fix_v5" ]; then
    # 走 RepoGraph/auto-code-rover_fix_v5：auto-code-rover_fix_v4 的副本，判据逻辑
    # 一行未改，只在「复现器判决通过」之后加了一道既有测试护栏。
    # 动机：v4 全量 300 例里 12 例 FAIL_TO_PASS 全过但 PASS_TO_PASS 被打挂，其中
    # 6 例正是判据 accepted 的补丁（matplotlib-24149 一个补丁崩掉 33 个既有测试）。
    # 复现器是模型自己写的几行、只覆盖一个行为，所以「它 exit 0」不等于补丁安全。
    export ACR_PKG="auto-code-rover_fix_v5${PKG_GLM}"
    [ -d "$ROOT/RepoGraph/$ACR_PKG/app" ] \
      || { echo "[error] 找不到 RepoGraph/$ACR_PKG/app，检查目录是否被删/改名";
           [ -n "$PKG_GLM" ] && echo "        （LLM=glm-5.3 需要 _glm 副本；$METHOD 这一版可能还没派生）";
           exit 1; }
    export ACR_REPOGRAPH=1
    # 判据参数与 v4 完全同参，保证两条臂的差异只有护栏。
    export ACR_REPRODUCER_JUDGE=${ACR_REPRODUCER_JUDGE:-1}
    export ACR_JUDGE_MAX_ROUNDS=${ACR_JUDGE_MAX_ROUNDS:-3}
    export ACR_JUDGE_MAX_FEEDBACKS=${ACR_JUDGE_MAX_FEEDBACKS:-3}
    export ACR_JUDGE_ABORT_ON_INVALID_REPRODUCER=${ACR_JUDGE_ABORT_ON_INVALID_REPRODUCER:-1}
    export ACR_JUDGE_CONTEXT_CHARS=${ACR_JUDGE_CONTEXT_CHARS:-6000}
    export ACR_JUDGE_GATE=${ACR_JUDGE_GATE:-1}
    export ACR_JUDGE_STOP_ON_UNCHANGED=${ACR_JUDGE_STOP_ON_UNCHANGED:-1}
    export ACR_REPRO_CONTEXT=${ACR_REPRO_CONTEXT:-0}
    # --- P2P 护栏 ---
    # 关掉（ACR_P2P_GUARD=0）时 v5 与 v4 行为相同，可当开关自检。
    export ACR_P2P_GUARD=${ACR_P2P_GUARD:-1}
    # 单次检查最多跑多少个既有测试：按数据集 PASS_TO_PASS 顺序取前 N 个，
    # 「与 FAIL_TO_PASS 同文件」的优先。120 是实测定的：12 个已知回归全部至少
    # 命中 1 个崩点，而 matplotlib 最多列 817 个、跑 40 个约 7 秒。
    export ACR_P2P_MAX_TESTS=${ACR_P2P_MAX_TESTS:-120}
    # 单次 pytest / runtests.py 的墙钟上限。超时算「不可判定」，不拦补丁。
    export ACR_P2P_TIMEOUT=${ACR_P2P_TIMEOUT:-240}
    # 命中回归后的动作：retry=反馈重写（默认）/ fallback=直接回退首个补丁 / warn=照常接受。
    export ACR_P2P_ACTION=${ACR_P2P_ACTION:-retry}
    # 护栏最多触发几次重写；用尽后回退首个补丁（与「全部被拒」同一语义）。
    export ACR_P2P_MAX_RETRIES=${ACR_P2P_MAX_RETRIES:-1}
    echo "[02_run] v5 = v4 + pre-existing-test guard: on max_tests=$ACR_P2P_MAX_TESTS timeout=$ACR_P2P_TIMEOUT action=$ACR_P2P_ACTION retries=$ACR_P2P_MAX_RETRIES"
  fi
  if [ "$METHOD" = "acr_repograph_fix_v6" ]; then
    # 走 RepoGraph/auto-code-rover_fix_v6：auto-code-rover_fix_v5 的副本，护栏改两处。
    # 依据是 v5 全量 300 例的评测结论（152 vs v4 的 151 resolved，增量是采样抖动，
    # 提交里打挂 P2P 的 v5 40 例 vs v4 39 例，护栏基本没兑现收益），两个原因：
    #   1) 判据漏：junit 报告 tests=0 曾被当成「全部通过」。matplotlib-25498 的 69 个
    #      node id 在这棵树里一个都不存在（pytest rc=4，XML tests=0），空失败集与
    #      「全过」无法区分 → 判 clean。现在 rc 不属于 {0,1} 或 tests==0 一律
    #      inconclusive（放行但不背书）；django 的 "Ran 0 tests" 同理。
    #   2) 位置错：护栏只挂在「判据 accepted」那一个分支。40 个打挂 P2P 的提交里
    #      35 例从没走到那里（无判据 24 / 重写失败 5 / 轮次用尽 4 / 补丁未变 2 /
    #      无可用补丁 1），ACR 照样回退首补丁提交。现在在 select_patch 之后、写
    #      selected_patch.json 之前，对最终要提交的补丁无条件再查一次。
    # 保守约束：最终 gate 只有「发现新回归」且「另有候选补丁能过同一检查」时才换补丁；
    # 判据已 accepted（reproducer-verified）的补丁默认不动，只记录。
    export ACR_PKG="auto-code-rover_fix_v6${PKG_GLM}"
    [ -d "$ROOT/RepoGraph/$ACR_PKG/app" ] \
      || { echo "[error] 找不到 RepoGraph/$ACR_PKG/app，检查目录是否被删/改名";
           [ -n "$PKG_GLM" ] && echo "        （LLM=glm-5.3 需要 _glm 副本；$METHOD 这一版可能还没派生）";
           exit 1; }
    export ACR_REPOGRAPH=1
    # 判据参数与 v5 完全同参，保证差异只有上述两处。
    export ACR_REPRODUCER_JUDGE=${ACR_REPRODUCER_JUDGE:-1}
    export ACR_JUDGE_MAX_ROUNDS=${ACR_JUDGE_MAX_ROUNDS:-3}
    export ACR_JUDGE_MAX_FEEDBACKS=${ACR_JUDGE_MAX_FEEDBACKS:-3}
    export ACR_JUDGE_ABORT_ON_INVALID_REPRODUCER=${ACR_JUDGE_ABORT_ON_INVALID_REPRODUCER:-1}
    export ACR_JUDGE_CONTEXT_CHARS=${ACR_JUDGE_CONTEXT_CHARS:-6000}
    export ACR_JUDGE_GATE=${ACR_JUDGE_GATE:-1}
    export ACR_JUDGE_STOP_ON_UNCHANGED=${ACR_JUDGE_STOP_ON_UNCHANGED:-1}
    export ACR_REPRO_CONTEXT=${ACR_REPRO_CONTEXT:-0}
    # --- P2P 护栏（内层：判据分支内） ---
    export ACR_P2P_GUARD=${ACR_P2P_GUARD:-1}
    export ACR_P2P_MAX_TESTS=${ACR_P2P_MAX_TESTS:-120}
    export ACR_P2P_TIMEOUT=${ACR_P2P_TIMEOUT:-240}
    export ACR_P2P_ACTION=${ACR_P2P_ACTION:-retry}
    export ACR_P2P_MAX_RETRIES=${ACR_P2P_MAX_RETRIES:-1}
    # --- P2P 护栏（外层：最终提交点，v6 新增） ---
    # switch=有替代候选且它能过同一检查就换；keep=只记录不换（消融开关）。
    export ACR_P2P_FINAL_ACTION=${ACR_P2P_FINAL_ACTION:-switch}
    # 1=尊重判据 accepted 的结论（只记录不换）；0=最终 gate 可以推翻它。
    export ACR_P2P_FINAL_TRUST_ACCEPTED=${ACR_P2P_FINAL_TRUST_ACCEPTED:-1}
    echo "[02_run] v6 = v5 + strict verdicts + final-commit gate: strict=max_tests=$ACR_P2P_MAX_TESTS timeout=$ACR_P2P_TIMEOUT action=$ACR_P2P_ACTION retries=$ACR_P2P_MAX_RETRIES final=$ACR_P2P_FINAL_ACTION trust_accepted=$ACR_P2P_FINAL_TRUST_ACCEPTED"
  fi
  # v7 及之后的同构臂共用这一段：检索接口都是原生 tool call，包名由方法名推导
  # （acr_repograph_fix_v8 -> auto-code-rover_fix_v8），`_textual` 后缀决定文本臂。
  # 新增一个只改判据/检索细节的版本时，只需把名字加进这里的 case。
  case "$METHOD" in
  acr_my_repograph)
    # v9 ablation: reproducer disabled in source, textual two-hop search.
    export ACR_PKG="acr_my_repograph${PKG_GLM}"
    [ -d "$ROOT/RepoGraph/$ACR_PKG/app" ] \
      || { echo "[error] 找不到 RepoGraph/$ACR_PKG/app";
           [ -n "$PKG_GLM" ] && echo "        （LLM=glm-5.3 需要 _glm 副本；$METHOD 这一版可能还没派生）";
           exit 1; }
    export ACR_REPOGRAPH=1
    export SEARCH_TOOLCALL=0
    export ACR_REPRODUCER_JUDGE=0
    export ACR_CONV_ROUND_LIMIT=${ACR_CONV_ROUND_LIMIT:-15}
    echo "[02_run] acr_my_repograph = v9 no-reproducer + textual(two-hop): toolcall=$SEARCH_TOOLCALL judge=0 rounds=$ACR_CONV_ROUND_LIMIT"
    ;;
  acr_my_repograph_toolcall)
    # Paired ablation with acr_my_repograph: same v9 tree, reproducer off,
    # but the search stage keeps v9's NATIVE tool call instead of the textual
    # two-hop proxy.  Everything else (round limit, judge, repograph) is同参.
    export ACR_PKG="acr_my_repograph_toolcall${PKG_GLM}"
    [ -d "$ROOT/RepoGraph/$ACR_PKG/app" ] \
      || { echo "[error] 找不到 RepoGraph/$ACR_PKG/app";
           [ -n "$PKG_GLM" ] && echo "        （LLM=glm-5.3 需要 _glm 副本；$METHOD 这一版可能还没派生）";
           exit 1; }
    # 半拷贝自检：少了这两个模块会静默退回文本两跳路径，事后只看补丁看不出来。
    for f in app/search/search_tools.py app/agents/agent_search_tool.py; do
      [ -s "$ROOT/RepoGraph/$ACR_PKG/$f" ] \
        || { echo "[error] $ACR_PKG 缺少 $f，这不是一棵完整的 tool call 源码树"; exit 1; }
    done
    export ACR_REPOGRAPH=1
    export SEARCH_TOOLCALL=1
    export ACR_REPRODUCER_JUDGE=0
    export ACR_CONV_ROUND_LIMIT=${ACR_CONV_ROUND_LIMIT:-15}
    echo "[02_run] acr_my_repograph_toolcall = v9 no-reproducer + native tool call: toolcall=$SEARCH_TOOLCALL judge=0 rounds=$ACR_CONV_ROUND_LIMIT"
    ;;
  acr_my_repograph_toolcall_nograph)
    # 消融臂：工具调用照旧，图工具整个去掉。
    # 与 acr_my_repograph_toolcall 的唯一差别就是 ACR_REPOGRAPH=0，其余同参
    # （同一份 v9 派生源码、同样关掉复现机制、同样 15 轮）。
    #
    # 为什么要一棵单独的源码树：v9 系的 `QUERY_TOOL_NAMES` 无条件带着 trace_graph，
    # 只置 ACR_REPOGRAPH=0 时它是「不下发但调得动」——模型凭上下文发出一句
    # trace_graph(...)，图证据就回到这一轮，而 tool_calls_round_*.json 里它和普通
    # 检索长得一样，事后无法把这例剔掉。副本树把 dispatch 的允许清单改成与
    # tool_specs() 同源，使「不下发」和「不可执行」是同一个事实。
    export ACR_PKG="acr_my_repograph_toolcall_nograph${PKG_GLM}"
    [ -d "$ROOT/RepoGraph/$ACR_PKG/app" ] \
      || { echo "[error] 找不到 RepoGraph/$ACR_PKG/app";
           [ -n "$PKG_GLM" ] && echo "        （LLM=glm-5.3 需要 _glm 副本；$METHOD 这一版还没派生）";
           exit 1; }
    for f in app/search/search_tools.py app/agents/agent_search_tool.py; do
      [ -s "$ROOT/RepoGraph/$ACR_PKG/$f" ] \
        || { echo "[error] $ACR_PKG 缺少 $f，这不是一棵完整的 tool call 源码树"; exit 1; }
    done
    # 方法名即语义：这个臂必须关图。外层残留在同一个 shell 里的 ACR_REPOGRAPH=1
    # （比如刚跑过 toolcall 臂）会让它静默退化成「两条一模一样的臂」，只看分数发现不了。
    if [ "${ACR_REPOGRAPH:-0}" != "0" ]; then
      echo "[02_run] 注意: ACR_REPOGRAPH=${ACR_REPOGRAPH} 与 $METHOD 冲突，按方法名强制关图"
    fi
    export ACR_REPOGRAPH=0
    export SEARCH_TOOLCALL=1
    export ACR_REPRODUCER_JUDGE=0
    export ACR_CONV_ROUND_LIMIT=${ACR_CONV_ROUND_LIMIT:-15}
    # 运行时自检：图工具必须「既不下发、也调不起来」。只查 tool_names() 不够 ——
    # 基线树正是「不下发但 dispatch 仍可执行」，这种半关状态跑出来的数据不能用。
    _leak=$(
      cd "$ROOT/RepoGraph/$ACR_PKG" || exit 1
      ACR_REPOGRAPH=0 PYTHONPATH=. "$ROOT/.venv_acr/bin/python" - <<'PY' 2>/dev/null
try:
    from app.search import search_tools
except Exception:
    print("import-failed")
    raise SystemExit


class B:
    def trace_graph(self, search_term):
        return ("GRAPH RAN", [], True)


listed = "trace_graph" in search_tools.tool_names()
text, ok = search_tools.dispatch(B(), "trace_graph", {"search_term": "x"})
print("leak" if (listed or ok or "GRAPH RAN" in text) else "clean")
PY
    )
    if [ "$_leak" != "clean" ]; then
      echo "[error] $ACR_PKG 的图工具没有真正关掉（自检输出: ${_leak:-<空>}）"
      echo "        期望 9 个工具且 trace_graph 报 no tool named；为空多半是 import 失败。"
      echo "        这棵树应是 acr_my_repograph_toolcall 的副本 + dispatch 允许清单同源，"
      echo "        否则本臂会重新引入图证据，且产物上看不出来。见该树 NOGRAPH_ABLATION.md"
      exit 1
    fi
    echo "[02_run] acr_my_repograph_toolcall_nograph = v9 no-reproducer + native tool call + NO graph: toolcall=$SEARCH_TOOLCALL repograph=$ACR_REPOGRAPH rounds=$ACR_CONV_ROUND_LIMIT leak=clean"
    ;;
  acr_repograph_fix_v9_nograph)
    # 消融臂（w/o 图检索工具，保留复现机制与验收回路）：
    # 源码树 RepoGraph/auto-code-rover_fix_v9_nograph（= auto-code-rover_fix_v9 的副本，
    # search_tools.py 中 dispatch 的允许清单与 tool_specs() 同源，ACR_REPOGRAPH=0 时
    # trace_graph 既不下发也不可执行）。复现器与验收回路（reproducer judge）完全开启，
    # 与主实验 acr_repograph_fix_v9(_r2) 逐项同参，唯一变量是去掉 trace_graph。
    export ACR_PKG="auto-code-rover_fix_v9_nograph${PKG_GLM}"
    [ -d "$ROOT/RepoGraph/$ACR_PKG/app" ] \
      || { echo "[error] 找不到 RepoGraph/$ACR_PKG/app";
           [ -n "$PKG_GLM" ] && echo "        （LLM=glm-5.3 需要 _glm 副本；$METHOD 这一版还没派生）";
           exit 1; }
    for f in app/search/search_tools.py app/agents/agent_search_tool.py; do
      [ -s "$ROOT/RepoGraph/$ACR_PKG/$f" ] \
        || { echo "[error] $ACR_PKG 缺少 $f，这不是一棵完整的 tool call 源码树"; exit 1; }
    done
    if [ "${ACR_REPOGRAPH:-0}" != "0" ]; then
      echo "[02_run] 注意: ACR_REPOGRAPH=${ACR_REPOGRAPH} 与 $METHOD 冲突，按方法名强制关图"
    fi
    export ACR_REPOGRAPH=0
    export SEARCH_TOOLCALL=1
    export ACR_REPRODUCER_JUDGE=${ACR_REPRODUCER_JUDGE:-1}
    export ACR_JUDGE_MAX_ROUNDS=${ACR_JUDGE_MAX_ROUNDS:-3}
    export ACR_JUDGE_MAX_FEEDBACKS=${ACR_JUDGE_MAX_FEEDBACKS:-3}
    export ACR_JUDGE_ABORT_ON_INVALID_REPRODUCER=${ACR_JUDGE_ABORT_ON_INVALID_REPRODUCER:-1}
    export ACR_JUDGE_CONTEXT_CHARS=${ACR_JUDGE_CONTEXT_CHARS:-6000}
    export ACR_JUDGE_GATE=${ACR_JUDGE_GATE:-1}
    export ACR_JUDGE_STOP_ON_UNCHANGED=${ACR_JUDGE_STOP_ON_UNCHANGED:-1}
    export ACR_REPRO_CONTEXT=${ACR_REPRO_CONTEXT:-0}
    export ACR_CONV_ROUND_LIMIT=${ACR_CONV_ROUND_LIMIT:-15}
    if [ "$LLM" = "glm-5.3" ]; then
      export GLM_EFFORT=${GLM_EFFORT:-low}
      export GLM_MAX_TOKENS=${GLM_MAX_TOKENS:-16384}
    fi
    _leak=$(
      cd "$ROOT/RepoGraph/$ACR_PKG" || exit 1
      ACR_REPOGRAPH=0 PYTHONPATH=. "$ROOT/.venv_acr/bin/python" - <<'PY' 2>/dev/null
try:
    from app.search import search_tools
except Exception:
    print("import-failed")
    raise SystemExit


class B:
    def trace_graph(self, search_term):
        return ("GRAPH RAN", [], True)


listed = "trace_graph" in search_tools.tool_names()
text, ok = search_tools.dispatch(B(), "trace_graph", {"search_term": "x"})
print("leak" if (listed or ok or "GRAPH RAN" in text) else "clean")
PY
    )
    if [ "$_leak" != "clean" ]; then
      echo "[error] $ACR_PKG 的图工具没有真正关掉（自检输出: ${_leak:-<空>}）"
      exit 1
    fi
    echo "[02_run] acr_repograph_fix_v9_nograph = v9 WITH reproducer judge + native tool call + NO graph: toolcall=$SEARCH_TOOLCALL repograph=$ACR_REPOGRAPH judge=$ACR_REPRODUCER_JUDGE rounds=$ACR_CONV_ROUND_LIMIT leak=clean"
    ;;
  acr_repograph_fix_v7|acr_repograph_fix_v7_textual|acr_repograph_fix_v8|acr_repograph_fix_v8_textual|acr_repograph_fix_v9|acr_repograph_fix_v9_textual|acr_repograph_fix_v10|acr_repograph_fix_v10_textual|acr_repograph_fix_v11|acr_repograph_fix_v11_textual|acr_repograph_fix_v12|acr_repograph_fix_v12_textual|acr_repograph_fix_v13|acr_repograph_fix_v13_textual)
    _v="${METHOD#acr_repograph_fix_}"          # v7 / v7_textual / v8 / v8_textual
    case "$_v" in
      *_textual) _v="${_v%_textual}"; _TEXTUAL=1 ;;
      *)         _TEXTUAL=0 ;;
    esac
    # 走 RepoGraph/auto-code-rover_fix_v7：auto-code-rover_fix_v4 的一份副本，
    # 判据逻辑（reproducer_judge / inference 的两处接线）一行未改，只把检索阶段换成
    # 原生 tool call：schema 走请求的 tools=[...]（从 SearchBackend 的真实签名推导），
    # 模型直接产出 function 调用，不再「模型选动作 → proxy 转 JSON 并校验」。
    # 因此 v7 与 v4 的差异只有检索接口这一个变量，其余判据参数必须同参，
    # 否则「接口之差」会被「参数之差」污染。
    export ACR_PKG="auto-code-rover_fix_${_v}${PKG_GLM}"
    [ -d "$ROOT/RepoGraph/$ACR_PKG/app" ] \
      || { echo "[error] 找不到 RepoGraph/$ACR_PKG/app，检查目录是否被删/改名";
           [ -n "$PKG_GLM" ] && echo "        （LLM=glm-5.3 需要 _glm 副本；$METHOD 这一版可能还没派生）";
           exit 1; }
    # 半拷贝自检：v7 的工具定义与工具形态 agent 是两个新文件，缺任何一个都会
    # 静默退回文本路径（search_manage 按 import 结果分派），事后只看补丁看不出来。
    for f in app/search/search_tools.py app/agents/agent_search_tool.py; do
      [ -s "$ROOT/RepoGraph/$ACR_PKG/$f" ] \
        || { echo "[error] $ACR_PKG 缺少 $f，这不是一棵完整的 v7 源码树"; exit 1; }
    done
    export ACR_REPOGRAPH=1
    # --- v7 的核心开关 ---
    # 1 = 原生 tool call（默认）；0 = 退回 v4 的文本两跳（模型写调用文字 + proxy 转 JSON）。
    # 两个臂必须落在**不同目录**：同一个目录下混跑两种形态，产物无法事后区分，
    # 所以 textual 臂由方法名强制置 0，tool call 臂由方法名强制置 1。
    if [ "$_TEXTUAL" = "1" ]; then
      if [ "${SEARCH_TOOLCALL:-0}" != "0" ]; then
        echo "[02_run] 注意: SEARCH_TOOLCALL=${SEARCH_TOOLCALL} 与 $METHOD 冲突，按方法名强制置 0（文本两跳）"
      fi
      export SEARCH_TOOLCALL=0
    else
      if [ "${SEARCH_TOOLCALL:-1}" = "0" ]; then
        echo "[02_run] 注意: SEARCH_TOOLCALL=0 与 $METHOD 冲突，按方法名强制原生 tool call"
        echo "        要跑文本对照请用 ${METHOD}_textual（独立目录，产物不混）"
      fi
      export SEARCH_TOOLCALL=1
    fi
    # --- 判据参数：与 v4 完全同参（v7 = v4 + 检索接口） ---
    export ACR_REPRODUCER_JUDGE=${ACR_REPRODUCER_JUDGE:-1}
    export ACR_JUDGE_MAX_ROUNDS=${ACR_JUDGE_MAX_ROUNDS:-3}
    export ACR_JUDGE_MAX_FEEDBACKS=${ACR_JUDGE_MAX_FEEDBACKS:-3}
    export ACR_JUDGE_ABORT_ON_INVALID_REPRODUCER=${ACR_JUDGE_ABORT_ON_INVALID_REPRODUCER:-1}
    export ACR_JUDGE_CONTEXT_CHARS=${ACR_JUDGE_CONTEXT_CHARS:-6000}
    export ACR_JUDGE_GATE=${ACR_JUDGE_GATE:-1}
    export ACR_JUDGE_STOP_ON_UNCHANGED=${ACR_JUDGE_STOP_ON_UNCHANGED:-1}
    export ACR_REPRO_CONTEXT=${ACR_REPRO_CONTEXT:-0}
    # 检索轮次上限（config.conv_round_limit）。驱动脚本把它传给 --conv-round-limit，
    # 默认 15 与历史轮次一致。v4 每轮两跳（select+analyze），v7 每轮一跳且最后一轮
    # 被 submit 占用 —— 同样的 15 轮，两臂实际可检索的轮数不同，对比时要记住这个口径。
    export ACR_CONV_ROUND_LIMIT=${ACR_CONV_ROUND_LIMIT:-15}
    echo "[02_run] $_v = native tool call: search_toolcall=$SEARCH_TOOLCALL conv_round_limit=$ACR_CONV_ROUND_LIMIT judge=rounds=$ACR_JUDGE_MAX_ROUNDS feedbacks=$ACR_JUDGE_MAX_FEEDBACKS gate=$ACR_JUDGE_GATE"
    ;;
  esac
  # 兜底：任何 *_fix_v* 臂都必须由上面的 case 分支挑好 ACR_PKG。漏写分支时这里直接
  # 失败，而不是让 run_repograph_acr.sh 用默认值静默跑成原臂（ACR_PKG 未设 = 原树）。
  case "$METHOD" in
    acr_repograph|acr_nograph) ;;
    *) [ -n "${ACR_PKG:-}" ] \
         || { echo "[error] $METHOD 没有对应的 ACR_PKG 分支（02_run.sh 里漏了 if 块）"; exit 1; } ;;
  esac

  # ---------------------------------------------------------------------------
  # GLM 源码树自检（只在 LLM=glm-5.3 时生效）
  #
  # 上面各分支已经按 PKG_GLM 拼好了 `..._glm` 包名，但「目录存在」不等于
  # 「这棵树真的认识 glm-5.3」。两个必要条件缺一不可，且缺了都会静默跑成错数据：
  #   1. app/model/glm.py        没有它 = 这棵树的模型层还是 deepseek 版，
  #                              ACR 收到 --model glm-5.3 会 KeyError 在注册表里；
  #   2. register.py 里注册了它  有文件但没注册，同样是 unknown model。
  # 两者都过之后，产物目录名、preds 里的 model_name_or_path、cost.json 的单价
  # 才会三者一致（_glm / glm-5.3 / 1.4e-6），03_eval.sh 与 05 的统计才对得上。
  # ---------------------------------------------------------------------------
  if [ -n "$PKG_GLM" ]; then
    [ -d "$ROOT/RepoGraph/$ACR_PKG/app" ] \
      || { echo "[error] $METHOD 还没有 GLM 副本：RepoGraph/$ACR_PKG 不存在。"
           echo "        已有副本： $(ls -d "$ROOT"/RepoGraph/*_glm 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ')"
           echo "        派生办法见 RepoGraph/_backup_1111_fix/ 同级的 make_glm_v9.py；或先用 LLM=deepseek-flash 跑这个臂。"
           exit 1; }
    [ -s "$ROOT/RepoGraph/$ACR_PKG/app/model/glm.py" ] \
      || { echo "[error] $ACR_PKG 里没有 app/model/glm.py —— 这棵树没接 GLM，跑出来只会是「目录叫 _glm、内容是 deepseek」"; exit 1; }
    grep -q "glm\.Glm53()" "$ROOT/RepoGraph/$ACR_PKG/app/model/register.py" 2>/dev/null \
      || { echo "[error] $ACR_PKG/app/model/register.py 没有注册 glm.Glm53()，ACR 会报 unknown model glm-5.3"; exit 1; }
    echo "[02_run] glm 源码树: $ACR_PKG  (glm.py 已装 + Glm53 已注册)"
  fi

  # ---------------------------------------------------------------------------
  # v10：补丁本地判分（这一段就是「v9 从来不验证补丁」那个缺口的补丁）
  #
  # v9 跑全量时的真实状态：驱动脚本没传 --enable-validation，app/validation.py 的
  # evaluate_patch 直接 return True（日志原话 "skipped all checks of the patch."），
  # 所以 reproducer 说通过就提交，regression_*.json 一个都不会写，打挂 PASS_TO_PASS 的
  # 补丁照旧提交（v9 其实也有多候选回路，只是那回路判的是模型自己写的复现脚本，
  # 不是真实测试套件）。
  # 官方 300 例里有 17 例 F2P 全过但打挂 P2P、32 例既没修好又打挂 P2P，共 49 例的
  # 空间原本可以被判分拦下来。
  #
  # v10 的判分不走向 ACR 自带的 docker 路径（那个 venv 里没 swebench_docker，必 ImportError），
  # 而是每实例的 conda 环境里：apply test_patch → 按 FAIL_TO_PASS/PASS_TO_PASS 判分
  # （parser 与 harness 同一套）→ 不合格把失败清单喂回去重写。驱动脚本按包名 *v10*
  # 自动开，这里只负责「把预算拨到标定值 + 事前自检」。
  #
  # 标定口径（2026-11-05，24 例 v9 补丁重判 vs 官方 docker 报告）：
  #   一致 23/24，误杀 0，误判 resolved 0；超时 360s 是 requests/astropy 这类
  #   全量跑要 4 分钟以上的仓库也能覆盖到的值（240s 时 requests 会误判基线超时）。
  # ---------------------------------------------------------------------------
  case "${ACR_PKG:-}" in
  *v10*)
    # 半拷贝自检：v10 的价值全在这几个文件里。少一个就会静默退回「不验证」
    # （evaluate_patch 恒 True），而产物看起来完全正常——这种错事后翻日志才发现。
    for f in app/api/local_eval.py app/api/local_regression.py app/api/validation.py; do
      [ -s "$ROOT/RepoGraph/$ACR_PKG/$f" ] \
        || { echo "[error] $ACR_PKG 缺少 $f —— 这不是一棵完整的 v10 源码树，跑起来会静默不判分"; exit 1; }
    done
    export ACR_VALIDATION=${ACR_VALIDATION:-1}
    if [ "$ACR_VALIDATION" = "1" ]; then
      export ACR_LOCAL_EVAL=${ACR_LOCAL_EVAL:-1}
      export ACR_LOCAL_EVAL_TIMEOUT=${ACR_LOCAL_EVAL_TIMEOUT:-360}
      export ACR_LOCAL_REGRESSION=${ACR_LOCAL_REGRESSION:-1}
      export ACR_LOCAL_REG_TIMEOUT=${ACR_LOCAL_REG_TIMEOUT:-360}
      export ACR_CONDA_ROOT=${ACR_CONDA_ROOT:-$HOME/anaconda3}
      # 判分要在每实例的 conda env 里跑测试，conda 不在 PATH 就整例秒挂
      # （02_run.sh 顶部已经兜过 PATH，这里只做「真的能用」的断言）
      [ -x "$ACR_CONDA_ROOT/bin/conda" ] \
        || { echo "[error] 找不到 conda: $ACR_CONDA_ROOT/bin/conda（本地判分需要它跑每实例测试）"; exit 1; }
      echo "[02_run] v10 local grading: on eval_timeout=$ACR_LOCAL_EVAL_TIMEOUT" \
           "reg_timeout=$ACR_LOCAL_REG_TIMEOUT conda=$ACR_CONDA_ROOT"
    else
      echo "[02_run] v10 local grading: OFF（ACR_VALIDATION=0，退化为 v9 行为：只按 reproducer 判决、不跑真实测试）"
    fi
    ;;
  esac

  # ---------------------------------------------------------------------------
  # v11：合法版补丁闸门（2026-11-05）
  # v12：v11 + 放宽 reproducer 的入口判断（2026-11-06）
  #       v11 沿用上游那句「issue 里是否**包含**一个可复现示例」，300 例里有 74 例
  #       被判 false，直接走无 reproducer 的单次生成路径（那批 49% resolved，
  #       而 reproducer 判过的批次是 64%）。v12 把问题改成「这个行为能不能用一小段
  #       代码观察到」，issue 里贴没贴代码不再是条件。下游 gate 仍然会丢掉「原始
  #       代码上就通过」的 reproducer，所以放宽只增加尝试、不会凭空造出判决。
  #
  # v10 用数据集的 test_patch / FAIL_TO_PASS / PASS_TO_PASS 做本地判分。这三个字段
  # 对方法不可见，所以 v10 的 61.9% 是 oracle 结果，不能与 v9 并列。v11 从 v9 的
  # 干净源码出发，只用求解者本来就能拿到的两个信号：
  #
  #   1. 模型自己写的 reproducer（未打补丁时必须失败、打上补丁后必须通过）判"是否
  #      修好" —— 这是 reproducer_judge 原有的回路，全部由模型自己产出与执行；
  #   2. 仓库自带的测试判"有没有打挂既有行为" —— 测试文件按**候选补丁改到的源文件**
  #      + 仓库目录约定发现（pkg/tests/test_mod.py、tests/、django 的 tests/<label>/），
  #      不读 test_patch。失败清单喂回重写。
  #
  # 两个信号都不来自评测集，所以这个臂的分数可以按官方口径报。
  # ---------------------------------------------------------------------------
  case "${ACR_PKG:-}" in
  *v11*|*v12*)
    for f in app/api/local_regression.py app/api/validation.py app/inference.py; do
      [ -s "$ROOT/RepoGraph/$ACR_PKG/$f" ] \
        || { echo "[error] $ACR_PKG 缺少 $f —— 这不是一棵完整的 v11 源码树"; exit 1; }
    done
    # 合法性自检：跑在回路上的四个模块不允许读隐藏字段。出现即拒跑，
    # 免得又跑出一个"分数好看但不可比"的臂。
    if grep -rIn "task\.test_patch\|testcases_failing\|testcases_passing" \
         "$ROOT/RepoGraph/$ACR_PKG/app/api/local_regression.py" \
         "$ROOT/RepoGraph/$ACR_PKG/app/api/validation.py" \
         "$ROOT/RepoGraph/$ACR_PKG/app/inference.py" \
         "$ROOT/RepoGraph/$ACR_PKG/app/api/reproducer_judge.py" 2>/dev/null | grep -q .; then
      echo "[error] v11 回路里仍在读 test_patch / FAIL_TO_PASS / PASS_TO_PASS，这不是合法臂"
      grep -rIn "task\.test_patch\|testcases_failing\|testcases_passing" \
        "$ROOT/RepoGraph/$ACR_PKG/app" --include=*.py | head -5
      exit 1
    fi
    export ACR_VALIDATION=${ACR_VALIDATION:-1}
    if [ "$ACR_VALIDATION" = "1" ]; then
      export ACR_LOCAL_EVAL=0
      export ACR_LOCAL_REGRESSION=${ACR_LOCAL_REGRESSION:-1}
      export ACR_LOCAL_REG_TIMEOUT=${ACR_LOCAL_REG_TIMEOUT:-360}
      export ACR_CONDA_ROOT=${ACR_CONDA_ROOT:-$HOME/anaconda3}
      [ -x "$ACR_CONDA_ROOT/bin/conda" ] \
        || { echo "[error] 找不到 conda: $ACR_CONDA_ROOT/bin/conda（回归检查要它跑每实例测试）"; exit 1; }
      echo "[02_run] v11 legitimate gate: on (repo tests only; no test_patch/F2P/P2P)" \
           "reg_timeout=$ACR_LOCAL_REG_TIMEOUT"
    else
      echo "[02_run] v11 gate: OFF（退化为 v9：只按 reproducer 判决）"
    fi
    ;;
  esac

  # ---------------------------------------------------------------------------
  # v13：v9 的一份副本 + LLM 盲选（2026-11-06）
  #
  # v9 其实**有**多候选选择逻辑（select_patch 里的两个 agent_select 分支），
  # 但从来没跑通过，两个原因叠在一起：
  #
  #   1. 候选池恒为 1。write_patch_iterative 在第一个通过 evaluate_patch 的补丁上
  #      直接 return，而驱动脚本不传 --enable-validation，evaluate_patch 在
  #      enable_validation=False 时恒返回 True（日志原话 "skipped all checks of
  #      the patch."）。300 例里 290 例只有一个 extracted_patch，多候选分支进不去。
  #   2. 即使进去了，agent_select 的默认模型写死成 gpt-4-0125-preview，要靠
  #      ACR_SELECTOR_MODEL 覆盖才用得上；而且它会先把根因分析一遍再 n=3 投票，
  #      选出来的是"分析得最顺的那个"，不是"最可能修好的那个"。
  #
  # v13 两处都补上：候选默认 3 个（温度 0 / 0.6 / 1.0，第一个与 v9 的单候选同构），
  # 选择器换成 app/api/llm_patch_select.py 的一次盲选（候选顺序打乱、不给执行证据）。
  # 单候选、解析失败、调用异常一律回落"取第一个"，所以最坏情况等价于 v9。
  #
  # 判分口径与 v9 完全一致（ACR_LOCAL_EVAL=0，不传 --enable-validation），
  # 与 v9 的唯一变量就是"提交哪个补丁"。
  # ---------------------------------------------------------------------------
  case "${ACR_PKG:-}" in
  *v13*)
    for f in app/api/llm_patch_select.py app/inference.py app/config.py; do
      [ -s "$ROOT/RepoGraph/$ACR_PKG/$f" ] \
        || { echo "[error] $ACR_PKG 缺少 $f —— 这不是一棵完整的 v13 源码树"; exit 1; }
    done
    # 接线自检：inference 里必须真的调了盲选器。漏接不会报错，只会静默退化
    # 成"取第一个"（产物看起来完全正常，只有 reason 从 llm-selected 变回 no-agent）。
    grep -q "llm_patch_select" "$ROOT/RepoGraph/$ACR_PKG/app/inference.py" \
      || { echo "[error] $ACR_PKG/app/inference.py 没有接入 llm_patch_select"; exit 1; }
    grep -q "write_patch_candidates" "$ROOT/RepoGraph/$ACR_PKG/app/inference.py" \
      || { echo "[error] $ACR_PKG/app/inference.py 没有 write_patch_candidates（候选池没接上）"; exit 1; }
    export ACR_CANDIDATES=${ACR_CANDIDATES:-3}
    export ACR_CANDIDATE_TEMPS=${ACR_CANDIDATE_TEMPS:-0,0.6,1.0}
    # 选择权归 LLM：reproducer 判决会抢在盲选之前直接定生死，v13 必须关掉。
    export ACR_REPRODUCER_JUDGE=0
    export ACR_LOCAL_EVAL=0
    echo "[02_run] v13 LLM pick: candidates=$ACR_CANDIDATES temps=$ACR_CANDIDATE_TEMPS" \
         "judge=off local_eval=off"
    ;;
  esac

  # ---------------------------------------------------------------------------
  # 互斥锁
  #
  # 每个实例的代码库是 swebench/testbeds/<instance_id>，**跨 run 共享**：只有任务
  # 开始时才 git reset --hard，任务进行中工作树就是实时代码。一旦同一个实例被两个
  # run 同时跑（2026-11-05 真发生过：02_run.sh 与驱动脚本各起一个、同一 output-dir），
  # 两个 agent 会往同一棵树里写补丁，v10 的 local_eval 又在同一棵树里 apply/restore，
  # 结论全部作废——而且事后从产物上看不出来（96 个实例各有两个目录）。
  # 锁放在这里而不是驱动脚本里：02_run.sh 是唯一的入口，所有 acr_repograph* 臂都经过它。
  # ---------------------------------------------------------------------------
  if command -v flock >/dev/null 2>&1; then
    exec 8>"$RUN/.acr_testbed.lock"
    if ! flock -n 8; then
      echo "[error] 已有另一个 ACR run 持有 $RUN/.acr_testbed.lock（testbed 是共享的，不允许并发）。"
      echo "        查持有者: lsof $RUN/.acr_testbed.lock  或  ps -eo pid,args | grep [a]pp/main.py"
      exit 1
    fi
    exec 9>"$OUT/.run.lock"
    if ! flock -n 9; then
      echo "[error] 另一个 run 正在写 $OUT。查持有者: lsof $OUT/.run.lock"
      exit 1
    fi
    echo "[02_run] 锁已获取: $RUN/.acr_testbed.lock + $OUT/.run.lock"
  else
    echo "[02_run] 警告: 没有 flock，无法阻止同一 testbed 被并发跑"
  fi

  cd "$ROOT/RepoGraph" || exit 1
  # ARM 才是落盘目录名（glm 臂带 _glm 后缀）；模型由 ACR_MODEL 传给驱动脚本。
  ACR_MODEL="$MODEL" ONLY="${ONLY:-}" bash ./run_repograph_acr.sh "$TAG" "$ARM" "$W"
  rc=$?
  echo "[02_run] $ARM exit=$rc  (llm=$LLM model=$MODEL)"

  # 跑完先自己数一遍，别等 03_eval.sh 花了半小时 docker 才发现这一轮根本没判分。
  # v9 那轮就是「exit=0 + preds 齐全 + 其实一个补丁都没验证」，从退出码看不出来。
  if [ "${ACR_VALIDATION:-0}" = "1" ]; then
    python3 - "$OUT" <<'PY'
import collections, glob, json, os, sys
out = sys.argv[1]
dirs = [d for d in glob.glob(os.path.join(out, "*", "*"))
        if os.path.isdir(d) and "__" in os.path.basename(d)]
if not dirs:
    print("[02_run] 汇总: 没有实例目录"); raise SystemExit
sel, judged, cand = 0, 0, collections.Counter()
reasons = collections.Counter()
for d in dirs:
    c = len(glob.glob(os.path.join(d, "output_*", "extracted_patch_*.diff")))
    if c:
        cand[min(c, 3)] += 1
    if glob.glob(os.path.join(d, "output_*", "regression_*.json")):
        judged += 1
    p = os.path.join(d, "selected_patch.json")
    if os.path.exists(p):
        sel += 1
        try:
            reasons[json.load(open(p, encoding="utf-8")).get("reason") or "?"] += 1
        except Exception:
            reasons["<unreadable>"] += 1
print(f"[02_run] 汇总: 实例目录 {len(dirs)}  有提交 {sel}  做过本地判分 {judged}"
      f"（{judged/max(1,len(dirs)):.0%}）")
print("[02_run] 候选补丁数分布: " + "  ".join(f"{k}个={v}" for k, v in sorted(cand.items())))
print("[02_run] 选择理由: " + "  ".join(f"{k}={v}" for k, v in reasons.most_common()))
if judged * 2 < len(dirs):
    print("[02_run] 注意: 过半实例没有 regression_*.json —— 这一轮基本没判分，"
          "先确认 ACR_VALIDATION=1、conda 可用、app/api/local_eval.py 存在")
PY
  fi
  echo "[02_run] 预测文件:"
  ls -l "$OUT/predictions_for_swebench.json" 2>/dev/null || echo "  (没生成，检查上面的日志)"
  echo "[02_run] 下一步: bash scripts/03_eval.sh $TAG $ARM"
  ;;

# -----------------------------------------------------------------------------
agentless_repograph|agentless_nograph|agentless_repograph_fix)
  # RepoGraph × Agentless。实现同样只有一份，在 RepoGraph/run_agentless_lite300.sh：
  #   localize（--repo_graph，图检索替代 embedding retrieve，故没有 retrieve/combine/
  #   irrelevant 三段）-> 拆成 token 统计要的阶段目录 -> repair 分片并行 -> rerank -> preds。
  # agentless_nograph 走同一份代码、只把 AGENTLESS_REPOGRAPH 置 0：localize 与 repair
  # 都不传 --repo_graph，prompt 回落到上游原生模板，也不读 repo_structures/graph 里的图。
  # 两者产物目录不同（runs/<tag>/agentless_repograph 与 agentless_nograph），preds 里的
  # model 名也不同，评测报告不会互相覆盖。
  # 产物：runs/<tag>/<method>/preds.jsonl         rerank 口径（RepoGraph 原方法）
  #       runs/<tag>/<method>/preds.sample0.jsonl  只用第 0 采样（对齐上游 Agentless）
  # 参数口径照上游，只有并行/断点续跑是新加的；可重复执行，按产出齐全度跳过。
  if [ "$METHOD" = "agentless_repograph_fix" ]; then
    # 走 Agentless-Fix：RepoGraph/agentless_fix 是 agentless 的一份副本，只改了图
    # 检索方向（caller -> 1-hop 邻域），并加了测试代码过滤 / 去重 / 总量封顶。
    # 原版 agentless 一行未动，两条臂可以并排跑、并排评测。
    export AGENTLESS_PKG=agentless_fix
  fi
  if [ "$METHOD" = "agentless_nograph" ]; then
    # 方法名即语义：这个臂必须关图。外层若显式设了 1，尊重环境会静默变成
    # 「开图的数据落进 nograph 目录」——这种错很难事后发现，所以这里强制置 0。
    if [ "${AGENTLESS_REPOGRAPH:-0}" != "0" ]; then
      echo "[02_run] 注意: AGENTLESS_REPOGRAPH=${AGENTLESS_REPOGRAPH} 与 agentless_nograph 冲突，按方法名强制关图"
    fi
    export AGENTLESS_REPOGRAPH=0
  fi
  LOC_JOBS=${LOC_JOBS:-${W_GIVEN:-16}}
  SHARDS=${SHARDS:-16}
  SAMPLES=${SAMPLES:-10}
  AGENTLESS_PYTHON=${AGENTLESS_PYTHON:-$HOME/anaconda3/envs/repograph/bin/python}
  [ -x "$AGENTLESS_PYTHON" ] || { echo "[error] 解释器不存在: $AGENTLESS_PYTHON（需要装过 grep_ast/tree_sitter）"; exit 1; }
  echo "[02_run] $ARM: repo_graph=${AGENTLESS_REPOGRAPH:-1} loc_jobs=$LOC_JOBS shards=$SHARDS samples=$SAMPLES"
  echo "[02_run] python=$AGENTLESS_PYTHON  llm=$LLM model=$MODEL backend=$BACKEND"
  RUN_DIR="$OUT" \
  IDS="$LIST" \
  LOC_JOBS="$LOC_JOBS" \
  SHARDS="$SHARDS" \
  SAMPLES="$SAMPLES" \
  AGENTLESS_PYTHON="$AGENTLESS_PYTHON" \
  AGENTLESS_MODEL="$MODEL" \
  AGENTLESS_BACKEND="$BACKEND" \
    bash "$ROOT/RepoGraph/run_agentless_lite300.sh"
  rc=$?
  echo "[02_run] $ARM exit=$rc"
  if [ -s "$OUT/manifest.json" ]; then
    echo "[02_run] 清单:"
    cat "$OUT/manifest.json"
  fi
  echo "[02_run] 下一步: bash scripts/03_eval.sh $TAG $ARM"
  ;;

# -----------------------------------------------------------------------------
agentless)
  # Agentless 8 阶段；每个阶段都 `assert not exists(output_file)`，
  # 所以必须每个实例一个独立输出目录（这里用 $OUT/<instance_id>/）。
  cd "$ROOT/Agentless" || exit 1
  export PYTHONPATH=$PWD
  export PROJECT_FILE_LOC=${PROJECT_FILE_LOC:-$HOME/GLM/agentless/struct}
  # DeepSeek 没有 /v1/embeddings，检索必须用本地 embedding
  export AGENTLESS_EMBED_MODEL=${AGENTLESS_EMBED_MODEL:-BAAI/bge-small-en-v1.5}
  export AGENTLESS_EMBED_DEVICE=${AGENTLESS_EMBED_DEVICE:-cpu}
  PY=$HOME/anaconda3/envs/agentless/bin/python
  N=${AGENTLESS_THREADS:-6}
  M="--backend $BACKEND --model $MODEL --dataset princeton-nlp/SWE-bench_Lite"
  mkdir -p "$OUT/_embedding"
  fail=0
  for I in $INSTANCES; do
    D=$OUT/$I
    mkdir -p "$D"
    echo "############ $I ############"
    set -x
    $PY agentless/fl/localize.py --file_level $M --num_threads $N \
        --target_id "$I" --output_folder "$D/file_level" --skip_existing || { fail=1; set +x; continue; }
    $PY agentless/fl/localize.py --file_level --irrelevant $M --num_threads $N \
        --target_id "$I" --output_folder "$D/file_level_irrelevant" --skip_existing || { fail=1; set +x; continue; }
    $PY agentless/fl/retrieve.py --index_type simple --filter_type given_files \
        --filter_file "$D/file_level_irrelevant/loc_outputs.jsonl" \
        --output_folder "$D/retrievel_embedding" --persist_dir "$OUT/_embedding/swe-bench_simple" \
        --target_id "$I" --num_threads $N || { fail=1; set +x; continue; }
    $PY agentless/fl/combine.py \
        --retrieval_loc_file "$D/retrievel_embedding/retrieve_locs.jsonl" \
        --model_loc_file "$D/file_level/loc_outputs.jsonl" \
        --top_n 3 --output_folder "$D/file_level_combined" || { fail=1; set +x; continue; }
    $PY agentless/fl/localize.py --related_level $M --num_threads $N \
        --target_id "$I" --output_folder "$D/related_elements" --top_n 3 --compress_assign --compress \
        --start_file "$D/file_level_combined/combined_locs.jsonl" --skip_existing || { fail=1; set +x; continue; }
    $PY agentless/fl/localize.py --fine_grain_line_level $M --num_threads $N \
        --target_id "$I" --output_folder "$D/edit_locations" --top_n 3 --compress --temperature 0.8 \
        --num_samples 4 --start_file "$D/related_elements/loc_outputs.jsonl" --skip_existing || { fail=1; set +x; continue; }
    $PY agentless/fl/localize.py --merge $M \
        --output_folder "$D/edit_location_individual" --top_n 3 --num_samples 4 \
        --start_file "$D/edit_locations/loc_outputs.jsonl" || { fail=1; set +x; continue; }
    $PY agentless/repair/repair.py $M \
        --loc_file "$D/edit_location_individual/loc_merged_0-0_outputs.jsonl" \
        --output_folder "$D/repair_sample_1" --loc_interval --top_n=3 \
        --context_window=10 --max_samples 10 --cot --diff_format --gen_and_process \
        --target_id "$I" --num_threads $N || { fail=1; set +x; continue; }
    set +x
    echo "############ $I DONE ############"
  done
  # 汇总成 harness 能吃的 predictions 格式（model_patch 取第 1 个样本，与官方 Lite 口径一致）
  python3 - "$OUT" "$LIST" "$MODEL" <<'PY'
import glob, json, os, sys
out, listf, model = sys.argv[1], sys.argv[2], sys.argv[3]
ids = [l.strip() for l in open(listf) if l.strip()]
rows, n_nonempty = [], 0
for iid in ids:
    patch = ""
    fs = sorted(glob.glob(os.path.join(out, iid, "repair_sample_1", "*_processed.jsonl")))
    # 优先 output_0；没有就取第一个非空的
    ordered = [f for f in fs if os.path.basename(f).startswith("output_0_")] + fs
    for f in ordered:
        got = ""
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("instance_id") == iid and (r.get("model_patch") or "").strip():
                got = r["model_patch"]
                break
        if got:
            patch = got
            break
    if patch.strip():
        n_nonempty += 1
    # model 名带上实际 LLM，harness 报告文件 <model>.<run_id>.json 才不会串
    rows.append({"instance_id": iid, "model_name_or_path": f"agentless-{model}", "model_patch": patch})
# PREDS_OUT：分片跑同一个臂时，各片把预测写到 preds.part<k>.jsonl。
# 实例目录按分片互不相交，只有这个汇总文件会互相覆盖，所以单独给个出口；
# 不设时行为与以前完全一致。
preds_path = os.environ.get("PREDS_OUT") or os.path.join(out, "preds.jsonl")
with open(preds_path, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[02_run] agentless preds: {n_nonempty}/{len(ids)} 个非空 -> {preds_path}")
PY
  echo "[02_run] agentless stage_fail=$fail"
  echo "[02_run] 下一步: bash scripts/03_eval.sh $TAG $ARM"
  ;;

# -----------------------------------------------------------------------------
expe)
  # ExpeRepair 五阶段：reproduce_initial → localize → generate(initial|w_memory)
  #                     → validation → preds
  cd "$ROOT/ExpeRepair/ExpeRepair-v1.0" || exit 1
  export PYTHONPATH=$PWD
  export PROJECT_FILE_LOC=${PROJECT_FILE_LOC:-$HOME/GLM/agentless/struct}
  # validation.py 的 client 默认为 client_openai（需要 OPENAI_KEY），这里按 LLM 切：
  #   deepseek-flash -> client_deepseek（openai SDK 打 DeepSeek，思考关闭）
  #   glm-5.3        -> client_glm     （openai SDK 打智谱，思考开、强度 low）
  if [ "$BACKEND" = "glm" ]; then
    export VAL_CLIENT=client_glm
  else
    export VAL_CLIENT=client_deepseek
  fi
  export VAL_MODEL=$MODEL
  # ExpeRepair 有四处把"辅助模型"写死成 o4-mini（agent_reproducer / agent_write_patch 等），
  # 默认值会去找 OPENAI_KEY，没设就 sys.exit(1) —— 这跟用哪个主模型无关，属于既有隐患
  # （所以历史上 runs/<tag>/expe 一直是空的）。这里把辅助模型也指到当前 LLM。
  export EXPREP_AUX_MODEL=$MODEL
  # validation.py 读这两个目录（上游写死成 results/*_example）
  export EXPREP_GENERATE_DIR=$OUT/results/generate
  export EXPREP_VALIDATION_DIR=$OUT/results/validation
  PY=$HOME/anaconda3/envs/expe/bin/python
  R=$OUT/results
  mkdir -p "$R"

  repo_of() { local r=${1#*__}; echo "${r%-*}"; }

  # ── 运行时段闸门 ───────────────────────────────────────────────────────────
  # 需求：周一到周五 14:00–18:00 让出机器，其余时间（含周末全天）继续跑。
  #   GATE=0            关闭闸门，等价于改造前的行为（立即跑、不等待）
  #   GATE_PAUSE="..."  暂停区间；格式 天:起-止，多条用分号分隔，整点
  #                     天 = 1..7（1=周一），支持 1-5 / 6,7 / 1-5,7；时 = 0..23
  #                     起 > 止 表示跨夜：1-5:18-8 = 工作日 18 点到次日 8 点停
  #   GATE_CHECK=stage  检查粒度：stage（每个阶段前，默认）| task（每个实例前）
  # 到点行为：不打断正在跑的 stage（否则该例要整例重跑），只是不再开下一段。
  # 单例的 reproduce/localize/generate 通常 5–15 分钟，所以最多多占这么久。
  # >>> GATE BEGIN
  GATE=${GATE:-1}
  GATE_PAUSE=${GATE_PAUSE:-"1-5:14-18"}
  GATE_CHECK=${GATE_CHECK:-stage}

  # 天表达式的匹配：1-5 / 6,7 / 3
  _gate_day_match() {
    local d=$1 a b
    local IFS=','
    for a in $2; do
      case "$a" in
        *-*) b=${a#*-}; a=${a%%-*}
             [ "$d" -ge "$a" ] && [ "$d" -le "$b" ] && return 0 ;;
        *)   [ "$d" = "$a" ] && return 0 ;;
      esac
    done
    return 1
  }

  # $1=epoch，落在任一暂停区间内返回 0
  _gate_paused_at() {
    local ts=$1 dow hh spec days rng s e
    read -r dow hh <<<"$(date -d "@$ts" '+%u %-H')" || return 1
    local IFS=';'
    for spec in $GATE_PAUSE; do
      [ -n "$spec" ] || continue
      days=${spec%%:*}; rng=${spec#*:}
      s=${rng%%-*}; e=${rng#*-}
      case "$s$e" in *[!0-9]*|'') continue ;; esac   # 写错的条目跳过，不让它把整条流水线卡死
      if [ "$e" -le "$s" ]; then
        # 跨夜：hh>=s 归当天，hh<e 归前一天（前一天才是窗口的起始日）
        if [ "$hh" -ge "$s" ]; then
          _gate_day_match "$dow" "$days" && return 0
        elif [ "$hh" -lt "$e" ]; then
          _gate_day_match "$(( dow == 1 ? 7 : dow - 1 ))" "$days" && return 0
        fi
      elif [ "$hh" -ge "$s" ] && [ "$hh" -lt "$e" ]; then
        _gate_day_match "$dow" "$days" && return 0
      fi
    done
    return 1
  }

  # 从 $1 起，按分钟找第一个不在暂停区间的时刻（暂停区间最长也就几十小时）
  _gate_next_open() {
    local t=$(( ($1 / 60 + 1) * 60 )) i=0
    while _gate_paused_at "$t"; do
      t=$(( t + 60 )); i=$(( i + 1 ))
      [ "$i" -gt 20160 ] && break        # 14 天兜底，防区间写错时死循环
    done
    echo "$t"
  }

  _gate_fmt() {
    local s=$1
    [ "$s" -lt 0 ] && s=0
    if [ "$s" -ge 3600 ]; then
      printf '%dh%02dm' $(( s / 3600 )) $(( (s % 3600) / 60 ))
    else
      printf '%dm' $(( s / 60 ))
    fi
  }

  # 不在暂停区间就立刻返回；在的话阻塞到下一个开放时刻（每 30 分钟报一次进度）
  gate_wait() {
    [ "$GATE" = "1" ] || return 0
    [ -n "$GATE_PAUSE" ] || return 0
    local now tgt c
    now=$(date +%s)
    _gate_paused_at "$now" || return 0
    tgt=$(_gate_next_open "$now")
    echo "[gate] $(date -d "@$now" '+%m-%d %a %H:%M') 落在暂停区间 [$GATE_PAUSE]，等到 $(date -d "@$tgt" '+%m-%d %a %H:%M') 再继续（还有 $(_gate_fmt $(( tgt - now )))）"
    c=0
    while :; do
      now=$(date +%s)
      [ "$now" -ge "$tgt" ] && break
      sleep 60
      c=$(( c + 1 ))
      if [ $(( c % 30 )) -eq 0 ]; then
        echo "[gate] 仍在等待，剩余 $(_gate_fmt $(( tgt - $(date +%s) )))"
      fi
    done
    echo "[gate] $(date '+%m-%d %a %H:%M:%S') 恢复运行"
    return 0
  }

  # 阶段边界上的闸门：GATE_CHECK=task 时退化成空操作（只在实例前检查）
  gate_step() { [ "$GATE_CHECK" = "stage" ] && gate_wait; return 0; }
  # <<< GATE END

  # 本次实跑清单（INSTANCES 已含 ONLY 过滤），并行分片和 validation 都从它切。
  WORK=$(mktemp -d "${TMPDIR:-/tmp}/expe.$$.XXXXXX") || { echo "[error] mktemp 失败"; exit 1; }
  trap 'rm -rf "$WORK"' EXIT
  printf '%s\n' $INSTANCES | sed '/^[[:space:]]*$/d' > "$WORK/all.txt"

  # ── 单实例流水线：reproduce → localize → generate ─────────────────────────
  # 每个实例的 testbed（repo_path）、产物目录、tokens 文件都是独立的，
  # 所以多实例并行只共享两个东西：仓库级经验库 jsonl（已改成原子写）与只读的 conda env。
  run_one() {
    local tid=$1 repo
    repo=$(repo_of "$tid")
    echo "########## $tid (repo=$repo)"
    gate_wait   # 实例入口先过一次：GATE_CHECK=task 时这是唯一的检查点
    # token 落盘：每个 stage 都是独立进程，model/common.py 的 atexit 会往这里追加一行
    export EXPREP_COST_JSON=$OUT/tokens/$tid.jsonl
    export EXPREP_MODEL_NAME=$MODEL
    EXPREP_STAGE=reproduce $PY -u inference/reproduce_initial.py --model "$MODEL" \
        --setup-map "$SETUP" --tasks-map "$TASKS" \
        --task_id "$tid" --output_folder "$R/reproduce"
    gate_step
    EXPREP_STAGE=localize $PY -u inference/localize.py --model "$MODEL" \
        --setup-map "$SETUP" --tasks-map "$TASKS" \
        --reproduce_folder "$R/reproduce" --task_id "$tid" --output_folder "$R/localize"
    gate_step
    if ls "$R/reproduce/$repo/$tid"/test_agent_*.json >/dev/null 2>&1; then
      echo "  -> generate_initial (有可用复现器)"
      EXPREP_STAGE=generate $PY -u inference/generate_initial.py --model "$MODEL" \
          --setup-map "$SETUP" --tasks-map "$TASKS" \
          --reproduce_folder "$R/reproduce" --localize_folder "$R/localize" \
          --task_id "$tid" --output_folder "$R/generate"
    else
      echo "  -> generate_w_memory (无复现器，走记忆+自评分支)"
      EXPREP_STAGE=generate $PY -u inference/generate_w_memory.py --model "$MODEL" \
          --setup-map "$SETUP" --tasks-map "$TASKS" \
          --reproduce_folder "$R/reproduce" --localize_folder "$R/localize" \
          --task_id "$tid" --output_folder "$R/generate"
    fi
  }

  # W 只认正整数；非法或缺省一律 1（= 旧串行行为，输出与旧版一致）
  case "$W" in ''|*[!0-9]*) W=1 ;; esac
  [ "$W" -ge 1 ] || W=1
  N_INST=$(wc -w < "$WORK/all.txt")
  [ "$N_INST" -ge 1 ] || N_INST=1
  [ "$W" -le "$N_INST" ] || W=$N_INST

  # 起流水线前先在主进程过闸：避免 8 个 worker 同时各打一遍等待日志
  gate_wait

  if [ "$W" -le 1 ]; then
    echo "[02_run] expe: 串行（W=1），共 $N_INST 例"
    while IFS= read -r tid; do
      [ -n "$tid" ] && run_one "$tid"
    done < "$WORK/all.txt"
  else
    # 轮转切片：同仓库的实例被打散到不同 worker，长尾（django 占 38%）不至于压在一个片上
    for k in $(seq 1 "$W"); do
      awk -v w="$W" -v k="$k" 'NR % w == (k - 1)' "$WORK/all.txt" > "$WORK/shard_$k.txt"
    done
    echo "[02_run] expe: ${W} 条流水线并行，各片实例数 = $(for k in $(seq 1 "$W"); do printf '%s ' "$(wc -l < "$WORK/shard_$k.txt")"; done)"
    for k in $(seq 1 "$W"); do
      (
        while IFS= read -r tid; do
          [ -n "$tid" ] && run_one "$tid"
        done < "$WORK/shard_$k.txt"
      ) 2>&1 | sed -u "s/^/[w$k] /" &
    done
    wait
  fi

  echo "########## validation"
  gate_wait   # validation 也是成片调 API，到点同样不新起
  export EXPREP_COST_JSON=$OUT/tokens/_validation.jsonl
  if [ "$W" -le 1 ]; then
    EXPREP_STAGE=validation $PY -u inference/validation.py 2>&1 | tail -20
  else
    # 每个实例写自己的 validation/<repo>/<iid>/，分片之间任务不相交，共用同一个
    # VALIDATION_DIR 也不会互相覆盖；EXPREP_VAL_ONLY 只改变"扫哪些任务"，不改判据。
    for k in $(seq 1 "$W"); do
      (
        gate_wait
        EXPREP_VAL_ONLY="$(tr '\n' ' ' < "$WORK/shard_$k.txt")" \
        EXPREP_STAGE=validation $PY -u inference/validation.py
      ) 2>&1 | sed -u "s/^/[v$k] /" | tail -20 &
    done
    wait
  fi

  echo "########## 汇总 preds"
  python3 - "$OUT" "$LIST" "$MODEL" <<'PY'
import glob, json, os, sys
out, listf, model = sys.argv[1], sys.argv[2], sys.argv[3]
ids = [l.strip() for l in open(listf) if l.strip()]
val = os.path.join(out, "results", "validation")
best = {}
for f in sorted(glob.glob(os.path.join(val, "*", "*", "ranked_final_patch.jsonl"))):
    for line in open(f, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            iid = r.get("instance_id")
            if iid and iid not in best:
                best[iid] = r.get("model_patch") or ""
with open(os.path.join(out, "preds.jsonl"), "w", encoding="utf-8") as f:
    for t in ids:
        f.write(json.dumps({"instance_id": t, "model_name_or_path": f"expe-{model}",
                            "model_patch": best.get(t, "")}, ensure_ascii=False) + "\n")
print(f"[02_run] expe preds: {len(best)} 条记录 / {sum(1 for v in best.values() if v.strip())} 个非空"
      f" -> {out}/preds.jsonl")
PY
  echo "[02_run] 下一步: bash scripts/03_eval.sh $TAG $ARM"
  ;;

*)
  echo "[error] 未知方法: $METHOD"
  echo "        可选: $KNOWN"
  exit 2
  ;;
esac

