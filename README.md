# Collaborative Fault Localization, Patch Generation, and Execution Acceptance: An Execution-Anchored Pipeline for Repository-Level Bug Fixing

Official implementation and full experimental artifacts for the paper **"Collaborative Fault Localization, Patch Generation, and Execution Acceptance: An Execution-Anchored Pipeline for Repository-Level Bug Fixing"**.

<p align="center">
  <img src="docs/overview.png" width="96%" alt="Pipeline Overview"/>
</p>

---

## 1. Overview

Repository-level bug fixing requires locating faulty code across large codebases, modifying every affected site consistently, and verifying that the candidate change resolves the reported issue. We present an **execution-anchored pipeline** consisting of three collaborative stages:

1. **Phase I — Fault Reproduction (`app/agents/agent_reproducer.py`, `app/api/reproducer_judge.py`)**: Before reading repository code, a pre-gate assesses whether the issue description contains actionable reproduction steps. When it does, the pipeline synthesizes a standalone reproducer script $T$ (within at most 3 attempts) and verifies that $T$ fails on the unmodified base tree with a valid project-level traceback.
2. **Phase II — Structured Fault Localization (`app/api/agent_search.py`, `app/search/search_manage.py`)**: A native tool-calling agent queries the repository AST index over at most 15 turns across 9 structural tools spanning class outlines (`outline_class`), full classes (`read_class`), functions (`read_function`, `read_function_in_file`, `read_function_in_class`), line windows (`read_around_line`), and upward-mapped code snippets (`locate_snippet`, `locate_snippet_in_file`), concluding via a schema-enforced terminal tool (`submit_locations`).
3. **Phase III — Verified Patching Loop (`app/api/agent_write_patch.py`, `app/api/reproducer_judge.py`)**: Candidate patches $p_0, p_1, p_2$ are executed against $T$ in an isolated sandbox. When a patch fails on $T$, its failing stack frames and target file header are injected into the next rewrite round. Selection follows a **verdict-first priority**: the first patch that turns $T$ from failing to passing is accepted immediately; if all rounds fail, the pipeline safely rolls back to $p_0$.

---

## 2. Repository Structure

```text
├── ACR.py                         # Entry point for single-instance / batch repair runs
├── app/                           # Core pipeline implementation
│   ├── main.py                    # CLI argument parsing and task orchestration
│   ├── task.py                    # SWE-bench task setup and sandbox execution
│   ├── prompt_templates.py        # System and user prompt templates across Phases I-III
│   ├── agents/
│   │   └── agent_reproducer.py    # Phase I: Standalone fault reproducer synthesis
│   ├── api/
│   │   ├── agent_search.py        # Phase II: 9-tool native tool-calling localization loop
│   │   ├── agent_write_patch.py   # Phase III: Traceback-guided iterative patch generator
│   │   ├── reproducer_judge.py    # Pre-gate validation, sandbox execution judge & verdict-first selector
│   │   └── validation.py          # Patch applicability verification
│   ├── model/
│   │   ├── deepseek.py            # DeepSeek-Flash backend adapter
│   │   ├── glm.py                 # GLM-5.3 backend adapter (thinking=enabled, reasoning_effort=low)
│   │   └── register.py            # Unified LLM registry
│   └── search/
│       ├── ast_index.py           # Repository AST parser & symbol index
│       └── search_manage.py       # Execution dispatcher for the 9 structural AST tools
├── variants/
│   └── plus_trace_graph/          # Optional +trace_graph 1-hop symbol graph tool variant (Section IV-E)
├── benchmark_scripts/             # End-to-end SWE-bench Lite runner, Docker harness & token analyzer
│   ├── env.example.sh             # Environment and API key configuration template
│   ├── 01_make_maps.py            # Task & environment setup map generator
│   ├── 02_run.sh                  # Parallel execution script across all methods and backends
│   ├── 03_eval.sh                 # Official SWE-bench Docker evaluation harness wrapper
│   ├── 05_token_stats.py          # File-level localization (Top-1 / Any-Hit) and token usage analyzer
│   └── toolcall_full_preds.py     # Prediction packaging utility
└── results/                       # Complete experimental results on all 300 SWE-bench Lite instances
    ├── evaluations/               # Official SWE-bench evaluation reports (*.json with resolved_ids)
    ├── predictions/               # Full 300-instance generated patches (*.json / *.jsonl)
    └── instance_traces/           # Per-instance metadata (selected_patch, reproducer_judge, token cost)
```

---

## 3. Main Experimental Results (SWE-bench Lite, 300 Instances)

### 3.1 Comparisons with Baselines (Table II)

All methods were executed and evaluated inside the same container image against the official SWE-bench harness across two backends: **DeepSeek-Flash (`DS`)** and **GLM-5.3 (`GLM`, `thinking=enabled, reasoning_effort=low`)**.

| Method | Backend | Resolved | File-Level Loc. (Top-1) | Total Tokens | Official Evaluation Report |
| :--- | :---: | :---: | :---: | :---: | :--- |
| AutoCodeRover | DS | 146 (48.7%) | 258 (86.0%) | 30.69M | `results/evaluations/baseline_autocoderover_ds.json` |
| AutoCodeRover | GLM | 145 (48.3%) | 261 (87.0%) | 15.08M | `results/evaluations/baseline_autocoderover_glm.json` |
| Agentless | DS | 128 (42.7%) | 230 (76.7%) | 12.31M | `results/evaluations/baseline_agentless_ds.json` |
| Agentless | GLM | 121 (40.3%) | 208 (69.3%) | 7.90M | `results/evaluations/baseline_agentless_glm.json` |
| ExpeRepair | DS | 147 (49.0%) | 243 (81.0%) | 261.87M | `results/evaluations/baseline_experepair_ds.json` |
| ExpeRepair | GLM | 151 (50.3%) | 256 (85.3%) | 128.91M | `results/evaluations/baseline_experepair_glm.json` |
| **Ours** | **DS** | **157 (52.3%)** | **265 (88.3%)** | **32.81M** | `results/evaluations/ours_ds_deepseek_flash.json` |
| **Ours** | **GLM** | 152 (50.7%) | 263 (87.7%) | 18.28M | `results/evaluations/ours_glm_5.3.json` |

### 3.2 Ablation of the Execution-Anchored Reproduction Loop (Table III)

| Variant | Backend | Top-1 Loc. | Resolved | Total Tokens | Official Evaluation Report |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `w/o Repro Loop` | DS | 261 (87.0%) | 135 (45.0%) | 26.76M | `results/evaluations/ablation_wo_repro_ds.json` |
| **Ours (Full Pipeline)** | **DS** | **265 (88.3%)** | **157 (52.3%)** | **32.81M** | `results/evaluations/ours_ds_deepseek_flash.json` |
| `w/o Repro Loop` | GLM | 263 (87.7%) | 142 (47.3%) | 12.75M | `results/evaluations/ablation_wo_repro_glm_p0_27.json` |
| **Ours (Full Pipeline)** | **GLM** | 263 (87.7%) | 152 (50.7%) | 18.28M | `results/evaluations/ours_glm_5.3.json` |

### 3.3 Submission Paths and Discriminating Power (Table IV, DeepSeek-Flash)

| Submission Path | Instances | Official Pass | Resolved Rate |
| :--- | :---: | :---: | :---: |
| First patch accepted ($p_0$) | 99 | 66 | **66.7%** |
| Accepted after rewrite ($p_1, p_2$) | 28 | 12 | **42.9%** |
| Rejected across all rounds, rolled back to $p_0$ | 59 | 24 | **40.7%** |
| No reproducer, single-shot patch ($p_0$) | 113 | 55 | **48.7%** |
| **Total (with candidate patches)** | **299** | **157** | **52.5%** |

### 3.4 Impact of Adding 1-Hop Symbol Graph Tool `trace_graph` (Table V)

| Variant | Backend | Top-1 Loc. | Any-Hit Loc. | Resolved | Official Evaluation Report |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Ours (`w/o Graph`)** | **DS** | **265 (88.3%)** | 268 (89.3%) | **157 (52.3%)** | `results/evaluations/ours_ds_deepseek_flash.json` |
| `Ours (+ trace_graph)` | DS | 264 (88.0%) | **271 (90.3%)** | 147 (49.0%) | `results/evaluations/ours_plus_trace_graph_ds.json` |
| **Ours (`w/o Graph`)** | **GLM** | 263 (87.7%) | 270 (90.0%) | **152 (50.7%)** | `results/evaluations/ours_glm_5.3.json` |
| `Ours (+ trace_graph)` | GLM | **265 (88.3%)** | **271 (90.3%)** | 145 (48.3%) | `results/evaluations/ours_plus_trace_graph_glm.json` |

---

## 4. Quick Start & Reproduction

### 4.1 Environment Setup

```bash
conda env create -f environment.yml
conda activate auto-code-rover
pip install -r requirements.txt
```

Configure your API credentials based on `benchmark_scripts/env.example.sh`:

```bash
cp benchmark_scripts/env.example.sh benchmark_scripts/env.sh
# Fill in DEEPSEEK_API_KEY and/or ZHIPUAI_API_KEY in benchmark_scripts/env.sh
source benchmark_scripts/env.sh
```

### 4.2 Running the Pipeline on SWE-bench Lite

```bash
# Run on DeepSeek-Flash (9-tool AST interface + execution-anchored reproduction loop)
LLM=deepseek-flash bash benchmark_scripts/02_run.sh lite300 acr_repograph_fix_v9_nograph

# Run on GLM-5.3 (thinking=enabled, reasoning_effort=low)
LLM=glm-5.3 GLM_EFFORT=low bash benchmark_scripts/02_run.sh lite300 acr_repograph_fix_v9_nograph
```

### 4.3 Evaluating Predictions & Computing Localization / Token Metrics

```bash
# Official SWE-bench Docker harness evaluation
EVAL_WORKERS=4 bash benchmark_scripts/03_eval.sh lite300 acr_repograph_fix_v9_nograph acr_repograph_fix_v9_nograph_glm

# Compute Top-1 / Any-Hit localization accuracy and token breakdown
python3 benchmark_scripts/05_token_stats.py --only acr_repograph_fix_v9_nograph acr_repograph_fix_v9_nograph_glm
```

---

## 5. License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
