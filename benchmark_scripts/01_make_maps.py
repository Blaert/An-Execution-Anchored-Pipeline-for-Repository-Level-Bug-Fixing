#!/usr/bin/env python3
"""
生成 SWE-bench Lite 子集的 setup_map / tasks_map / tasks.txt，并把 testbed 检出到 base_commit。

ACR 和 ExpeRepair 都要求 `--setup-map` + `--tasks-map`：
  setup_map: {instance_id: {repo_path, env_name, pre_install, install, test_cmd}}
  tasks_map: {instance_id: <SWE-bench 数据集原始行>}
Agentless 不用 map（它自己从 dataset 读），但仍需要 testbed 之外的 repo_structure，
见 02_run.sh 里的 PROJECT_FILE_LOC。

用法：
  # 1 个实例
  python3 scripts/01_make_maps.py --tag demo django__django-10924
  # 多个实例（直接写在命令行）
  python3 scripts/01_make_maps.py --tag demo django__django-10924 mwaskom__seaborn-3010
  # 从文件读（一行一个 instance_id）
  python3 scripts/01_make_maps.py --tag lite10 --task-file maps/tasks10.txt
  # 全量 300
  python3 scripts/01_make_maps.py --tag lite300 --all

产物：
  runs/<tag>/maps/setup_map.json
  runs/<tag>/maps/tasks_map.json
  runs/<tag>/maps/tasks.txt
  runs/<tag>/maps/meta.json
  testbeds/<instance_id>/         （本地缺失时从 GitHub 拉取；设 SWE_TESTBED_SRC 可改硬链接）

注意：
* testbed 默认完全自包含：`testbeds/<iid>` 已存在就原地 reset；不存在就从 GitHub 拉取该 commit。
  只有显式设置 `SWE_TESTBED_SRC=<外部目录>` 时才改用 `cp -al` 硬链接加速（同盘零拷贝，不占额外空间）。
* 已经存在的 testbed 会被 reset 回 base_commit 再 clean（只 clean 未跟踪文件，不动 .gitignore 里的东西），
  所以重复执行是安全的、幂等的。
* `env_name` 会自动匹配本机已有的 `swe_<owner>_<repo>_<major>_<minor>` conda 环境（同 repo+version），
  **只用于 ACR 内部跑复现器/跑测试**，不影响最终补丁，也不影响官方 harness 判分。
  匹配不到就用 `--fallback-env`（默认 base）。注意不能写空串：`conda run -n ""` 会报
  `ArgumentError: Argument --name requires a value`，日志里看起来像 ACR 的 reproduce 失败。
"""
import argparse
import json
import os
import subprocess
import sys
import time

BASE = os.path.expanduser("~/Albert/_albert_final/swebench")
TESTBED_DIR = os.path.join(BASE, "testbeds")
# 只在显式设置了 SWE_TESTBED_SRC 时才用外部目录做硬链接加速；
# 默认空 => 完全自包含：本地没有就从 GitHub 拉（见 clone_testbed）。
TESTBED_SRC = os.environ.get("SWE_TESTBED_SRC", "")
DATASET = "princeton-nlp/SWE-bench_Lite"


def _ensure_datasets() -> None:
    """当前解释器没有 datasets 时，自动切换到本机装好 datasets 的解释器重跑。"""
    try:
        import datasets  # noqa: F401

        return
    except ImportError:
        pass
    here = os.path.abspath(__file__)
    env = dict(os.environ)
    if "--online" not in sys.argv:
        env.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("HF_DATASETS_OFFLINE", "1")
    for cand in (
        os.path.expanduser("~/anaconda3/envs/agentless/bin/python"),
        os.path.expanduser("~/anaconda3/envs/expe/bin/python"),
        os.path.expanduser("~/anaconda3/bin/python"),
    ):
        if os.path.exists(cand):
            os.execve(cand, [cand, here] + sys.argv[1:], env)
    raise SystemExit("[error] 没装 datasets；请用 ~/anaconda3/envs/agentless/bin/python 运行本脚本")


def load_rows(online: bool) -> dict:
    os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    if not online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="test")
    return {r["instance_id"]: dict(r) for r in ds}


def run(cmd, cwd=None, check=True):
    cp = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and cp.returncode != 0:
        raise SystemExit(f"[error] {' '.join(cmd)}\n{cp.stdout}\n{cp.stderr}")
    return cp


def list_conda_envs() -> list:
    """列出本机已有的 conda 环境名（ACR 的 reproducer / test 执行要用 conda run -n <env>）。"""
    conda = os.environ.get("CONDA_EXE") or os.path.expanduser("~/anaconda3/bin/conda")
    if not os.path.exists(conda):
        return []
    cp = subprocess.run([conda, "env", "list", "--json"], capture_output=True, text=True)
    if cp.returncode != 0:
        return []
    try:
        return sorted(os.path.basename(p) for p in json.loads(cp.stdout).get("envs", []))
    except json.JSONDecodeError:
        return []


def resolve_env(row: dict, envs: list) -> tuple:
    """
    给实例找一个「最贴近」的 conda 环境名，形如 swe_<owner>_<repo>_<major>_<minor>。

    匹配顺序：完全一致 → 同 major 最近 minor → 同仓库任意版本最近 → 找不到返回 None。
    注意 env_name 只影响 ACR 内部跑复现器/跑测试，不影响最终补丁，也不影响官方 harness 判分。
    """
    repo = row["repo"].replace("/", "_").replace("-", "_")
    ver = row["version"]
    vparts = ver.split(".")

    exact = [f"swe_{repo}_{ver.replace('.', '_')}"]
    if len(vparts) >= 2:
        exact.append(f"swe_{repo}_{vparts[0]}_{vparts[1]}")
    for e in exact:
        if e in envs:
            return e, "精确匹配"

    major = vparts[0]
    same_major = [e for e in envs if e.startswith(f"swe_{repo}_{major}_")]
    if same_major:
        want = int(vparts[1]) if len(vparts) > 1 and vparts[1].isdigit() else 0

        def dist(e):
            k = e[len(f"swe_{repo}_{major}_"):]
            return abs(int(k) - want) if k.isdigit() else 999

        return min(same_major, key=dist), "同主版本最近"

    any_repo = [e for e in envs if e.startswith(f"swe_{repo}_")]
    if any_repo:
        vnum = tuple(int(x) for x in vparts if x.isdigit())

        def vdist(e):
            nums = tuple(int(x) for x in e[len(f"swe_{repo}_"):].split("_") if x.isdigit())
            return sum(abs(a - b) for a, b in zip(nums, vnum)) if nums else 999

        return min(any_repo, key=vdist), "同仓库最近版本"

    return None, "无匹配"


def clone_testbed(repo: str, commit: str, dst: str) -> None:
    """从 GitHub 拉取指定 commit 的仓库（自包含路径，不依赖任何外部目录）。"""
    if not repo:
        raise SystemExit("[error] 数据集里没有 repo 字段，无法 clone")
    url = f"https://github.com/{repo}.git"
    os.makedirs(TESTBED_DIR, exist_ok=True)
    if os.path.isdir(dst) and os.listdir(dst):
        raise SystemExit(f"[error] {dst} 存在但不是 git 仓库，请先删掉它再重跑")
    os.makedirs(dst, exist_ok=True)
    print(f"[testbed] 本地缺失，从 {url} 拉取 {commit[:10]}（约 1-3 分钟）")
    run(["git", "init", "-q"], cwd=dst)
    run(["git", "remote", "add", "origin", url], cwd=dst)
    # 先试浅拉单个 commit（省时间省磁盘），GitHub 不允许时回退全量
    cp = run(["git", "fetch", "-q", "--depth", "1", "origin", commit], cwd=dst, check=False)
    if cp.returncode != 0:
        print(f"[testbed] 浅拉失败，回退全量 fetch（{cp.stderr.strip().splitlines()[-1:] or ''}）")
        run(["git", "fetch", "-q", "origin"], cwd=dst)


def ensure_testbed(iid: str, commit: str, repo: str = "") -> str:
    dst = os.path.join(TESTBED_DIR, iid)
    if not os.path.isdir(os.path.join(dst, ".git")):
        src = os.path.join(TESTBED_SRC, iid) if TESTBED_SRC else ""
        if src and os.path.isdir(os.path.join(src, ".git")):
            # 显式给了 SWE_TESTBED_SRC 才走硬链接（同盘零拷贝）
            if os.path.isdir(dst):
                raise SystemExit(f"[error] {dst} 存在但不是 git 仓库，请先删掉它再重跑")
            os.makedirs(TESTBED_DIR, exist_ok=True)
            print(f"[testbed] 硬链接克隆 {src} -> {dst}")
            run(["cp", "-al", src, dst])
        else:
            clone_testbed(repo, commit, dst)

    run(["git", "checkout", "-q", "--force", commit], cwd=dst, check=False)
    run(["git", "reset", "-q", "--hard", commit], cwd=dst, check=False)
    run(["git", "clean", "-qfd"], cwd=dst, check=False)

    head = run(["git", "rev-parse", "HEAD"], cwd=dst).stdout.strip()
    if head != commit:
        raise SystemExit(f"[error] {iid}: checkout 失败 head={head[:10]} 期望={commit[:10]}")
    return dst


def main() -> None:
    _ensure_datasets()

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instances", nargs="*", help="instance_id 列表")
    ap.add_argument("--tag", required=True, help="本次运行的标签，产物写到 runs/<tag>/")
    ap.add_argument("--task-file", help="一行一个 instance_id 的文件")
    ap.add_argument("--all", action="store_true", help="使用全量 300 个实例")
    ap.add_argument("--online", action="store_true", help="允许联网下载数据集（默认离线用 HF 缓存）")
    ap.add_argument("--no-testbed", action="store_true", help="只写 map，不检出 testbed")
    ap.add_argument("--env-name", help="强制所有实例用这个 conda 环境（默认按 repo+version 自动匹配 swe_* 环境）")
    ap.add_argument("--fallback-env", default="base", help="匹配不到 swe_* 环境时用的兜底环境（默认 base）")
    ap.add_argument("--no-conda", action="store_true", help='env_name 写空串（只用于完全不跑测试的场景）')
    args = ap.parse_args()

    ids = list(args.instances)
    if args.task_file:
        with open(os.path.expanduser(args.task_file), encoding="utf-8") as f:
            ids += [x.strip() for x in f if x.strip() and not x.startswith("#")]
    rows = load_rows(args.online)
    if args.all:
        ids = list(rows.keys())
    # 去重 + 保序
    seen, uniq = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            uniq.append(i)
    ids = uniq
    if not ids:
        ap.error("没有指定实例：用位置参数 / --task-file / --all")

    unknown = [i for i in ids if i not in rows]
    if unknown:
        raise SystemExit("[error] 这些 instance_id 不在 SWE-bench_Lite 里：\n  " + "\n  ".join(unknown))

    maps_dir = os.path.join(BASE, "runs", args.tag, "maps")
    os.makedirs(maps_dir, exist_ok=True)

    envs = [] if args.no_conda else list_conda_envs()
    if not args.no_conda and not envs:
        print("[warn] 没检测到 conda 环境，env_name 全部写空串")
    env_report = []

    setup_map, tasks_map = {}, {}
    for i, iid in enumerate(ids, 1):
        row = rows[iid]
        repo_path = f"<skipped:{iid}>"
        if not args.no_testbed:
            repo_path = ensure_testbed(iid, row["base_commit"], row.get("repo", ""))
            action = "已就绪"
        else:
            action = "as-is"
            repo_path = os.path.join(TESTBED_DIR, iid)

        if args.no_conda or not envs:
            env_name, how = "", "-"
        elif args.env_name:
            env_name, how = args.env_name, "命令行指定"
        else:
            env_name, how = resolve_env(row, envs)
            if env_name is None:
                env_name, how = args.fallback_env, "无匹配→兜底"
        env_report.append((iid, row["version"], env_name, how))

        setup_map[iid] = {
            "repo_path": repo_path,
            "env_name": env_name,
            "pre_install": [],
            "install": "",
            "test_cmd": "",
        }
        tasks_map[iid] = row
        print(f"  [{i}/{len(ids)}] {iid} {action} env_name={env_name!r} ({how})")

    with open(os.path.join(maps_dir, "setup_map.json"), "w", encoding="utf-8") as f:
        json.dump(setup_map, f, indent=1, ensure_ascii=False)
    with open(os.path.join(maps_dir, "tasks_map.json"), "w", encoding="utf-8") as f:
        json.dump(tasks_map, f, indent=1, ensure_ascii=False)
    with open(os.path.join(maps_dir, "tasks.txt"), "w", encoding="utf-8") as f:
        f.write("".join(i + "\n" for i in ids))
    with open(os.path.join(maps_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "tag": args.tag,
                "dataset": DATASET,
                "split": "test",
                "num_instances": len(ids),
                "instances": ids,
                "envs": [
                    {"instance_id": a, "version": b, "env_name": c, "match": d} for a, b, c, d in env_report
                ],
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            f,
            indent=1,
            ensure_ascii=False,
        )

    print(f"\n[maps] 写到 {maps_dir}")
    print(f"       实例数 {len(ids)}：{', '.join(ids[:5])}{' ...' if len(ids) > 5 else ''}")
    fb = [r for r in env_report if r[3] in ("无匹配→兜底",)]
    if fb:
        print(f"       [注意] {len(fb)} 个实例没找到对应的 swe_* conda 环境，已兜底到 {args.fallback_env}："
              + ", ".join(r[0] for r in fb[:5]) + (" ..." if len(fb) > 5 else ""))
        print("              env_name 只影响 ACR 内部的复现器/测试执行，不影响最终补丁和官方判分")
    print(f"       下一步： bash scripts/02_run.sh acr {args.tag}")


if __name__ == "__main__":
    main()
