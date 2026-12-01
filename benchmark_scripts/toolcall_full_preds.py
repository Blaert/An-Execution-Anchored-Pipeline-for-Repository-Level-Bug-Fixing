#!/usr/bin/env python3
"""predictions 校验 / 合并保护（只读源，写仅落在本臂的 preds 与状态文件）。

check: 统计覆盖度、算出缺失实例、写状态文件；返回 0 表示达到评测门槛。
merge: 补跑后把备份里丢失的旧条目补回 predictions，严格不丢历史结果。
"""
import json
import os
import sys

TASKS = "/home/wch/Albert/_albert_final/swebench/runs/lite300/maps/tasks.txt"


def load(p):
    if not os.path.isfile(p):
        return []
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def ids_of(d):
    return [str(x.get("instance_id")) for x in d]


def check(preds, left_out, check_out):
    d = load(preds)
    ids = ids_of(d)
    tasks = [l.strip() for l in open(TASKS, encoding="utf-8") if l.strip()]
    uniq = set(ids)
    empty = sum(1 for x in d if not str(x.get("model_patch") or "").strip())
    left = [t for t in tasks if t not in uniq]
    with open(left_out, "w", encoding="utf-8") as f:
        f.write(" ".join(left))
    n, u = len(d), len(uniq)
    ok = (n >= 290 and u == n and empty == 0 and os.path.isfile(preds))
    with open(check_out, "w", encoding="utf-8") as f:
        f.write("PREDS_N=%d UNIQUE=%d EMPTY=%d LEFT=%d FILE=%s OK=%d\n"
                % (n, u, empty, len(left), "YES" if os.path.isfile(preds) else "NO",
                   1 if ok else 0))
    return 0 if ok else 1


def merge(preds, backup, report_out):
    old = load(backup)
    new = load(preds)
    have = set(ids_of(new))
    missing = [x for x in old if str(x.get("instance_id")) not in have]
    # 备份里同一 id 只保留第一条，避免重复
    seen, add = set(), []
    for x in missing:
        k = str(x.get("instance_id"))
        if k not in seen:
            seen.add(k)
            add.append(x)
    if add:
        new.extend(add)
        tmp = preds + ".merge_tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(new, f, ensure_ascii=False, indent=2)
        os.replace(tmp, preds)
    all_ids = set(ids_of(new))
    lost = [k for k in set(ids_of(old)) if k not in all_ids]
    with open(report_out, "w", encoding="utf-8") as f:
        f.write("MERGED_BACK=%d LOST_OLD=%d PREDS_N_NOW=%d\n"
                % (len(add), len(lost), len(new)))
    return 0 if not lost else 1


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        sys.exit(check(*sys.argv[2:5]))
    elif cmd == "merge":
        sys.exit(merge(*sys.argv[2:5]))
    else:
        print("unknown command: " + cmd)
        sys.exit(2)
