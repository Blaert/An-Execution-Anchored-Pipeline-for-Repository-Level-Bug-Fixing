#!/usr/bin/env python3
"""Final patch-extraction status per instance, both arms side by side.

`extract_status.json` holds one entry per patch attempt (ACR retries up to 3
times when extraction fails), so the *last* entry is that instance's outcome.
Handles both the flat layout of a run in progress and the organised bucket
layout of a finished run.

Usage
    python3 patch_status.py <treatment_root> [<baseline_root>]
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter

TS = re.compile(r"^(.+)_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")


def dirs(root: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not os.path.isdir(root):
        return out
    for e in sorted(os.listdir(root)):
        p = os.path.join(root, e)
        if not os.path.isdir(p):
            continue
        m = TS.match(e)
        if m:
            out.setdefault(m.group(1), p)
            continue
        for s in sorted(os.listdir(p)):
            m2 = TS.match(s)
            if m2 and os.path.isdir(os.path.join(p, s)):
                out.setdefault(m2.group(1), os.path.join(p, s))
    return out


def last_status(d: str) -> tuple[str, int]:
    """(final status, number of attempts)"""
    best, n = "NONE", 0
    for out in sorted(os.listdir(d)):
        if not out.startswith("output_"):
            continue
        f = os.path.join(d, out, "extract_status.json")
        if not os.path.exists(f):
            continue
        try:
            st = json.load(open(f))["extract_status"]
        except Exception:
            continue
        if st:
            best, n = st[-1], max(n, int(out.split("_")[1]) + 1)
    return best, n


def report(root: str, tag: str) -> Counter:
    c: Counter = Counter()
    dsml = 0
    for iid, d in dirs(root).items():
        st, n = last_status(d)
        c[st] += 1
        c["_n"] += 1
        c["_attempts"] += n
        if st != "APPLICABLE_PATCH":
            for out in os.listdir(d):
                if not out.startswith("output_"):
                    continue
                for f in os.listdir(os.path.join(d, out)):
                    if f.startswith("patch_raw_") and f.endswith(".md"):
                        fp = os.path.join(d, out, f)
                        try:
                            if "DSML" in open(fp, encoding="utf-8", errors="replace").read():
                                dsml += 1
                                break
                        except Exception:
                            pass
    c["_dsml"] = dsml
    return c


def main() -> int:
    arms = [("treat", sys.argv[1])]
    if len(sys.argv) > 2:
        arms.append(("base", sys.argv[2]))
    rows = {tag: report(root, tag) for tag, root in arms}
    keys = ["APPLICABLE_PATCH", "RAW_PATCH_BUT_UNPARSED", "RAW_PATCH_BUT_UNMATCHED",
            "MATCHED_BUT_EMPTY_DIFF", "MATCHED_BUT_EMPTY_ORIGIN", "NO_PATCH",
            "NO_PATCH_BUT_REPRODUCED", "NONE"]
    print(f"{'status':<26} " + " ".join(f"{t:>8}" for t, _ in arms))
    for k in keys:
        if not any(r[k] for r in rows.values()):
            continue
        print(f"{k:<26} " + " ".join(f"{rows[t][k]:>8}" for t, _ in arms))
    for k, label in (("_n", "instances"), ("_attempts", "patch attempts"),
                     ("_dsml", "non-APPLICABLE w/ DSML")):
        print(f"{label:<26} " + " ".join(f"{rows[t][k]:>8}" for t, _ in arms))
    for t, _ in arms:
        r = rows[t]
        if r["_n"]:
            bad = r["_n"] - r["APPLICABLE_PATCH"]
            print(f"{t}: {bad}/{r['_n']} = {bad / r['_n'] * 100:.1f}% without an applicable patch")
    return 0


if __name__ == "__main__":
    sys.exit(main())
