#!/usr/bin/env python3
"""How often does the model degenerate into repeating the same tool-call args?

DeepSeek writes tool calls as `<..DSML.. invoke name="...">` markup.  Normally
one invoke = one call.  Occasionally the model gets stuck and repeats the same
<parameter ...> block dozens of times in a single message.  That is a model-side
generation failure, not something the harness caused, but it burns output tokens
and can push the answer past the parser.

Counts, per arm: messages with >= THRESH repeats of one parameter name.

Usage
    python3 degenerate.py <root> [<root2> ...] [--thresh 8]
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter

TS = re.compile(r"^(.+)_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")
PARAM = re.compile(r'parameter name="([a-zA-Z_]+)"')


def instances(root: str):
    for e in sorted(os.listdir(root)):
        p = os.path.join(root, e)
        if not os.path.isdir(p):
            continue
        m = TS.match(e)
        if m:
            yield m.group(1), p
            continue
        for s in sorted(os.listdir(p)):
            m2 = TS.match(s)
            if m2 and os.path.isdir(os.path.join(p, s)):
                yield m2.group(1), os.path.join(p, s)


def scan(root: str, thresh: int):
    degenerate_msgs = 0
    msgs = 0
    worst = (0, "")
    affected = set()
    for iid, d in instances(root):
        sdir = os.path.join(d, "output_0", "search")
        files = []
        if os.path.isdir(sdir):
            # only the last round file: the others are cumulative copies
            fs = [f for f in os.listdir(sdir) if f.startswith("search_round_")]
            if fs:
                files.append(os.path.join(sdir, max(fs, key=lambda x: int(re.search(r"_(\d+)\.json", x).group(1)))))
        for f in files:
            try:
                thread = json.load(open(f))
            except Exception:
                continue
            for m in thread:
                if m.get("role") != "assistant":
                    continue
                msgs += 1
                c = Counter(PARAM.findall(m.get("content") or ""))
                if c:
                    name, n = c.most_common(1)[0]
                    if n > worst[0]:
                        worst = (n, f"{iid}:{name}")
                    if n >= thresh:
                        degenerate_msgs += 1
                        affected.add(iid)
    return degenerate_msgs, msgs, affected, worst


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    thresh = 8
    for a in sys.argv[1:]:
        if a.startswith("--thresh"):
            thresh = int(a.split("=")[1])
    for root in args:
        dm, msgs, aff, worst = scan(root, thresh)
        tag = os.path.basename(root.rstrip("/"))
        print(f"{tag}")
        print(f"  assistant msgs scanned      : {msgs}")
        print(f"  msgs degenerate (>= {thresh} repeats): {dm} "
              f"({dm / msgs * 100 if msgs else 0:.1f}%)")
        print(f"  instances affected          : {len(aff)}")
        print(f"  worst single message        : {worst[0]} x same param  ({worst[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
