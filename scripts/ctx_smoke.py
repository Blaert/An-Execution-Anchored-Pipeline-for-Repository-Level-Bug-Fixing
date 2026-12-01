"""Print the deterministic repo context for a few instances, plus timings."""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents.repro_context import build_context  # noqa: E402

BASE = os.path.expanduser("~/Albert/_albert_final/swebench")
MAPS = os.path.join(BASE, "runs/lite300/maps")
TESTBEDS = os.path.join(BASE, "testbeds")


def main():
    ids = sys.argv[1:]
    setup = json.load(open(os.path.join(MAPS, "setup_map.json")))
    tasks = json.load(open(os.path.join(MAPS, "tasks_map.json")))
    for iid in ids:
        path = os.path.join(TESTBEDS, iid)
        issue = tasks[iid]["problem_statement"] if iid in tasks else ""
        t0 = time.time()
        ctx = build_context(path, issue)
        dt = time.time() - t0
        print("=" * 78)
        print(f"{iid}  {dt:.2f}s  {len(ctx)} chars  package={setup[iid].get('repo')}")
        print("-" * 78)
        print(ctx[:3000])
        print()


if __name__ == "__main__":
    main()
