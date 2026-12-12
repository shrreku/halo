"""DATA-V4 verification worker. Standard library plus `policyforge.rules`, so it runs unchanged in a Daytona sandbox.

    python v4_worker.py jobs.json results.json [threads]

Each job: {"id", "case_sets": {name: [case, ...]}, "programs": {pid: source}, "runs": [[pid, set, reverse], ...]}.
Each result: {"id", "results": {"pid|set|0or1": {"outputs", "case_errors", "error"}}}. Results are raw C1 executions;
all pass/fail decisions are made by the caller.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def run_job_runs(jobs: list[dict], threads: int | None = None) -> list[dict]:
    from policyforge.rules import run_rule

    threads = threads or max(2, (os.cpu_count() or 2))
    flat = [(job["id"], pid, name, int(bool(rev))) for job in jobs for pid, name, rev in job["runs"]]
    by_id = {job["id"]: job for job in jobs}

    def one(item):
        jid, pid, name, rev = item
        job = by_id[jid]
        cases = job["case_sets"][name]
        res = run_rule(job["programs"][pid], cases[::-1] if rev else cases, per_case_seconds=0.5, total_seconds=40.0)
        outputs = res.outputs[::-1] if rev else res.outputs
        errors = res.case_errors[::-1] if rev else res.case_errors
        return jid, f"{pid}|{name}|{rev}", {"outputs": outputs, "case_errors": errors, "error": res.error}

    out = {job["id"]: {} for job in jobs}
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for jid, key, value in pool.map(one, flat):
            out[jid][key] = value
    return [{"id": jid, "results": results} for jid, results in out.items()]


def main() -> None:
    jobs = json.load(open(sys.argv[1]))
    started = time.time()
    results = run_job_runs(jobs, int(sys.argv[3]) if len(sys.argv) > 3 else None)
    json.dump({"results": results, "seconds": round(time.time() - started, 2), "cpus": os.cpu_count()},
              open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
