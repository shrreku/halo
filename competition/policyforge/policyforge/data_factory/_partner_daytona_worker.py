"""Standalone C1 verification worker executed inside Daytona sandboxes (or locally in test mode).

Uses only Python stdlib plus `policyforge.rules` so it runs cleanly inside any Daytona sandbox
container with zero third-party dependencies.

    python3 _partner_daytona_worker.py jobs.json out.json [threads]

Input JSON: list of jobs, each:
    {
        "id": str,
        "case_sets": {set_name: [case_dict, ...]},
        "programs": {program_id: source_str},
        "runs": [[program_id, set_name, reverse_bool], ...]
    }

Output JSON:
    {
        "results": [{"id": job_id, "results": {"pid|set|rev": {"outputs": [...], "case_errors": [...], "error": str|None}}}],
        "seconds": float,
        "cpus": int,
        "executions": int
    }
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run_job_runs(jobs: list[dict], threads: int | None = None) -> tuple[list[dict], int]:
    from policyforge.rules import run_rule

    worker_threads = threads or max(2, min(16, os.cpu_count() or 2))
    flat: list[tuple[str, str, str, int]] = [
        (job["id"], pid, set_name, int(bool(rev)))
        for job in jobs
        for pid, set_name, rev in job["runs"]
    ]
    by_id = {job["id"]: job for job in jobs}

    def execute_one(item: tuple[str, str, str, int]) -> tuple[str, str, dict]:
        jid, pid, set_name, rev = item
        job = by_id[jid]
        cases = job["case_sets"][set_name]
        ordered = cases[::-1] if rev else cases
        res = run_rule(job["programs"][pid], ordered, per_case_seconds=0.5, total_seconds=35.0)
        outputs = res.outputs[::-1] if rev else res.outputs
        errors = res.case_errors[::-1] if rev else res.case_errors
        return (
            jid,
            f"{pid}|{set_name}|{rev}",
            {"outputs": outputs, "case_errors": errors, "error": res.error},
        )

    out: dict[str, dict[str, dict]] = {job["id"]: {} for job in jobs}
    if flat:
        with ThreadPoolExecutor(max_workers=worker_threads) as pool:
            for jid, key, value in pool.map(execute_one, flat):
                out[jid][key] = value
    return [{"id": jid, "results": results} for jid, results in out.items()], len(flat)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        print("usage: _partner_daytona_worker.py jobs.json out.json [threads]", file=sys.stderr)
        return 2
    jobs = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    threads = int(args[2]) if len(args) > 2 else None
    started = time.monotonic()
    results, executions = run_job_runs(jobs, threads)
    payload = {
        "results": results,
        "seconds": round(time.monotonic() - started, 3),
        "cpus": os.cpu_count() or 1,
        "executions": executions,
    }
    Path(args[1]).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
