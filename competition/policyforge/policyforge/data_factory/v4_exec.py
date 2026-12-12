"""Execute DATA-V4 verification jobs locally or in parallel Daytona sandboxes, with usage receipts."""

from __future__ import annotations

import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import v4_worker

RULES_DIR = Path(__file__).resolve().parents[1] / "rules"
WORKER = Path(v4_worker.__file__)
REMOTE = "/home/daytona/pf"
# Daytona list price (Dec 2026 pricing page, USD): per vCPU-hour, per GiB-hour of memory. Sandbox size is the default.
VCPU_HOUR, GIB_HOUR = 0.0504, 0.0162
DEFAULT_SANDBOX = (1, 1)  # vCPU, GiB of the default Daytona sandbox; the host reports more CPUs than we are billed for


def run_local(jobs: list[dict], threads: int | None = None) -> tuple[list[dict], dict]:
    started = time.time()
    results = v4_worker.run_job_runs(jobs, threads)
    return results, {"backend": "local", "jobs": len(jobs), "wall_seconds": round(time.time() - started, 2)}


def _chunks(jobs: list[dict], n: int) -> list[list[dict]]:
    weight = lambda j: sum(len(j["case_sets"][name]) for _, name, _ in j["runs"])  # noqa: E731
    bins: list[list[dict]] = [[] for _ in range(n)]
    loads = [0] * n
    for job in sorted(jobs, key=weight, reverse=True):
        i = loads.index(min(loads))
        bins[i].append(job)
        loads[i] += weight(job)
    return [b for b in bins if b]


def run_daytona(jobs: list[dict], sandboxes: int = 4, api_key: str | None = None) -> tuple[list[dict], dict]:
    """Run jobs in `sandboxes` isolated Daytona sandboxes (SDK imported lazily; install it into a separate env)."""
    from daytona import Daytona

    if api_key:
        os.environ["DAYTONA_API_KEY"] = api_key
    client = Daytona()  # v0 platform namespace; SSL_CERT_FILE must point at a CA bundle on macOS
    started = time.time()
    chunks = _chunks(jobs, sandboxes)
    rules_files = {p.name: p.read_bytes() for p in RULES_DIR.glob("*.py")}
    receipts = []

    def one(chunk):
        t0 = time.time()
        sb = client.v0.create(timeout=180)
        try:
            for name, data in rules_files.items():
                sb.fs.upload_file(data, f"{REMOTE}/policyforge/rules/{name}")
            sb.fs.upload_file(b"", f"{REMOTE}/policyforge/__init__.py")
            sb.fs.upload_file(WORKER.read_bytes(), f"{REMOTE}/v4_worker.py")
            sb.fs.upload_file(json.dumps(chunk).encode(), f"{REMOTE}/jobs.json")
            t1 = time.time()
            done = sb.process.exec(f"cd {REMOTE} && PYTHONPATH={REMOTE} python3 v4_worker.py jobs.json out.json",
                                   timeout=3300)
            if done.exit_code:
                raise RuntimeError(f"worker failed: {done.result[-300:]}")
            payload = json.loads(sb.fs.download_file(f"{REMOTE}/out.json"))
            return payload, {"jobs": len(chunk), "sandbox_seconds": round(time.time() - t0, 2),
                             "exec_seconds": round(time.time() - t1, 2), "worker_seconds": payload["seconds"],
                             "cpus": payload["cpus"]}
        finally:
            try:
                client.v0.delete(sb)
            except Exception:  # noqa: BLE001
                pass

    results = []
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        for payload, receipt in pool.map(one, chunks):
            results.extend(payload["results"])
            receipts.append(receipt)
    sandbox_seconds = sum(r["sandbox_seconds"] for r in receipts)
    cost = sum(r["sandbox_seconds"] / 3600 * (DEFAULT_SANDBOX[0] * VCPU_HOUR + DEFAULT_SANDBOX[1] * GIB_HOUR) for r in receipts)
    return results, {"backend": "daytona", "sandboxes": len(receipts), "jobs": len(jobs), "sandbox_receipts": receipts,
                     "wall_seconds": round(time.time() - started, 2), "sandbox_seconds": round(sandbox_seconds, 2),
                     "est_cost_usd_upper_bound": round(cost, 4)}


def run_daytona_subprocess(jobs: list[dict], sandboxes: int, python: str, workdir: Path) -> tuple[list[dict], dict]:
    """Run `run_daytona` in a separate interpreter that has the Daytona SDK (the main venv does not)."""
    import subprocess

    workdir.mkdir(parents=True, exist_ok=True)
    src = workdir / "jobs.json"
    src.write_text(json.dumps(jobs))
    env = {**os.environ, "SSL_CERT_FILE": os.environ.get("SSL_CERT_FILE", "/etc/ssl/cert.pem"),
           "REQUESTS_CA_BUNDLE": os.environ.get("REQUESTS_CA_BUNDLE", "/etc/ssl/cert.pem"),
           "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    done = subprocess.run([python, "-m", "policyforge.data_factory.v4_exec", str(src), str(workdir / "out.json"),
                           str(sandboxes)], capture_output=True, text=True, env=env, timeout=3600)
    if done.returncode:
        raise RuntimeError("daytona run failed: " + (done.stderr or done.stdout)[-400:])
    payload = json.loads((workdir / "out.json").read_text())
    return payload["results"], payload["receipt"]


if __name__ == "__main__":
    import sys

    _jobs = json.loads(Path(sys.argv[1]).read_text())
    _key = None
    for _line in (Path(os.environ.get("PF_ENV_FILE", "")) if os.environ.get("PF_ENV_FILE") else Path("/nonexistent")
                  ).read_text().splitlines() if os.environ.get("PF_ENV_FILE") else []:
        if _line.startswith("DAYTONA_API_KEY="):
            _key = _line.split("=", 1)[1].strip().strip("\"'")
    _results, _receipt = run_daytona(_jobs, int(sys.argv[3]), _key)
    Path(sys.argv[2]).write_text(json.dumps({"results": _results, "receipt": _receipt}))
