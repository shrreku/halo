#!/usr/bin/env python3
"""Read-only Colab dispatch and per-filesystem staging checks. Never starts a job.

An empty list of holds describes one observation. It does not reserve capacity.
The disk subcommand runs standalone on a VM before any large download or merge.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path


def positive(value: float) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def disk_fits(free_bytes: int, additions: list[float], margin_gib: float) -> bool:
    if not additions or not all(positive(x) for x in [*additions, margin_gib]):
        raise ValueError("Use finite, positive GiB estimates for additions and margin")
    return free_bytes >= math.ceil(math.fsum([*additions, margin_gib]) * 2**30)


def inspect_accounts(root: Path, account: str | None, cap: float) -> dict:
    if not positive(cap):
        raise ValueError("Pass a positive, finite CU cap")
    if not (root / ".git").is_dir() or not (root / "control/ledger.jsonl").is_file():
        raise ValueError("Run from the canonical project checkout with its live ledger")
    from control import ctl
    from policyforge.infra import colab_cli

    if ctl.ROOT.resolve() != (root / "control").resolve():
        raise ValueError("Control directory does not match this checkout")
    configured = colab_cli.configured_accounts(repo_root=root)
    if account and account not in configured:
        raise ValueError("Requested account is not configured")
    targets = (account,) if account else configured
    status = colab_cli.query_status(accounts=targets)
    budget = ctl.load_budget()
    rows = {}
    for name in targets:
        provider = colab_cli.resolve_budget_provider(name, repo_root=root)
        state = ctl.provider_state(budget, provider)
        info = status["accounts"].get(name, {})
        holds = []
        if state["reserved"] != 0:
            holds.append("open_reservation")
        if not positive(state["available"]) or state["available"] < cap:
            holds.append("budget")
        live = info.get("balance_cu")
        count = info.get("active_assignments")
        rate = info.get("usage_rate_per_hr")
        sessions = info.get("sessions")
        if (info.get("ok") is not True or type(count) is not int or count < 0
                or type(rate) not in (float, int) or not math.isfinite(rate) or rate < 0
                or not isinstance(sessions, list) or type(info.get("active")) is not bool):
            holds.append("unknown_status")
        elif count or rate or sessions or info["active"]:
            holds.append("active_session_or_usage")
        if not positive(live) or live < cap:
            holds.append("balance")
        rows[name] = {"holds": holds, "provider": provider, "available_cu": state["available"],
                      "reserved_cu": state["reserved"], "balance_cu": live if positive(live) else None}
    return {"checked_at": status["checked_at"], "cap_cu": cap, "accounts": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    accounts = sub.add_parser("accounts", help="read live usage and ledger, no allocation")
    accounts.add_argument("--account", help="default checks every configured profile")
    accounts.add_argument("--max-cu", type=float, required=True)
    accounts.add_argument("--gpu", help="with --timeout, verify worst-case CU including teardown")
    accounts.add_argument("--timeout", type=int)
    disk = sub.add_parser("disk", help="check the target filesystem inside the runtime")
    disk.add_argument("--path", type=Path, required=True)
    disk.add_argument("--add-gib", type=float, nargs="+", required=True,
                      help="additional simultaneous footprints on this volume")
    disk.add_argument("--margin-gib", type=float, required=True)
    args = parser.parse_args()
    if args.command == "disk":
        free = shutil.disk_usage(args.path).free
        fits = disk_fits(free, args.add_gib, args.margin_gib)
        print(json.dumps({"free_gib": round(free / 2**30, 2), "fits": fits}))
        return 0 if fits else 1

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    if (args.gpu is None) != (args.timeout is None):
        parser.error("Supply --gpu and --timeout together")
    if args.gpu is not None:
        from policyforge.infra.colab_cli import enforce_conservative_cu_cap

        enforce_conservative_cu_cap(args.gpu, args.timeout, args.max_cu)
    report = inspect_accounts(root, args.account, args.max_cu)
    print(json.dumps(report, indent=2, allow_nan=False))
    rows = report["accounts"].values()
    return 0 if rows and all(not r["holds"] for r in rows) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        # Provider and credential diagnostics can include private identifiers.
        print(f"Readiness unknown ({type(exc).__name__}). Hold dispatch.", file=sys.stderr)
        sys.exit(2)
