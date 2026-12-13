"""Check the final Halo branch before release. Run from any checkout with --repo."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

MARKER = "TODO" + "-FINAL"
MACHINE_PATH = re.compile(rb"(?:(?<![\w/])|(?<=file://))/(?:mnt[/]pf|Users|home|root)(?=/|[^\w.-]|$)")

# These exact source lines contain sandbox paths, scanner patterns, or documentation examples.
# Match the submitted path and whole line so a new path in the same file still fails.
PUBLIC_PATH_LINES = {
    "competition/policyforge/policyforge/data_factory/partner_pipeline.py": {
        "8bd0572fe2fafeab5ae98526be34ab647a1ed3b255edb2e110b054c461fc3d3f",
        "c9eb5a96d61d622ba6373b707e8c3fa6b6920015774aa7844b02cc6adfc2a069",
    },
    "competition/policyforge/policyforge/data_factory/v4_exec.py": {
        "6ca974d7bb6d11c6219119320e010aa0ba5b8f2b90a8a090d7a1dce45704c090",
    },
    "competition/policyforge/policyforge/rsi/sim.py": {
        "39d87cede113bac9d9d6024c6f03dce90526e5d564cafb38c0cc471444d3a27f",
        "cb32856eff3d70fde0c26e97949c31e58664c3764ed83097367fe05ddd1f1d52",
        "44f814e19f725f29cf6420ad807d602143856be9f2e421608f8b25f13ff5d175",
    },
    "competition/policyforge/scripts/scrub_trajectories.py": {
        "1ab18f2ff8a3a54a115e4b07b163ba2ccec697f71eca086aaebdca8726b804c4",
        "3365cfd0b07458c7a7c33264af3c46e042c9dd219813bbc6fccf8ebb7c3e491e",
        "7c9e40318d6d45db9c4cf908a0aef9557a0995b2b78f2f2bb44c12113a85fbef",
    },
}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def check_files(paths, manifest):
    errors = []
    data = manifest.read_bytes()
    repo = manifest.parent.parent
    if re.findall(rb"(?m)^final_review:[ \t]*([^\r\n#]*?)[ \t]*(?:#.*)?$", data) != [b"true"]:
        errors.append(f"{manifest}: final_review must be true")
    for file in paths:
        if file.is_symlink():
            errors.append(f"{file}: symlink in submission")
            continue
        allowed_path_lines = PUBLIC_PATH_LINES.get(file.relative_to(repo).as_posix(), ())
        for number, line in enumerate(file.read_bytes().splitlines(), 1):
            if MARKER.encode() in line:
                errors.append(f"{file}:{number}: unresolved placeholder")
            if MACHINE_PATH.search(line) and hashlib.sha256(line).hexdigest() not in allowed_path_lines:
                errors.append(f"{file}:{number}: absolute machine path")
    return errors


# Gitleaks flags these public values as generic API keys. Match the exact source line,
# path, and rule so a changed digest or credential still gets scanned.
PUBLIC_LINES = {
    ("competition/policyforge/policyforge/train/sft_data.py",
     "9572ce5c9545c9ee94376271f373153d723040d3e10054dc71b99bee2ae3d949"),
    ("agent-docs/optimization/reference-benchmarks.md",
     "b7cd54e23c85f2289600d2f884d45d811e3eb6a2b8e99f6ee88bea2d3a0fc197"),
    # tokenizer_sha256 matched the pinned Ministral tokenizer.json at model_revision.
    ("competition/policyforge/configs/mixes/v5_ministral_smpo.yaml",
     "4adb3bae3f1246c7c3553681680a2a8d7d7e1bbea6ba414cfbd06ae8f37e5561"),
}


def scan_secrets(repo, paths, base):
    if not shutil.which("gitleaks"):
        raise ValueError("gitleaks is required")
    findings = []
    with tempfile.TemporaryDirectory(prefix="pf-release-scan-") as temp:
        root = Path(temp)
        empty = root / "empty"
        empty.touch()
        staged = root / "files"
        staged.mkdir()
        report = root / "report.json"
        for path in paths:
            target = staged / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if not (repo / path).is_symlink():
                shutil.copyfile(repo / path, target)
        opts = ["--redact=100", "--no-banner", "--ignore-gitleaks-allow", "--exit-code", "23",
                "--gitleaks-ignore-path", str(empty), "--log-level", "error",
                "--report-format", "json", "--report-path", str(report)]
        env = {key: value for key, value in os.environ.items() if not key.startswith("GITLEAKS_CONFIG")}
        for scope, args in (("dir", [str(staged)]), ("git", [f"--log-opts={base}..HEAD", str(repo)])):
            scan = subprocess.run(["gitleaks", scope, *opts, *args], cwd=root, env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if scan.returncode not in (0, 23) or not report.is_file():
                raise ValueError(f"gitleaks {scope} scan failed with exit {scan.returncode}")
            rows = json.loads(report.read_text() or "[]")
            if scan.returncode == 23 and not rows:
                raise ValueError(f"gitleaks {scope} found a secret without a report")
            for row in rows:
                path = Path(row["File"])
                if scope == "dir" and path.is_absolute():
                    path = path.relative_to(staged)
                rule, line = row["RuleID"], row["StartLine"]
                if rule == "generic-api-key" and any(path.as_posix() == item[0] for item in PUBLIC_LINES):
                    data = ((staged / path).read_bytes() if scope == "dir" else
                            git(repo, "show", f"{row['Commit']}:{path.as_posix()}"))
                    checksum = hashlib.sha256(data.splitlines()[line - 1]).hexdigest()
                    if (path.as_posix(), checksum) in PUBLIC_LINES:
                        continue
                findings.append(f"{path}:{line}: gitleaks {rule} ({scope})")
            report.unlink()
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    repo = parser.parse_args().repo.resolve()
    manifest = repo / "competition/submission.yaml"
    try:
        raw = manifest.read_bytes()
        bases = re.findall(rb'(?m)^base_commit:\s*"([0-9a-f]{40})"\s*$', raw)
        if len(bases) != 1:
            raise ValueError("manifest must have one quoted Halo base_commit")
        base = bases[0].decode()
        tracked = set(os.fsdecode(git(repo, "ls-files", "-z")).rstrip("\0").split("\0"))
        changed = set(os.fsdecode(git(repo, "diff", "--name-only", "-z", base)).rstrip("\0").split("\0"))
        paths = sorted(path for path in tracked if path in changed or path.startswith("competition/"))
        # Halo's own Docker examples use conventional container paths. PolicyForge
        # uses this manifest and its competition tree as the portable submission.
        errors = check_files([repo / path for path in paths if path.startswith("competition/")], manifest)
        errors.extend(scan_secrets(repo, paths, base))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    for error in errors:
        print(error)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
