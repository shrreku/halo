"""Oracle-free Minimum Bayes Risk Execution Consensus (MBR-exec) for PolicyForge.

Given ONLY a policy's public `compiler_view` (`policy`, `fields`, `outputs`) and N candidate
compiled responses, MBR-exec:
  1. Synthesizes M deterministic, schema-valid unlabeled probe inputs from `fields`
     (enriched with any numeric literals in `policy`).
  2. Executes every valid candidate program on the M probes via `policyforge.rules.sandbox.run_rule`.
  3. Computes the pairwise behavioral agreement matrix A_ij over executable candidates
     (scoring non-executable candidates 0).
  4. Selects the consensus medoid maximizing mean agreement with other executable candidates,
     breaking ties by exact-agreement cluster size and then earliest candidate index.

Ground-truth answers, evaluation pairs, and reference code are NEVER accessed during selection.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import hashlib
import itertools
import json
import math
from pathlib import Path
from random import Random
import re
from typing import Any

from policyforge.eval.b1 import admissible, prepare_amendment, score_prepared, summarize
from policyforge.eval.compile import extract_program
from policyforge.rules.sandbox import RuleResult, run_rule
from policyforge.rules.scoring import same_output
from policyforge.world.types import Amendment, Field, PolicyVersion

DEFAULT_NUM_PROBES = 64
MAX_HINT_MAGNITUDE = 1_000_000.0
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")

UNIT_INT_BOUNDARIES: dict[str, tuple[int, ...]] = {
    "cents": (0, 1, 50, 99, 100, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000),
    "days": (0, 1, 3, 7, 14, 15, 30, 31, 45, 60, 90, 180, 365),
    "hours": (0, 1, 6, 12, 24, 48, 72, 120, 168, 240, 360, 720),
    "minutes": (0, 1, 5, 15, 30, 45, 60, 90, 120, 180, 360, 1440),
    "months": (0, 1, 2, 3, 6, 12, 18, 24, 36, 60),
    "years": (0, 1, 2, 5, 10, 16, 18, 21, 30, 65),
    "usd": (0, 1, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
    "eur": (0, 1, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
    "dollars": (0, 1, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
    "kg": (0, 1, 5, 10, 15, 20, 23, 25, 30, 32, 50, 70, 100),
    "lb": (0, 1, 5, 10, 20, 30, 50, 70, 100, 150),
    "km": (0, 1, 5, 10, 25, 50, 100, 250, 500, 1000),
    "centimeters": (0, 1, 10, 30, 50, 100, 150, 200, 300),
    "wh": (0, 1, 50, 100, 160, 300, 500, 1000, 2000),
    "gb": (0, 1, 5, 10, 25, 50, 100, 250, 500, 1000),
    "pages": (0, 1, 5, 10, 20, 50, 100, 250, 500),
    "pallets": (0, 1, 2, 4, 8, 10, 20, 50),
    "people": (0, 1, 2, 4, 6, 10, 15, 25, 50, 100),
    "sheets": (0, 1, 10, 25, 50, 100, 250, 500, 1000),
    "litres": (0, 1, 5, 10, 20, 50, 100, 250, 500),
}
GENERIC_INT_BOUNDARIES: tuple[int, ...] = (0, 1, 2, 5, 7, 10, 14, 15, 20, 25, 30, 50, 60, 100, 250, 500, 1000, 5000)
GENERIC_FLOAT_BOUNDARIES: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.5, 5.0, 9.99, 10.0, 10.01, 25.0, 50.0, 99.99, 100.0, 250.0, 500.0, 1000.0,
)
GENERIC_STR_VALUES: tuple[str, ...] = ("", "a", "standard", "premium", "vip", "none", "test", "other")


@dataclass
class MBRResult:
    """Result of oracle-free MBR-exec consensus selection over N candidate responses."""

    selected_index: int | None
    selected_candidate: str | None
    selected_program: str | None
    mean_agreements: list[float]
    cluster_sizes: list[int]
    executable: list[bool]
    agreement_matrix: list[list[float]]
    num_executable: int
    num_probes: int
    probes: list[dict[str, Any]]
    errors: list[str | None] = field(default_factory=list)


def _to_compiler_view(version: PolicyVersion | Mapping[str, Any]) -> dict[str, Any]:
    """Extract ONLY the public compiler view (`policy`, `fields`, `outputs`). Never reads `reference`."""
    if isinstance(version, PolicyVersion):
        return version.compiler_view()
    if not isinstance(version, Mapping):
        raise TypeError("version must be a PolicyVersion or a compiler_view mapping")
    raw_fields = version.get("fields")
    if raw_fields is None and "schema" in version:
        raw_fields = version["schema"]
    if raw_fields is None:
        raise ValueError("compiler_view must contain 'fields'")
    fields: list[dict[str, Any]] = []
    for item in raw_fields:
        if isinstance(item, Field):
            fields.append(asdict(item))
        elif isinstance(item, Mapping):
            fields.append({
                "name": item["name"],
                "type": item["type"],
                "description": item.get("description", ""),
                "values": list(item["values"]) if item.get("values") is not None else None,
                "unit": item.get("unit"),
            })
        else:
            raise TypeError(f"unsupported field specification: {type(item).__name__}")
    outputs = list(version.get("outputs", []))
    policy = str(version.get("policy", version.get("text", "")))
    return {"policy": policy, "fields": fields, "outputs": outputs}


def _extract_numeric_hints(text: str) -> list[float]:
    if not text:
        return []
    hints: list[float] = []
    seen: set[float] = set()
    for match in NUMBER_RE.findall(text):
        try:
            value = float(match)
        except ValueError:
            continue
        if not math.isfinite(value) or abs(value) > MAX_HINT_MAGNITUDE:
            continue
        if value not in seen:
            seen.add(value)
            hints.append(value)
    return hints


def _dedupe_preserve(values: Sequence[Any]) -> list[Any]:
    seen: set[tuple[type, Any]] = set()
    out: list[Any] = []
    for value in values:
        key = (type(value), value)
        if key not in seen:
            seen.add(key)
            out.append(value)
    return out


def _int_pool(field_spec: Mapping[str, Any], policy_hints: Sequence[float]) -> tuple[list[int], list[int]]:
    """Return (non_negative_boundaries, negative_edges) for an int field."""
    unit = (field_spec.get("unit") or "").strip().lower()
    base = list(UNIT_INT_BOUNDARIES.get(unit, GENERIC_INT_BOUNDARIES))
    desc_hints = _extract_numeric_hints(str(field_spec.get("description", "")))
    extra: list[int] = []
    for raw in (*desc_hints, *policy_hints):
        n = int(round(raw))
        for candidate in (n - 1, n, n + 1):
            if candidate >= 0:
                extra.append(candidate)
        if unit == "hours" and 0 < n <= 60:
            converted = n * 24
            extra.extend((converted - 1, converted, converted + 1))
        elif unit == "minutes" and 0 < n <= 24:
            converted = n * 60
            extra.extend((converted - 1, converted, converted + 1))
        elif unit == "cents" and 0 < n <= 2000:
            converted = n * 100
            extra.extend((converted - 1, converted, converted + 1))
    non_neg = _dedupe_preserve([0, 1, *extra, *base])
    negatives = [-1, -5]
    return non_neg, negatives


def _float_pool(field_spec: Mapping[str, Any], policy_hints: Sequence[float]) -> tuple[list[float], list[float]]:
    """Return (non_negative_boundaries, negative_edges) for a float field."""
    unit = (field_spec.get("unit") or "").strip().lower()
    unit_ints = [float(v) for v in UNIT_INT_BOUNDARIES.get(unit, ())]
    desc_hints = _extract_numeric_hints(str(field_spec.get("description", "")))
    extra: list[float] = []
    for raw in (*desc_hints, *policy_hints):
        for delta in (-0.5, 0.0, 0.5):
            candidate = round(raw + delta, 4)
            if candidate >= 0.0:
                extra.append(float(candidate))
    non_neg = _dedupe_preserve([0.0, 0.5, 1.0, *extra, *unit_ints, *GENERIC_FLOAT_BOUNDARIES])
    negatives = [-1.0, -0.5]
    return non_neg, negatives


def _str_pool(field_spec: Mapping[str, Any]) -> list[str]:
    values = field_spec.get("values")
    if values:
        return _dedupe_preserve([str(v) for v in values] + ["", "other"])
    quoted = re.findall(r"['\"]([A-Za-z0-9_\- ]{1,24})['\"]", str(field_spec.get("description", "")))
    return _dedupe_preserve([*GENERIC_STR_VALUES, *quoted])


def _random_open_value(
    field_spec: Mapping[str, Any],
    rng: Random,
    int_pools: Mapping[str, tuple[list[int], list[int]]],
    float_pools: Mapping[str, tuple[list[float], list[float]]],
    str_pools: Mapping[str, list[str]],
) -> Any:
    ftype = field_spec["type"]
    name = field_spec["name"]
    if ftype == "int":
        non_neg, negatives = int_pools[name]
        roll = rng.random()
        if roll < 0.55:
            return rng.choice(non_neg)
        if roll < 0.65:
            return rng.choice(negatives)
        max_hint = max(non_neg) if non_neg else 100
        upper = max(20, min(max_hint * 2, 100_000))
        return rng.randint(0, upper)
    if ftype == "float":
        non_neg, negatives = float_pools[name]
        roll = rng.random()
        if roll < 0.55:
            return rng.choice(non_neg)
        if roll < 0.65:
            return rng.choice(negatives)
        max_hint = max(non_neg) if non_neg else 100.0
        upper = max(20.0, min(max_hint * 2.0, 100_000.0))
        return round(rng.uniform(0.0, upper), 2)
    if ftype == "str":
        pool = str_pools[name]
        return rng.choice(pool)
    return 0


def _probe_key(case: Mapping[str, Any], names: Sequence[str]) -> tuple[tuple[type, Any], ...]:
    return tuple((type(case[name]), case[name]) for name in names)


def synthesize_probes(
    version: PolicyVersion | Mapping[str, Any],
    num_probes: int = DEFAULT_NUM_PROBES,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Synthesize deterministic, unlabeled schema-valid probe inputs from `compiler_view`.

    Covers combinations of enum/bool fields, zero/negative/edge numeric values, domain boundaries,
    and seeded random draws. If all fields are finite (`bool`/`enum`) and the Cartesian product
    size is at most `num_probes`, returns the exact exhaustive combination set.
    """
    if num_probes <= 0:
        return []
    view = _to_compiler_view(version)
    fields = view["fields"]
    if not fields:
        return [{}]

    rng = Random(seed)
    names = [f["name"] for f in fields]
    policy_hints = _extract_numeric_hints(view.get("policy", ""))

    discrete_fields: list[dict[str, Any]] = []
    discrete_domains: list[list[Any]] = []
    open_fields: list[dict[str, Any]] = []
    int_pools: dict[str, tuple[list[int], list[int]]] = {}
    float_pools: dict[str, tuple[list[float], list[float]]] = {}
    str_pools: dict[str, list[str]] = {}

    for f in fields:
        ftype = f["type"]
        if ftype == "bool":
            discrete_fields.append(f)
            discrete_domains.append([False, True])
        elif ftype == "enum":
            vals = list(f["values"]) if f.get("values") else ["unknown"]
            discrete_fields.append(f)
            discrete_domains.append(vals)
        elif ftype == "int":
            open_fields.append(f)
            int_pools[f["name"]] = _int_pool(f, policy_hints)
        elif ftype == "float":
            open_fields.append(f)
            float_pools[f["name"]] = _float_pool(f, policy_hints)
        elif ftype == "str":
            open_fields.append(f)
            str_pools[f["name"]] = _str_pool(f)
        else:
            open_fields.append({**f, "type": "int"})
            int_pools[f["name"]] = _int_pool(f, policy_hints)

    # Purely finite schema: enumerate exhaustively if small enough.
    finite_total = 1
    for dom in discrete_domains:
        finite_total *= len(dom)
        if finite_total > 4096:
            break

    if not open_fields:
        if finite_total <= num_probes:
            return [
                {f["name"]: val for f, val in zip(discrete_fields, combo, strict=True)}
                for combo in itertools.product(*discrete_domains)
            ]
        probes: list[dict[str, Any]] = []
        seen: set[tuple[tuple[type, Any], ...]] = set()
        if finite_total <= 4096:
            all_combos = list(itertools.product(*discrete_domains))
            rng.shuffle(all_combos)
            for combo in all_combos[:num_probes]:
                probes.append({f["name"]: val for f, val in zip(discrete_fields, combo, strict=True)})
            return probes
        attempts = 0
        while len(probes) < num_probes and attempts < num_probes * 20:
            attempts += 1
            case = {f["name"]: rng.choice(dom) for f, dom in zip(discrete_fields, discrete_domains, strict=True)}
            key = _probe_key(case, names)
            if key not in seen:
                seen.add(key)
                probes.append(case)
        return probes

    # Build discrete combination pool for structured sweeps.
    if discrete_fields:
        if finite_total <= 256:
            discrete_combos = [
                {f["name"]: val for f, val in zip(discrete_fields, combo, strict=True)}
                for combo in itertools.product(*discrete_domains)
            ]
        else:
            discrete_combos = [
                {f["name"]: rng.choice(dom) for f, dom in zip(discrete_fields, discrete_domains, strict=True)}
                for _ in range(min(num_probes, 64))
            ]
    else:
        discrete_combos = [{}]

    probes = []
    seen = set()

    def _add(case: Mapping[str, Any]) -> bool:
        ordered = {name: case[name] for name in names}
        key = _probe_key(ordered, names)
        if key in seen:
            return False
        seen.add(key)
        probes.append(ordered)
        return True

    def _baseline_open(index: int) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for f in open_fields:
            name, ftype = f["name"], f["type"]
            if ftype == "int":
                pool = int_pools[name][0]
                values[name] = pool[index % len(pool)]
            elif ftype == "float":
                pool = float_pools[name][0]
                values[name] = pool[index % len(pool)]
            else:
                pool = str_pools[name]
                values[name] = pool[index % len(pool)]
        return values

    # Phase 1: Cover discrete enum/bool combinations paired with boundary open values.
    phase1_limit = min(len(discrete_combos), max(len(discrete_combos), num_probes // 2))
    phase1_limit = min(phase1_limit, max(1, num_probes - len(open_fields) * 2)) if num_probes > len(open_fields) * 2 else num_probes
    for idx, combo in enumerate(discrete_combos[:phase1_limit]):
        if len(probes) >= num_probes:
            break
        case = {**combo, **_baseline_open(idx)}
        _add(case)

    # Phase 2: Explicit boundary & edge sweep (including 0, negative, and unit/policy edges) per open field.
    phase2_budget = max(len(open_fields) * 3, (3 * num_probes) // 4)
    for field_idx, f in enumerate(open_fields):
        if len(probes) >= min(num_probes, phase2_budget):
            break
        name, ftype = f["name"], f["type"]
        if ftype == "int":
            non_neg, negatives = int_pools[name]
            sweep_values: list[Any] = [0, negatives[0], 1, *non_neg[2:8], negatives[-1]]
        elif ftype == "float":
            non_neg, negatives = float_pools[name]
            sweep_values = [0.0, negatives[0], 0.5, 1.0, *non_neg[3:8], negatives[-1]]
        else:
            sweep_values = list(str_pools[name][:6])

        for step, val in enumerate(sweep_values):
            if len(probes) >= num_probes:
                break
            combo = discrete_combos[(field_idx + step) % len(discrete_combos)]
            case = {**combo, **_baseline_open(step + field_idx)}
            case[name] = val
            _add(case)

    # Phase 3: Seeded random schema-valid draws up to num_probes.
    attempts = 0
    while len(probes) < num_probes and attempts < num_probes * 30:
        attempts += 1
        case: dict[str, Any] = {}
        for f, dom in zip(discrete_fields, discrete_domains, strict=True):
            case[f["name"]] = rng.choice(dom)
        for f in open_fields:
            case[f["name"]] = _random_open_value(f, rng, int_pools, float_pools, str_pools)
        _add(case)

    # If domain was still tiny (e.g. only str with short pool), pad deterministically if needed.
    pad_idx = 0
    while len(probes) < num_probes and probes:
        probes.append(dict(probes[pad_idx % len(probes)]))
        pad_idx += 1

    return probes[:num_probes]


def _normalize_candidate(candidate: str | None) -> str | None:
    if candidate is None or not isinstance(candidate, str) or not candidate.strip():
        return None
    extracted = extract_program(candidate)
    if extracted is not None:
        return extracted
    # Allow already-extracted raw Python source (no markdown fences at all) defining decide(case).
    if "```" not in candidate and "def decide" in candidate:
        return candidate.strip()
    return None


def _traces_exact_match(left: Sequence[Any], right: Sequence[Any]) -> bool:
    for a, b in zip(left, right, strict=True):
        if a is None and b is None:
            continue
        if not same_output(a, b):
            return False
    return True


def select_mbr_exec(
    version: PolicyVersion | Mapping[str, Any],
    candidates: Sequence[str | None],
    seed: int = 0,
    num_probes: int = DEFAULT_NUM_PROBES,
    *,
    per_case_seconds: float = 0.5,
    total_seconds: float = 20.0,
) -> MBRResult:
    """Select the consensus medoid candidate via oracle-free execution agreement.

    Never sees ground truth, reference code, or evaluation pairs. Uses ONLY `compiler_view`.
    """
    view = _to_compiler_view(version)
    allowed_outputs = view["outputs"]
    probes = synthesize_probes(view, num_probes=num_probes, seed=seed)
    n = len(candidates)
    m = len(probes)

    if n == 0:
        return MBRResult(
            selected_index=None,
            selected_candidate=None,
            selected_program=None,
            mean_agreements=[],
            cluster_sizes=[],
            executable=[],
            agreement_matrix=[],
            num_executable=0,
            num_probes=m,
            probes=probes,
            errors=[],
        )

    programs = [_normalize_candidate(cand) for cand in candidates]
    exec_cache: dict[str, RuleResult] = {}
    cleaned_outputs: list[list[Any]] = []
    executable: list[bool] = []
    errors: list[str | None] = []

    for source in programs:
        if source is None:
            cleaned_outputs.append([None] * m)
            executable.append(False)
            errors.append("missing program")
            continue
        result = exec_cache.get(source)
        if result is None:
            try:
                result = run_rule(source, probes, per_case_seconds=per_case_seconds, total_seconds=total_seconds)
            except (RecursionError, UnicodeError) as error:
                reason = f"invalid program: {type(error).__name__}"
                result = RuleResult(ok=False, outputs=[None] * m, case_errors=[reason] * m, error=reason)
            exec_cache[source] = result
        if not result.ok:
            cleaned_outputs.append([None] * m)
            executable.append(False)
            errors.append(result.error or "execution failed")
            continue
        cleaned = [
            val if (err is None and admissible(val, allowed_outputs)) else None
            for val, err in zip(result.outputs, result.case_errors, strict=True)
        ]
        has_valid = (m == 0) or any(val is not None for val in cleaned)
        cleaned_outputs.append(cleaned)
        executable.append(has_valid)
        errors.append(None if has_valid else "no valid probe outputs")

    exec_indices = [idx for idx, ok in enumerate(executable) if ok]
    agreement_matrix: list[list[float]] = [[0.0] * n for _ in range(n)]

    for i in exec_indices:
        for j in exec_indices:
            if j < i:
                agreement_matrix[i][j] = agreement_matrix[j][i]
                continue
            if m == 0:
                score = 1.0
            else:
                hits = sum(
                    1 for a, b in zip(cleaned_outputs[i], cleaned_outputs[j], strict=True)
                    if same_output(a, b)
                )
                score = hits / m
            agreement_matrix[i][j] = score
            agreement_matrix[j][i] = score

    mean_agreements = [0.0] * n
    cluster_sizes = [0] * n
    num_exec = len(exec_indices)

    for i in exec_indices:
        if num_exec == 1:
            mean_agreements[i] = agreement_matrix[i][i]
        else:
            mean_agreements[i] = sum(agreement_matrix[i][j] for j in exec_indices if j != i) / (num_exec - 1)
        cluster_sizes[i] = sum(
            1 for j in exec_indices if _traces_exact_match(cleaned_outputs[i], cleaned_outputs[j])
        )

    if not exec_indices:
        selected_index = None
        selected_candidate = None
        selected_program = None
    else:
        selected_index = max(
            exec_indices,
            key=lambda idx: (round(mean_agreements[idx], 12), cluster_sizes[idx], -idx),
        )
        selected_candidate = candidates[selected_index]
        selected_program = programs[selected_index]

    return MBRResult(
        selected_index=selected_index,
        selected_candidate=selected_candidate,
        selected_program=selected_program,
        mean_agreements=mean_agreements,
        cluster_sizes=cluster_sizes,
        executable=executable,
        agreement_matrix=agreement_matrix,
        num_executable=num_exec,
        num_probes=m,
        probes=probes,
        errors=errors,
    )


def _extract_candidate_texts(raw_items: Sequence[Any]) -> list[str]:
    texts: list[str] = []
    for item in raw_items:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, Mapping) and "text" in item:
            texts.append(str(item["text"]))
        else:
            raise ValueError(f"unsupported sample entry: {type(item).__name__}")
    return texts


def _load_samples_index(samples_path: Path) -> dict[str, dict[str, list[str]]]:
    """Load K-sample rollouts from JSONL into `{amendment_id: {'old': [...], 'new': [...]}}`."""
    index: dict[str, dict[str, list[str]]] = {}
    with Path(samples_path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "old" in row and "new" in row and ("id" in row or "amendment_id" in row):
                aid = str(row.get("id") or row["amendment_id"])
                index.setdefault(aid, {})["old"] = _extract_candidate_texts(row["old"])
                index[aid]["new"] = _extract_candidate_texts(row["new"])
                continue
            if "amendment_id" in row and "version" in row:
                aid = str(row["amendment_id"])
                version = str(row["version"])
            elif "group_id" in row and "#" in str(row["group_id"]):
                aid, version = str(row["group_id"]).rsplit("#", 1)
            else:
                raise ValueError(f"{samples_path}:{line_no}: expected group_id '<id>#<old|new>' or amendment_id/version")
            if version not in ("old", "new"):
                raise ValueError(f"{samples_path}:{line_no}: unsupported version {version!r}")
            raw_list = row.get("samples")
            if raw_list is None:
                raw_list = row.get("completions")
            if raw_list is None:
                raw_list = row.get("candidates")
            if raw_list is None:
                raise ValueError(f"{samples_path}:{line_no}: missing samples/completions/candidates list")
            index.setdefault(aid, {})[version] = _extract_candidate_texts(raw_list)
    return index


def _load_amendments(amendments_path: Path) -> list:
    prepared = []
    with Path(amendments_path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            amendment = Amendment.from_dict(raw)
            prepared.append(prepare_amendment(amendment, raw.get("stability_cases", [])))
    if not prepared:
        raise ValueError(f"{amendments_path}: no amendments found")
    return prepared


def _load_greedy_summary(greedy_predictions_path: Path, matched_ids: set[str]) -> dict[str, Any]:
    rows = []
    with Path(greedy_predictions_path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("benchmark") == "b6":
                continue
            if row.get("id") in matched_ids:
                rows.append(row)
    return summarize(rows)


def _version_probe_seed(base_seed: int, amendment_id: str, version_name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{amendment_id}:{version_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _default_ks(k: int) -> list[int]:
    if k < 1:
        raise ValueError("k must be at least 1")
    ladder = [n for n in (1, 4, 8) if n <= k]
    if k not in ladder:
        ladder.append(k)
    return sorted(set(ladder))


def score_mbr_from_samples(
    amendments_path: Path | str,
    samples_path: Path | str,
    k: int = 8,
    *,
    seed: int = 0,
    num_probes: int = DEFAULT_NUM_PROBES,
    ks: Sequence[int] | None = None,
    greedy_predictions_path: Path | str | None = None,
) -> dict[str, Any]:
    """Score `pass@1` (k=1) and `MBR-exec@k` test-time scaling on saved K-sample rollouts.

    Selection at every budget `n` uses ONLY `select_mbr_exec(version, cands[:n])` (100% oracle-free).
    Ground-truth B1 evaluation is performed strictly AFTER candidate selection.
    """
    budget_ladder = sorted(set(ks)) if ks is not None else _default_ks(k)
    if not budget_ladder or any(n < 1 for n in budget_ladder):
        raise ValueError("all budgets in ks must be >= 1")
    max_k = max(budget_ladder)

    prepared_items = _load_amendments(Path(amendments_path))
    samples_index = _load_samples_index(Path(samples_path))

    matched = [
        item for item in prepared_items
        if item.amendment.id in samples_index
        and "old" in samples_index[item.amendment.id]
        and "new" in samples_index[item.amendment.id]
    ]
    if not matched:
        raise ValueError("no amendments matched between amendments_path and samples_path")

    rows_by_k: dict[int, list[dict[str, Any]]] = {n: [] for n in budget_ladder}
    for item in matched:
        aid = item.amendment.id
        ver_samples = samples_index[aid]
        for version_name in ("old", "new"):
            if len(ver_samples[version_name]) < max_k:
                raise ValueError(
                    f"{aid}#{version_name}: has {len(ver_samples[version_name])} samples, fewer than k={max_k}"
                )

        # Pre-extract submissions for each budget n using identical per-version probe seeds.
        for n in budget_ladder:
            submissions: dict[str, str | None] = {}
            for version_name in ("old", "new"):
                version_obj = getattr(item.amendment, version_name)
                cands = ver_samples[version_name][:n]
                if n == 1:
                    submissions[version_name] = _normalize_candidate(cands[0])
                else:
                    vseed = _version_probe_seed(seed, aid, version_name)
                    mbr = select_mbr_exec(version_obj, cands, seed=vseed, num_probes=num_probes)
                    submissions[version_name] = mbr.selected_program
            row = score_prepared(item, None, seed, submissions=submissions)
            rows_by_k[n].append(row)

    results = {str(n): summarize(rows_by_k[n]) for n in budget_ladder}
    report: dict[str, Any] = {
        "amendments_path": str(amendments_path),
        "samples_path": str(samples_path),
        "total_amendments": len(prepared_items),
        "matched_amendments": len(matched),
        "k": max_k,
        "ks": budget_ladder,
        "seed": seed,
        "num_probes": num_probes,
        "results": results,
    }
    if greedy_predictions_path is not None:
        matched_ids = {item.amendment.id for item in matched}
        report["greedy"] = _load_greedy_summary(Path(greedy_predictions_path), matched_ids)
    return report


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.2f}%"


def format_scaling_table(report: Mapping[str, Any]) -> str:
    """Format an honest Markdown comparison table for Greedy/Sample pass@1 vs MBR-exec@k."""
    lines = [
        "| Method | B1 | Changed-Case | Uncond. Agree | Executable | Pairs |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if report.get("greedy"):
        g = report["greedy"]
        lines.append(
            f"| Greedy pass@1 | {_fmt_pct(g.get('b1'))} | {_fmt_pct(g.get('changed_case_success'))} | "
            f"{_fmt_pct(g.get('unconditional_agreement'))} | {_fmt_pct(g.get('executable_rate'))} | "
            f"{g.get('pair_count', 0)} |"
        )
    for n in report.get("ks", []):
        summary = report["results"][str(n)]
        label = "Sample pass@1" if n == 1 else f"MBR-exec@{n}"
        lines.append(
            f"| {label} | {_fmt_pct(summary.get('b1'))} | {_fmt_pct(summary.get('changed_case_success'))} | "
            f"{_fmt_pct(summary.get('unconditional_agreement'))} | {_fmt_pct(summary.get('executable_rate'))} | "
            f"{summary.get('pair_count', 0)} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amendments", type=Path, required=True, help="JSONL of PolicyForge amendments")
    parser.add_argument("--samples", type=Path, required=True, help="JSONL of K-sample rollouts per version")
    parser.add_argument("--k", type=int, default=8, help="maximum sample budget K (default: 8)")
    parser.add_argument("--ks", type=int, nargs="+", default=None, help="explicit list of sample budgets to score")
    parser.add_argument("--seed", type=int, default=0, help="deterministic probe synthesis seed")
    parser.add_argument("--num-probes", type=int, default=DEFAULT_NUM_PROBES,
                        help="unlabeled probes per policy version (default: 64)")
    parser.add_argument("--greedy", type=Path, default=None,
                        help="optional greedy predictions.jsonl to display alongside MBR-exec")
    parser.add_argument("--out", type=Path, default=None, help="optional path to write JSON report")
    args = parser.parse_args(argv)

    report = score_mbr_from_samples(
        args.amendments,
        args.samples,
        k=args.k,
        seed=args.seed,
        num_probes=args.num_probes,
        ks=args.ks,
        greedy_predictions_path=args.greedy,
    )
    print(format_scaling_table(report))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
