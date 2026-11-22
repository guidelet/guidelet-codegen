"""Read-only analysis of M1 ablation run directories (B9 + R1 copying diagnostic).

Reads completed pilot run directories without calling any LLM or judge:
1. B9 paired bootstrap (10,000 resamples, fixed seed) + exact two-sided McNemar test
   for configured pairs over the common problem list (generation error = 0).
2. Internal diagnostic (NOT a published metric): normalized C++ similarity
   (difflib.SequenceMatcher after stripping comments and whitespace) between each
   R1 generated solution and the reference solutions listed in its P3 reference_ids.
3. Concise list of R1 P2/P3 generation errors.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import random
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codegen.harness import HarnessRoundRecord, select_winning_round  # noqa: E402

_CPP_COMMENT_OR_STRING_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/'
)

DEFAULT_PAIRS: tuple[tuple[str, str], ...] = (
    ("4a", "4b"),
    ("4a", "4c"),
    ("4b", "4c"),
    ("4a", "4d-1"),
    ("4d-1", "4d-2"),
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_problem_ids(run_dir: Path) -> list[str]:
    rows = read_jsonl(run_dir / "pilot_problems.jsonl")
    return [str(row["id"]) for row in rows]


def load_pass_vector(
    run_dir: Path, problem_ids: Sequence[str], *, approach_id: str = "A1"
) -> list[int]:
    """Return 0/1 pass vector aligned to ``problem_ids`` (generation error = 0)."""
    harness_path = run_dir / "harness.jsonl"
    if harness_path.exists():
        by_pid: dict[str, list[HarnessRoundRecord]] = {}
        for row in read_jsonl(harness_path):
            rec = HarnessRoundRecord.model_validate(row)
            if rec.approach_id == approach_id:
                by_pid.setdefault(rec.problem_id, []).append(rec)
        vector: list[int] = []
        for pid in problem_ids:
            rounds = sorted(by_pid.get(pid, []), key=lambda item: item.round)
            winner = select_winning_round(rounds) if rounds else None
            vector.append(1 if winner is not None and winner.verdict == "AC" else 0)
        return vector

    p4_path = run_dir / "judge_results.jsonl"
    if not p4_path.exists():
        raise FileNotFoundError(
            f"Neither harness.jsonl nor judge_results.jsonl found in {run_dir}"
        )
    by_pid_p4: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(p4_path):
        if row.get("approach_id") == approach_id and isinstance(
            row.get("problem_id"), str
        ):
            by_pid_p4[row["problem_id"]] = row
    return [
        1
        if (
            (entry := by_pid_p4.get(pid)) is not None
            and entry.get("verdict") == "AC"
            and not entry.get("error")
        )
        else 0
        for pid in problem_ids
    ]


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linearly interpolated percentile matching numpy.percentile(values, q * 100)."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of empty sequence")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant counts (b, c)."""
    n_disc = b + c
    if n_disc == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2**n_disc)
    return min(1.0, 2.0 * tail)


@dataclass(frozen=True)
class PairComparison:
    cell_a: str
    cell_b: str
    n: int
    ac_a: int
    ac_b: int
    pass_a: float
    pass_b: float
    delta: float
    ci95_low: float
    ci95_high: float
    b_improved: int
    c_regressed: int
    mcnemar_exact_p: float
    improved_ids: list[str]
    regressed_ids: list[str]
    resamples: int
    seed: int


def compare_pair(
    cell_a: str,
    cell_b: str,
    vec_a: Sequence[int],
    vec_b: Sequence[int],
    problem_ids: Sequence[str],
    *,
    resamples: int = 10_000,
    seed: int = 42,
) -> PairComparison:
    if not (len(vec_a) == len(vec_b) == len(problem_ids)):
        raise ValueError("Vectors and problem_ids must have equal length")
    n = len(problem_ids)
    diffs = [b - a for a, b in zip(vec_a, vec_b, strict=True)]
    ac_a = sum(vec_a)
    ac_b = sum(vec_b)
    pass_a = ac_a / n
    pass_b = ac_b / n
    delta = (ac_b - ac_a) / n

    rng = random.Random(seed)
    boot_deltas = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    ci_low = percentile(boot_deltas, 0.025)
    ci_high = percentile(boot_deltas, 0.975)

    improved_ids = [
        pid
        for pid, a, b in zip(problem_ids, vec_a, vec_b, strict=True)
        if a == 0 and b == 1
    ]
    regressed_ids = [
        pid
        for pid, a, b in zip(problem_ids, vec_a, vec_b, strict=True)
        if a == 1 and b == 0
    ]
    b_count = len(improved_ids)
    c_count = len(regressed_ids)
    p_val = mcnemar_exact_p(b_count, c_count)

    return PairComparison(
        cell_a=cell_a,
        cell_b=cell_b,
        n=n,
        ac_a=ac_a,
        ac_b=ac_b,
        pass_a=pass_a,
        pass_b=pass_b,
        delta=delta,
        ci95_low=ci_low,
        ci95_high=ci_high,
        b_improved=b_count,
        c_regressed=c_count,
        mcnemar_exact_p=p_val,
        improved_ids=improved_ids,
        regressed_ids=regressed_ids,
        resamples=resamples,
        seed=seed,
    )


def normalize_cpp_code(code: str) -> str:
    """Strip C++ line/block comments (preserving string/char literals) and whitespace."""

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith("//") or token.startswith("/*"):
            return ""
        return token

    without_comments = _CPP_COMMENT_OR_STRING_RE.sub(_replace, code)
    return re.sub(r"\s+", "", without_comments)


def load_reference_index(
    references_jsonl: Path,
    needed_keys: set[tuple[str, str]],
) -> dict[tuple[str, str], str]:
    """Stream-load only requested (problem_id, source_submission_id) reference code."""
    index: dict[tuple[str, str], str] = {}
    with references_jsonl.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (
                str(row.get("problem_id", "")),
                str(row.get("source_submission_id", "")),
            )
            if key in needed_keys:
                index[key] = str(row.get("code", ""))
                if len(index) == len(needed_keys):
                    break
    return index


def analyze_r1_copying_diagnostic(
    r1_run_dir: Path,
    references_jsonl: Path,
    *,
    approach_id: str = "A1",
) -> dict[str, Any]:
    """Compute internal R1 code-to-reference similarity diagnostic (NOT a published metric)."""
    p3_rows = [
        row
        for row in read_jsonl(r1_run_dir / "codes.jsonl")
        if row.get("approach_id") == approach_id and row.get("code_valid") is True
    ]
    needed: set[tuple[str, str]] = set()
    for row in p3_rows:
        pid = str(row["problem_id"])
        for ref_id in row.get("reference_ids") or ():
            needed.add((pid, str(ref_id)))

    ref_code_by_key = load_reference_index(references_jsonl, needed)
    missing_refs = sorted(needed - set(ref_code_by_key.keys()))
    if missing_refs:
        raise KeyError(
            f"Missing reference solutions in {references_jsonl}: {missing_refs}"
        )

    per_problem: list[dict[str, Any]] = []
    for row in p3_rows:
        pid = str(row["problem_id"])
        norm_gen = normalize_cpp_code(str(row.get("source", "")))
        ref_ids = [str(ref_id) for ref_id in (row.get("reference_ids") or ())]
        ratios: list[tuple[str, float]] = []
        for ref_id in ref_ids:
            norm_ref = normalize_cpp_code(ref_code_by_key[(pid, ref_id)])
            ratio = difflib.SequenceMatcher(None, norm_gen, norm_ref).ratio()
            ratios.append((ref_id, ratio))
        if ratios:
            best_ref_id, best_ratio = max(ratios, key=lambda item: item[1])
        else:
            best_ref_id, best_ratio = None, 0.0
        per_problem.append(
            {
                "problem_id": pid,
                "reference_count": len(ref_ids),
                "best_reference_id": best_ref_id,
                "max_ratio": best_ratio,
                "all_ratios": {rid: round(val, 6) for rid, val in ratios},
            }
        )

    values = sorted(item["max_ratio"] for item in per_problem)
    ge_09 = [item for item in per_problem if item["max_ratio"] >= 0.9]
    ge_07 = [item for item in per_problem if item["max_ratio"] >= 0.7]
    buckets = {
        "<0.5": sum(1 for v in values if v < 0.5),
        "0.5-0.7": sum(1 for v in values if 0.5 <= v < 0.7),
        "0.7-0.9": sum(1 for v in values if 0.7 <= v < 0.9),
        ">=0.9": sum(1 for v in values if v >= 0.9),
    }
    return {
        "note": "INTERNAL DIAGNOSTIC ONLY - NOT A PUBLISHED METRIC",
        "normalization": "strip C++ // and /* */ comments (preserving string/char literals) + remove all whitespace",
        "metric": "max difflib.SequenceMatcher(None, norm_gen, norm_ref).ratio() across P3 reference_ids",
        "code_valid_count": len(per_problem),
        "zero_reference_count": sum(
            1 for item in per_problem if item["reference_count"] == 0
        ),
        "count_ge_0_9": len(ge_09),
        "count_ge_0_7": len(ge_07),
        "distribution": {
            "min": values[0] if values else None,
            "p25": percentile(values, 0.25) if values else None,
            "median": percentile(values, 0.50) if values else None,
            "mean": (sum(values) / len(values)) if values else None,
            "p75": percentile(values, 0.75) if values else None,
            "p90": percentile(values, 0.90) if values else None,
            "max": values[-1] if values else None,
        },
        "buckets": buckets,
        "problems_ge_0_7": sorted(
            [
                {
                    "problem_id": item["problem_id"],
                    "max_ratio": round(item["max_ratio"], 4),
                    "best_reference_id": item["best_reference_id"],
                }
                for item in ge_07
            ],
            key=lambda item: item["max_ratio"],
            reverse=True,
        ),
        "per_problem": sorted(
            per_problem, key=lambda item: item["max_ratio"], reverse=True
        ),
    }


def collect_generation_errors(
    run_dir: Path, *, approach_id: str = "A1"
) -> list[dict[str, str]]:
    """Return concise P2/P3 generation errors in problem order."""
    errors: list[dict[str, str]] = []
    for row in read_jsonl(run_dir / "approaches.jsonl"):
        if row.get("approach_id") == approach_id and not row.get("json_valid"):
            errors.append(
                {
                    "problem_id": str(row.get("problem_id")),
                    "stage": "P2",
                    "error": str(row.get("parse_error") or "unknown P2 error"),
                }
            )
    for row in read_jsonl(run_dir / "codes.jsonl"):
        if row.get("approach_id") == approach_id and not row.get("code_valid"):
            errors.append(
                {
                    "problem_id": str(row.get("problem_id")),
                    "stage": "P3",
                    "error": str(row.get("code_error") or "unknown P3 error"),
                }
            )
    return errors


def run_analysis(
    cell_dirs: Mapping[str, Path],
    references_jsonl: Path,
    *,
    pairs: Sequence[tuple[str, str]] = DEFAULT_PAIRS,
    resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    base_ids = load_problem_ids(cell_dirs["4a"])
    for label, run_dir in cell_dirs.items():
        ids = load_problem_ids(run_dir)
        if ids != base_ids:
            raise ValueError(
                f"Problem list mismatch in cell {label!r}: {len(ids)} vs {len(base_ids)}"
            )

    vectors = {
        label: load_pass_vector(run_dir, base_ids)
        for label, run_dir in cell_dirs.items()
    }
    comparisons = [
        asdict(
            compare_pair(
                cell_a,
                cell_b,
                vectors[cell_a],
                vectors[cell_b],
                base_ids,
                resamples=resamples,
                seed=seed,
            )
        )
        for cell_a, cell_b in pairs
    ]
    copying = analyze_r1_copying_diagnostic(cell_dirs["4d-1"], references_jsonl)
    r1_errors = collect_generation_errors(cell_dirs["4d-1"])
    return {
        "problem_count": len(base_ids),
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
        "cell_ac_counts": {label: sum(vec) for label, vec in vectors.items()},
        "b9_comparisons": comparisons,
        "r1_copying_diagnostic": copying,
        "r1_generation_errors": r1_errors,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only B9 paired bootstrap + R1 copying diagnostic for M1 ablation."
    )
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--cell-4a", default="m1-ablation-none-20261120")
    parser.add_argument("--cell-4b", default="m1-ablation-h1-verdict-20261120")
    parser.add_argument("--cell-4c", default="m1-ablation-h1-failing-20261120")
    parser.add_argument("--cell-4d1", default="m1-ablation-r1-20261120")
    parser.add_argument("--cell-4d2", default="m1-ablation-r1-h1-verdict-20261120")
    parser.add_argument("--references-file", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cell_dirs = {
        "4a": args.runs_root / args.cell_4a,
        "4b": args.runs_root / args.cell_4b,
        "4c": args.runs_root / args.cell_4c,
        "4d-1": args.runs_root / args.cell_4d1,
        "4d-2": args.runs_root / args.cell_4d2,
    }
    report = run_analysis(
        cell_dirs,
        args.references_file,
        resamples=args.resamples,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
