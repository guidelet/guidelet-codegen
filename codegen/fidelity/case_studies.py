"""Report concrete, manually verified examples without changing P6 metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict, cast

from codegen.judge.http_client import VERDICTS


class CaseApproach(TypedDict, total=False):
    name: str
    timeTypical: str
    expectsFullPass: bool
    ideaSummary: str


class CaseRecord(TypedDict, total=False):
    id: str
    problem_id: str
    approach_id: str
    retained_from: str
    official_tests_complete: bool
    n_tests: int
    approach: CaseApproach
    source: str
    verdict: str
    counts: dict[str, int]
    judged_at: str
    inference_valid: bool
    concept_match: bool
    complexity_match: bool
    inferred: object


def case_study_section(run_dir: Path) -> str:
    def records(name: str) -> list[CaseRecord]:
        path = run_dir / name
        return (
            [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if path.exists()
            else []
        )

    approaches = records("approaches.jsonl")
    codes = records("codes.jsonl")
    fidelity = records("fidelity.jsonl")
    judgments = records("judge_results.jsonl")
    lines = ["", "## Phạm vi chứng cứ", ""]
    historical = [row for row in judgments if row.get("retained_from")]
    if historical:
        lines += [
            f"{len(historical)} verdict được giữ từ 28/10/2026 vì source SHA-256 không đổi; thời điểm chấm gốc nằm trong judge_results.jsonl.",
            "Không coi đây là các lần chấm mới. Code mới chưa được chấm trong lúc chờ URL tunnel.",
        ]
    limited = next(
        (row for row in records("pilot_problems.jsonl") if row.get("id") == "641/A"),
        # CaseRecord has no required keys, so the empty fallback is valid.
        cast(CaseRecord, {}),
    )
    if limited and limited.get("official_tests_complete") is False:
        lines.append(
            f"Hạn chế: 641/A có {limited.get('n_tests')} official_tests nhưng official_tests_complete=false. Chưa thay đề; lọc đề đầy đủ và commit đầu tiên (C2) làm sau smoke."
        )
    key = ("1225/C", "A3")

    def find(rows: list[CaseRecord]) -> CaseRecord:
        return next(
            (
                row
                for row in rows
                if (row.get("problem_id"), row.get("approach_id")) == key
            ),
            # CaseRecord has no required keys, so the empty fallback is valid.
            cast(CaseRecord, {}),
        )

    declared, code, inferred, judged = (
        find(approaches),
        find(codes),
        find(fidelity),
        find(judgments),
    )
    if not declared or not code.get("source"):
        return "\n".join(lines) + "\n"
    # The manual BFS/popcount finding belongs to the retained 28/10 case.
    # A fresh model answer might implement genuine BFS with popcount pruning;
    # do not claim a verified deviation from a name/substring on new cohorts.
    if judged.get("retained_from") != "2026-10-28":
        return "\n".join(lines) + "\n"
    approach = declared.get("approach", {})
    source = code["source"]
    # This case was manually checked: its BFS label conceals a k/popcount loop.
    if (
        "BFS" not in approach.get("name", "").upper()
        or "popcount" not in source.casefold()
    ):
        return "\n".join(lines) + "\n"
    lines += [
        "",
        "## Trường hợp tiêu biểu",
        "",
        "### 1225/C A3: khai BFS, code dùng k + popcount",
        "",
        f"Approach: **{approach.get('name')}**, timeTypical=`{approach.get('timeTypical')}`, expectsFullPass={approach.get('expectsFullPass')}.",
        f"> {approach.get('ideaSummary', '')}",
        "",
        "Kiểm tra code: không có hàng đợi/traversal BFS; code duyệt k và dùng điều kiện popcount(n-k*p) <= k.",
    ]
    excerpt = [
        line
        for line in source.splitlines()
        if "for k in" in line
        or "target =" in line
        or "bin(target).count" in line
        or "print(k)" in line
    ]
    lines += ["", "```python", *excerpt, "```", ""]
    if judged.get("verdict"):
        counts = judged.get("counts", {})
        total = sum(counts.get(verdict, 0) for verdict in VERDICTS)
        lines.append(
            f"Judge lịch sử: {judged['verdict']}, AC={counts.get('AC', 0)}/{total}, judged_at={judged.get('judged_at')}. AC không chứng minh code giữ đúng approach."
        )
    if inferred.get("inference_valid"):
        detected = (
            inferred.get("concept_match") is False
            or inferred.get("complexity_match") is False
        )
        lines += [
            f"P5: concept_match={inferred.get('concept_match')}, complexity_match={inferred.get('complexity_match')}.",
            f"Suy luận độc lập (không nhận approach): `{json.dumps(inferred.get('inferred'), ensure_ascii=False)}`.",
            "**P5 bắt đúng** trường hợp lệch approach này."
            if detected
            else "**P5 bỏ sót**: hai chỉ số vẫn khớp dù code đã đổi thuật toán.",
        ]
    else:
        lines.append("P5 chưa có inference hợp lệ: chưa kết luận bắt đúng hay bỏ sót.")
    return "\n".join(lines) + "\n"
