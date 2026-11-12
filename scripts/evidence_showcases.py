"""Offline evidence exhibits and report addendum; never calls an LLM or judge."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pyarrow.parquet as pq
from evidence_human_approaches import (
    ROOT,
    fraction,
    jaccard,
    normalize_complexity,
    read_rows,
    save,
    stamp,
)

OUT = ROOT / "runs/20261029-evidence"
SHOW = OUT / "showcase"
OLD = ROOT / "runs/20261028-smoke-2-gemini"
DROP = {"variable", "data-type", "conditional", "function"}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def link(path, label=None):
    path = Path(path)
    return "[" + (label or path.name) + "](" + path.resolve().as_posix() + ")"


def fence(text, language="json"):
    return (
        "```" + language + "\n" + text + ("" if text.endswith("\n") else "\n") + "```"
    )


def write(path, text):
    path.write_bytes((text + "\n").encode("utf-8"))


def raw_record(path, predicate):
    for index, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        row = json.loads(line)
        if predicate(row):
            return row, line, index
    raise ValueError("Missing requested record: " + str(path))


def raw_ref(path, predicate):
    row, line, index = raw_record(path, predicate)
    return (
        row,
        line,
        link(str(path) + ":" + str(index), Path(path).name + ":" + str(index)),
    )


def judge_summary(row):
    judged = row.get("judge", row)
    return "\n".join(
        ["| Test | Verdict | elapsedMs |", "| --- | --- | ---: |"]
        + [
            f"| {r['id']} | {r['verdict']} | {r.get('elapsedMs', r.get('elapsed_ms', 'N/A'))} |"
            for r in judged.get("results", [])
        ]
    )


def auxiliary():
    labels = [r for r in read_rows(OUT / "C.jsonl") if r.get("ok")]
    existing = {
        (r["problem_id"], r["cluster_id"]): r for r in read_rows(OUT / "clusters.jsonl")
    }
    pids = [
        p["problem_id"]
        for p in json.loads((OUT / "selection.json").read_text(encoding="utf-8"))[
            "problems"
        ]
    ]
    result = []
    for pid in pids:
        rows = [r for r in labels if r["problem_id"] == pid]
        groups = []
        for row in rows:
            for group in groups:
                other = group[0]
                if (
                    normalize_complexity(row["label"]["timeTypical"])
                    == normalize_complexity(other["label"]["timeTypical"])
                    and jaccard(
                        set(row["label"]["requiredConcepts"]) - DROP,
                        set(other["label"]["requiredConcepts"]) - DROP,
                    )
                    >= 0.8
                ):
                    group.append(row)
                    break
            else:
                groups.append([row])
        result.append(
            {
                "problem_id": pid,
                "valid_labels": len(rows),
                "before": sum(key[0] == pid for key in existing),
                "after": len(groups),
                "groups": [[r["submission_id"] for r in group] for group in groups],
            }
        )
    save(
        OUT / "clustering_without_common_L1.json",
        {
            "removed_from_jaccard_only": sorted(DROP),
            "threshold": 0.8,
            "same_complexity_normalization": True,
            "same_stable_greedy_order": True,
            "empty_set_jaccard": 0.0,
            "C_unchanged": True,
            "source_sha256": digest((OUT / "C.jsonl").read_text(encoding="utf-8")),
            "rows": result,
        },
    )
    table = "\n".join(
        [
            "| Đề | Nhãn hợp lệ | Cụm chính (giữ nguyên) | Cụm phụ bỏ 4 ID L1 |",
            "| --- | ---: | ---: | ---: |",
        ]
        + [
            f"| {r['problem_id']} | {r['valid_labels']} | {r['before']} | {r['after']} |"
            for r in result
        ]
    )
    write(OUT / "clustering_without_common_L1.md", table)
    return table


def checkers():
    root = ROOT / "data/raw/open-r1/2026-10-15"
    directory = OUT / "checker_sources"
    directory.mkdir(exist_ok=True)
    found = {}
    for path in sorted((root / "codeforces/verifiable").glob("*.parquet")):
        columns = pq.ParquetFile(path).schema_arrow.names
        fields = [name for name in columns if "checker" in name.casefold()]
        for row in pq.read_table(path, columns=["id"] + fields).to_pylist():
            if row["id"] not in ("1744/E1", "646/B"):
                continue
            present = []
            for field in fields:
                if row[field]:
                    dest = directory / (
                        row["id"].replace("/", "_") + "." + field + ".py"
                    )
                    dest.write_bytes(row[field].encode("utf-8"))
                    present.append(
                        {
                            "field": field,
                            "parquet": str(path),
                            "row_id": row["id"],
                            "extracted_file": str(dest),
                            "sha256": digest(row[field]),
                        }
                    )
            found[row["id"]] = present
    cots = root / "codeforces-cots/checker_interactor"
    result = {
        "checked_at": stamp(),
        "checker_interactor_local_exists": cots.exists(),
        "checker_interactor_path": str(cots),
        "generated_checkers": found,
        "executed": False,
        "note": "generated_checker is a dataset-generated checker; not asserted to be the original Codeforces checker.",
    }
    save(OUT / "checker_presence.json", result)
    lines = [
        "| Đề | generated_checker trong verifiable | Đường dẫn |",
        "| --- | --- | --- |",
    ]
    for pid in ("1744/E1", "646/B"):
        records = found.get(pid, [])
        paths = "; ".join(
            link(r["extracted_file"])
            + "; "
            + link(r["parquet"])
            + " [id="
            + pid
            + ", "
            + r["field"]
            + "]"
            for r in records
        )
        lines.append(
            "| " + pid + " | " + ("Có" if records else "Không") + " | " + paths + " |"
        )
    lines += [
        "",
        "codeforces-cots/checker_interactor trong snapshot local: "
        + ("Có" if cots.exists() else "Không")
        + "; `"
        + cots.as_posix()
        + "`. Không suy ra nguồn upstream không có.",
    ]
    table = "\n".join(lines)
    write(OUT / "checker_presence.md", table)
    return table


def provenance(commit):
    return f"Tạo showcase: {stamp()}; commit workspace: `{commit}`. Code/giá trị trích từ file đã lưu; không chạy lại dữ liệu lịch sử."


def human_showcase(clusters, sources, commit):
    lines = ["# 646/A — hai cách tiếp cận từ submission người", "", provenance(commit)]
    for cid in ("C1", "C2"):
        cluster = clusters["646/A", cid]
        sid = cluster["reference_submission_id"]
        source = sources[sid]
        label, line, c_ref = raw_ref(
            OUT / "C.jsonl", lambda r, sid=sid: r["submission_id"] == sid
        )
        judged, b_line, b_ref = raw_ref(
            OUT / "B.jsonl", lambda r, sid=sid: r["submission_id"] == sid
        )
        _, _, s_ref = raw_ref(
            OUT / "human_sources.jsonl", lambda r, sid=sid: r["submission_id"] == sid
        )
        code = source.get("og_source") or source["source"]
        lines += [
            "",
            f"## {cid} — submission {sid}",
            f"Nguồn code: {s_ref} (`og_source`); nhãn: {c_ref}; judge: {b_ref}.",
            f"Commit pipeline lúc bắt đầu run: `4141378d47e38c38081f4f5730c1b19d0c918131`; chấm {judged['judged_at']}; nhãn {label['at']}.",
            f"Ngôn ngữ gốc: {source['programmingLanguage']}; runtime chấm: {source['runtime']}; SHA-256 code gốc: `{digest(code)}`.",
            "",
            fence(code, "python"),
            "",
            "Bản ghi nhãn nguyên văn (requiredConcepts và timeTypical nằm trong label):",
            "",
            fence(line),
            "",
            f"Verdict chấm lại: **{judged['verdict']} {judged['counts'].get('AC', 0)}/{judged['n_tests']}**; tổng elapsedMs = **{judged['elapsed_ms']}**.",
            "",
            judge_summary(judged),
        ]
        for path in (OUT / "raw/C" / sid).glob("*.parsed.json"):
            lines += ["Raw nhãn: " + link(path) + "."]
    write(SHOW / "01_646A_two_approaches.md", "\n".join(lines))


def generated_showcase(clusters, commit):
    records = (
        read_rows(OUT / "D.jsonl")
        + read_rows(OUT / "D_retry_events.jsonl")
        + read_rows(OUT / "D_retry.jsonl")
    )
    variants = {}
    for row in records:
        if row.get("problem_id") != "646/A" or not row.get("source"):
            continue
        key = (row["cluster_id"], digest(row["source"]))
        if key not in variants:
            variants[key] = dict(row)
        else:
            variants[key].update(row)
    lines = [
        "# 646/A — code sinh theo cụm",
        "",
        provenance(commit),
        "",
        "Nguồn mới: "
        + link(OUT / "D_retry.jsonl")
        + "; sự kiện lưu ngay: "
        + link(OUT / "D_retry_events.jsonl")
        + "; nguồn trước: "
        + link(OUT / "D.jsonl")
        + ".",
    ]
    for (cid, sha), row in sorted(variants.items()):
        # Preserve the lookup and its existing KeyError behavior.
        clusters["646/A", cid]
        key = "646_A-" + cid
        path = OUT / "workers" / ("D-code-" + key + ".request.json")
        request = json.loads(path.read_text(encoding="utf-8"))
        approach_json = request["prompt"].split(
            "APPROACH (labels only, no human source):\n", 1
        )[1]
        assert json.loads(approach_json) == row["approach"]
        judged = row.get("judge", {})
        fidelity = row.get("fidelity")
        lines += [
            "",
            f"## {cid} — SHA-256 {sha}",
            f"ReferenceImpl: submission {row['reference_submission_id']}; commit bản ghi: `{row.get('commit', '0272beae1c3ea011949819a8921bf5651520e034')}`; thời điểm {row.get('finished_at', row.get('at'))}.",
            "",
            "Approach JSON nguyên văn đưa vào prompt; nguồn " + link(path) + ":",
            "",
            fence(approach_json),
            "",
            "Code sinh nguyên văn:",
            "",
            fence(row["source"], "python"),
            "",
            f"Judge: {judged.get('verdict', 'N/A')}; counts={judged.get('counts', 'N/A')}; chấm lúc {judged.get('judged_at', 'N/A')}.",
            "",
            judge_summary(row),
            "",
            "Fidelity độc lập (prompt chỉ có đề + code sinh + catalog):",
            "",
            fence(
                json.dumps(fidelity, ensure_ascii=False, indent=2)
                if fidelity
                else "null"
            ),
            "",
            f"concept_match={row.get('concept_match', 'N/A')}; complexity_match={row.get('complexity_match', 'N/A')}; Instr.={row.get('Instr', 'N/A')}.",
            f"NET = {judged.get('elapsed_ms', 'N/A')} / {row['reference_elapsed_ms']} = {row.get('NET', 'N/A')}. Cùng bộ test: `{judged.get('tests_sha256', 'N/A')}`.",
        ]
        for field in ("generation", "fidelity"):
            value = row.get(field) or {}
            if value.get("request_file"):
                lines += [
                    "Nguồn "
                    + field
                    + ": "
                    + link(value["request_file"])
                    + "; raw: "
                    + link(value["raw_dir"])
                    + "."
                ]
            raw = (
                Path(value["raw_dir"])
                if value.get("raw_dir")
                else OUT
                / "raw"
                / ("D-code" if field == "generation" else "D-fidelity")
                / key
            )
            for path in sorted(raw.glob("*.response.txt")) + sorted(
                raw.glob("*.parsed.json")
            ):
                lines += ["Raw " + field + ": " + link(path) + "."]
        if not fidelity or not fidelity.get("ok"):
            lines += [
                "Fidelity chưa có nhãn hợp lệ; không suy ra trung thành chỉ từ AC."
            ]
    if not variants:
        lines += ["", "Chưa có code sinh 646/A; không tạo ví dụ giả."]
    write(SHOW / "02_646A_generated.md", "\n".join(lines))


def historical_showcase(commit):
    def pred(row):
        return row.get("problem_id") == "1225/C" and row.get("approach_id") == "A3"

    approach, a_raw, a_ref = raw_ref(OLD / "approaches.jsonl", pred)
    code, c_raw, c_ref = raw_ref(OLD / "codes.jsonl", pred)
    judge, j_raw, j_ref = raw_ref(OLD / "judge_results.jsonl", pred)
    fidelity, f_raw, f_ref = raw_ref(OLD / "fidelity.jsonl", pred)
    manifest = json.loads((OLD / "manifest.json").read_text(encoding="utf-8"))
    assert (
        digest(code["source"])
        == code["source_sha256"]
        == fidelity["source_sha256"]
        == judge["source_sha256"]
    )
    exact_raw = []
    from codegen.pilot import extract_python_code

    for path in (OLD / "raw/P3/1225_C/A3").glob("*.parsed.json"):
        parsed = json.loads(path.read_text(encoding="utf-8"))
        try:
            matches = (
                digest(extract_python_code(parsed.get("answer_text", "")))
                == code["source_sha256"]
            )
        except Exception:
            matches = False
        if matches:
            exact_raw.append(path)
    for path in (OLD / "raw/P5/1225_C/A3").glob("*.parsed.json"):
        parsed = json.loads(path.read_text(encoding="utf-8"))
        answer = parsed.get("answer_text", "")
        answer = re.sub(r"^\s*```(?:json)?\s*\n?|\s*```\s*$", "", answer)
        try:
            matches = json.loads(answer) == fidelity["inferred"]
        except Exception:
            matches = False
        if matches:
            exact_raw.append(path)
    lines = [
        "# 1225/C A3 — AC nhưng lệch approach BFS",
        "",
        provenance(commit),
        "",
        "Submission ID: N/A — đây là code LLM sinh, approach_id=A3.",
        f"Commit lần sinh gốc: `{json.dumps(manifest.get('git_commit'))}` theo {link(OLD / 'manifest.json')}; manifest không ghi commit, không suy đoán commit còn thiếu.",
        f"Run tạo {manifest.get('created_at')}; judge {judge['judged_at']}; fidelity {fidelity['inferred_at']}.",
        "",
        "## Approach A3 nguyên văn",
        a_ref,
        "",
        fence(a_raw),
        "",
        "## Code sinh nguyên văn",
        c_ref,
        "",
        fence(code["source"], "python"),
        "",
        "SHA-256: `" + code["source_sha256"] + "`.",
        "",
        "## Judge đã lưu",
        j_ref,
        "",
        f"**{judge['verdict']} {judge['counts']['AC']}/{len(judge['results'])}**; retained_from={judge.get('retained_from')}; không gọi judge lại.",
        "",
        "## Fidelity đã lưu nguyên văn",
        f_ref,
        "",
        fence(f_raw),
        "",
        "Kết luận: approach khai BFS O(31^k), code thực tế duyệt k và kiểm popcount; concept_match=false và complexity_match=false. Đây là trường hợp P5 bắt đúng sự lệch, dù AC 50/50.",
        "Nhãn lịch sử dùng tên khái niệm, trước bộ ID cố định ngày 29/10; không đổi nhãn lịch sử.",
        "",
        "Raw P3: "
        + link(OLD / "raw/P3/1225_C/A3")
        + "; raw P5: "
        + link(OLD / "raw/P5/1225_C/A3")
        + ".",
    ]
    lines += ["", "File parsed khớp chính xác SHA-256 code hoặc nhãn fidelity:"]
    for path in exact_raw:
        lines.append("- " + link(path))
    save(
        OUT / "historical_A3_sources.json",
        {
            "code_sha256": code["source_sha256"],
            "matching_parsed_files": [str(p) for p in exact_raw],
            "historical_commit": manifest.get("git_commit"),
            "judge_at": judge["judged_at"],
            "fidelity_at": fidelity["inferred_at"],
        },
    )
    write(SHOW / "03_1225C_A3_unfaithful.md", "\n".join(lines))


def checker_showcase(commit):
    audit = json.loads((OUT / "checker_audit.json").read_text(encoding="utf-8"))
    row = next(r for r in audit if r["problem_id"] == "646/B")
    judged, _, ref = raw_ref(
        OUT / "B.jsonl", lambda r: r["submission_id"] == row["submission_id"]
    )
    test = next(r for r in judged["results"] if r["id"] == row["test_id"])
    # Original input/expected bytes from the same local official_tests used in B.
    from codegen.data import official_tests

    official = next(
        t
        for t in official_tests(ROOT / "data/raw/open-r1/2026-10-15", ["646/B"])[
            "646/B"
        ]
        if t.id == row["test_id"]
    )
    lines = [
        "# Checker gap — 646/B",
        "",
        provenance(commit),
        f"Submission {row['submission_id']}; test {row['test_id']}; commit pipeline `4141378d47e38c38081f4f5730c1b19d0c918131`; chấm {judged['judged_at']}.",
        "Nguồn: "
        + ref
        + "; audit: "
        + link(OUT / "checker_audit.json")
        + "; checker có trong dữ liệu: "
        + link(OUT / "checker_presence.json")
        + ".",
        "",
        "Input nguyên văn:",
        fence(official.input_text, "text"),
        "",
        "Đáp án lưu nguyên văn:",
        fence(official.expected_output, "text"),
        "",
        "Output người nguyên văn:",
        fence(test["stdout"], "text"),
        "",
        "Judge TOKEN trả "
        + test["verdict"]
        + "; elapsedMs="
        + str(test["elapsedMs"])
        + ".",
        "",
        "Với t=acacacaca, s=acacaca có độ dài 7. Độ chồng lấp = 2×7−9 = 5, thỏa 0<5<7; hậu tố 5 ký tự bằng tiền tố 5 ký tự, đều là acaca. Ghép s+s[5:] được acacacaca, đúng input. Đề cho phép một thông điệp s bất kỳ hợp lệ; TOKEN chỉ so với acaca nên loại output hợp lệ khác.",
        "",
        "Không đổi verdict cũ và không thực thi generated_checker trong bước khảo sát này.",
    ]
    write(SHOW / "04_checker_gap.md", "\n".join(lines))


def update_report(aux, checker, commit):
    original = (OUT / "report.before_D_retry.md").read_text(encoding="utf-8")
    latest = {
        (r["problem_id"], r["cluster_id"]): r
        for r in read_rows(OUT / "D.jsonl") + read_rows(OUT / "D_retry.jsonl")
    }
    lines = [
        "## D — Kết quả sau lượt retry được yêu cầu",
        "",
        "D cũ giữ tại "
        + link(OUT / "D.jsonl")
        + "; lượt mới "
        + link(OUT / "D_retry.jsonl")
        + ". Ưu tiên 646/A/C1 → 646/A/C2 (chỉ fidelity) → 646/B/C1 → 41/A/C1. Ngưỡng/logic C và so khớp D giữ nguyên.",
        "",
        "| Đề / cụm | Judge | Instr. | concept_match | complexity_match | NET (generated/reference ms) | Lỗi / chưa xong |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key in [("646/A", "C1"), ("646/A", "C2"), ("646/B", "C1"), ("41/A", "C1")]:
        row = latest.get(key, {})
        j = row.get("judge") or {}
        f = row.get("fidelity") or {}
        error = row.get("error") or (f.get("error") if not f.get("ok") else "") or ""
        net = (
            f"{row['NET']:.4f} ({j['elapsed_ms']}/{row['reference_elapsed_ms']})"
            if row.get("NET") is not None
            else "N/A"
        )
        lines.append(
            "| "
            + " | ".join(
                str(x).replace("|", "\\|").replace("\n", " ")
                for x in (
                    key[0] + "/" + key[1],
                    j.get("verdict", "N/A"),
                    row.get("Instr", "N/A"),
                    row.get("concept_match", "N/A"),
                    row.get("complexity_match", "N/A"),
                    net,
                    error,
                )
            )
            + " |"
        )
    judged = [r for r in latest.values() if r.get("judge")]
    inferred = [r for r in latest.values() if r.get("fidelity", {}).get("ok")]
    lines += [
        "",
        "| Chỉ số | Tử/mẫu |",
        "| --- | --- |",
        "| Corr. (AC / chấm được) | "
        + fraction(sum(r["judge"]["verdict"] == "AC" for r in judged), len(judged))
        + " |",
        "| AC / 4 cụm có ref | "
        + fraction(sum(r["judge"]["verdict"] == "AC" for r in judged), 4)
        + " |",
        "| Instr. / fidelity hợp lệ | "
        + fraction(sum(bool(r.get("Instr")) for r in inferred), len(inferred))
        + " |",
        "| Coverage fidelity / 4 cụm | " + fraction(len(inferred), 4) + " |",
        "| Verdict | "
        + "; ".join(
            name
            + ": "
            + fraction(sum(r["judge"]["verdict"] == name for r in judged), len(judged))
            for name in ("AC", "WA", "RE", "TLE", "CE")
        )
        + " |",
        "",
        "NET là tổng elapsedMs trên cùng bộ test, chỉ đo một lượt; startup/overhead khiến kết quả không đủ kết luận tốc độ thuật toán. Code không AC cũng được giữ nguyên trong generated/ và raw/.",
    ]
    replacement = "\n".join(lines) + "\n\n"
    write(OUT / "D_retry_summary.md", replacement)
    save(
        OUT / "D_retry_summary.json",
        {
            "updated_at": stamp(),
            "rows": [
                {
                    "problem_id": key[0],
                    "cluster_id": key[1],
                    "verdict": row.get("judge", {}).get("verdict"),
                    "concept_match": row.get("concept_match"),
                    "complexity_match": row.get("complexity_match"),
                    "Instr": row.get("Instr"),
                    "NET": row.get("NET"),
                    "error": row.get("error") or row.get("fidelity", {}).get("error"),
                }
                for key, row in latest.items()
            ],
            "judged": len(judged),
            "AC": sum(r["judge"]["verdict"] == "AC" for r in judged),
            "fidelity_valid": len(inferred),
            "Instr_true": sum(bool(r.get("Instr")) for r in inferred),
        },
    )
    original = re.sub(
        r"## D — Sinh code theo cụm.*?(?=## Ví dụ hai submission)",
        lambda _: replacement,
        original,
        flags=re.S,
    )
    example = (
        "## Ví dụ hai submission người cùng đề khác cụm\n\n646/A: C1 duyệt tìm ID còn thiếu; C2 tính 6−tổng hai ID. Code người, nhãn và thời gian nguyên văn tại "
        + link(SHOW / "01_646A_two_approaches.md")
        + ".\n\n"
    )
    original = re.sub(
        r"## Ví dụ hai submission.*?(?=## Kiểm tra chênh lệch checker)",
        lambda _: example,
        original,
        flags=re.S,
    )
    addendum = (
        "## Bảng phụ — Jaccard bỏ bốn concept L1 chung\n\nChỉ khảo sát, không thay bảng/cụm C chính. Bỏ {variable, data-type, conditional, function} khỏi hai tập trước Jaccard; giữ ngưỡng 0.8, chuẩn hóa timeTypical, thứ tự và greedy representative như C. Jaccard của hai tập rỗng giữ 0.\n\n"
        + aux
        + "\n\n"
    )
    original = original.replace(
        "## D — Kết quả sau lượt retry được yêu cầu",
        addendum + "## D — Kết quả sau lượt retry được yêu cầu",
        1,
    )
    original = original.replace(
        "## Tiến độ và lỗi", "## Tiến độ và lỗi — lượt đầu (trước retry D)", 1
    )
    original = original.replace("Giờ cập nhật:", "Thông tin thời gian của lượt đầu:")
    original += (
        "\n## Checker có trong snapshot local\n\n"
        + checker
        + "\n\n## Showcase\n\n"
        + link(SHOW / "README.md")
        + "\n\n"
    )
    for name in [
        "01_646A_two_approaches.md",
        "02_646A_generated.md",
        "03_1225C_A3_unfaithful.md",
        "04_checker_gap.md",
    ]:
        original += "- " + link(SHOW / name) + "\n"
    usage = json.loads((OUT / "D_retry_manifest.json").read_text(encoding="utf-8"))
    retry_usage = {
        k: v
        for k, v in usage["usage_all_evidence"]["by_step"].items()
        if k.startswith("D-retry")
    }
    original += "\n## API của lượt retry D\n\n| Bước | Requests | 429 | 500 | 503 | Token API báo cáo |\n| --- | ---: | ---: | ---: | ---: | ---: |\n"
    for key, value in retry_usage.items():
        original += f"| {key} | {value['requests']} | {value['status_429']} | {value['status_500']} | {value['status_503']} | {value['total_tokens']} |\n"
    original += (
        "\n## Lượt retry D — manifest bổ sung\n\n"
        + f"Cập nhật {stamp()}; commit xuất tài liệu `{commit}`. Mốc LLM 14:10, hoàn tất file trước 14:15 (UTC+7).\n\n"
        + fence(
            json.dumps(
                {
                    "retry_run_id": usage["run_id"],
                    "retry_policy": usage["retry"],
                    "finished_at": usage.get("finished_at"),
                    "usage": retry_usage,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        + "\n"
    )
    # Preserve the original top-level C/A/B rows; replace only D's summary.
    d_status = "Xong lượt retry; có lỗi" if usage.get("finished_at") else "Đang retry"
    d_result = f"AC {sum(r['judge']['verdict'] == 'AC' for r in judged)}/{len(judged)} chấm được; Instr. {sum(bool(r.get('Instr')) for r in inferred)}/{len(inferred)} nhãn hợp lệ; xem coverage bên dưới"
    original = re.sub(
        r"^\| D \|.*$",
        "| D | "
        + d_status
        + " | "
        + d_result
        + " | D_retry.jsonl; D_retry_events.jsonl |",
        original,
        count=1,
        flags=re.M,
    )
    banner = f"Lượt retry D: bắt đầu {usage['started_at']}; kết thúc {usage.get('finished_at', 'đang chạy')}. Mốc LLM 14:10, file 14:15 (UTC+7). B/C gốc giữ nguyên.\n"
    original = original.replace(
        "# Evidence — approach từ submission người thật\n",
        "# Evidence — approach từ submission người thật\n\n" + banner,
        1,
    )
    write(OUT / "report.md", original)


def main():
    SHOW.mkdir(exist_ok=True)
    commit = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    )
    frozen = {
        name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
        for name in ["C.jsonl", "clusters.jsonl", "D.jsonl", "manifest.json"]
    }
    clusters = {
        (r["problem_id"], r["cluster_id"]): r for r in read_rows(OUT / "clusters.jsonl")
    }
    sources = {r["submission_id"]: r for r in read_rows(OUT / "human_sources.jsonl")}
    aux = auxiliary()
    checker = checkers()
    human_showcase(clusters, sources, commit)
    generated_showcase(clusters, commit)
    historical_showcase(commit)
    checker_showcase(commit)
    cases = [
        (
            "01_646A_two_approaches.md",
            "Hai cách thực hiện khác nhau: duyệt tập nhỏ và công thức tổng; cùng O(1).",
            [OUT / "human_sources.jsonl", OUT / "C.jsonl", OUT / "B.jsonl"],
        ),
        (
            "02_646A_generated.md",
            "Tách đúng/sai trên test, trung thành với cụm và NET; giữ cả code không AC.",
            [
                OUT / "D.jsonl",
                OUT / "D_retry.jsonl",
                OUT / "D_retry_events.jsonl",
                OUT / "raw/D-retry-code",
                OUT / "raw/D-retry-fidelity",
            ],
        ),
        (
            "03_1225C_A3_unfaithful.md",
            "AC không bảo đảm làm đúng BFS; P5 cũ bắt đúng code duyệt k + popcount.",
            [
                OLD / "approaches.jsonl",
                OLD / "codes.jsonl",
                OLD / "judge_results.jsonl",
                OLD / "fidelity.jsonl",
                OLD / "raw/P3/1225_C/A3",
                OLD / "raw/P5/1225_C/A3",
            ],
        ),
        (
            "04_checker_gap.md",
            "TOKEN có thể loại đáp án hợp lệ ở bài nhiều đáp án.",
            [
                OUT / "B.jsonl",
                OUT / "checker_audit.json",
                OUT / "checker_presence.json",
            ],
        ),
    ]
    lines = [
        "# Showcase evidence",
        "",
        provenance(commit),
        "",
        "| Ca | Chứng minh điều gì | Raw tương ứng |",
        "| --- | --- | --- |",
    ]
    for name, meaning, paths in cases:
        lines.append(
            "| "
            + link(SHOW / name)
            + " | "
            + meaning
            + " | "
            + "; ".join(link(p) for p in paths)
            + " |"
        )
    write(SHOW / "README.md", "\n".join(lines))
    update_report(aux, checker, commit)
    for name, value in frozen.items():
        assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == value, (
            name + " changed"
        )
    save(
        OUT / "showcase_manifest.json",
        {
            "generated_at": stamp(),
            "commit": commit,
            "offline_only": True,
            "frozen_sha256": frozen,
            "files": {
                f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in SHOW.glob("*.md")
            },
        },
    )
    print("Offline artifacts refreshed:", stamp())


if __name__ == "__main__":
    main()
