# Reference Solution Retrieval (R1)

Module `codegen/retrieval/` cung cấp nguồn lời giải tham chiếu từ file JSONL (`JsonlReferenceSource`) cài port `codegen.grounding.ReferenceProvider` (`provider_id = "jsonl"`, phương thức `references(problem_id, limit)`), đăng ký vào `codegen.grounding.REFERENCE_PROVIDER_REGISTRY` qua `register_jsonl_provider()` với factory nhận `(path, limit, language)` và sử dụng `codegen.grounding.format_references_for_prompt` để tuần tự hóa vào prompt.

## 1. Cảnh báo nhiễm dữ liệu (Bắt buộc ghi trong báo cáo ablation)

> **LƯU Ý QUAN TRỌNG:** Khi chạy R1 trên tập `eval-codegen-v1`, các lời giải tham chiếu được nạp là **lời giải AC của chính đề đó**. Vì vậy:
>
> - Cấu hình R1 là cấu hình **"có lời giải tham chiếu" (reference-grounded)**, **KHÔNG PHẢI `pass@1` thuần**.
> - Mọi báo cáo ablation hoặc bảng so sánh kết quả **bắt buộc phải ghi rõ** đây là chế độ có lời giải tham chiếu, không được gộp chung hoặc so sánh trực tiếp như `pass@1` không có tham chiếu.
> - Chỉ các lượt chạy tắt R1 (sử dụng `NullReferenceProvider`, giữ nguyên `prompt_version` baseline) mới phản ánh `pass@1` thuần.

## 2. Định dạng JSONL & Manifest kiểm toàn vẹn

Mỗi dòng trong file JSONL là một JSON object được kiểm tra chặt bằng Pydantic (`ReferenceRecord`, quy tắc P7):

```json
{
  "problem_id": "9000/A",
  "source": "synthetic",
  "source_submission_id": "sub_001",
  "language": "CPP",
  "code": "#include <iostream>\nint main() { return 0; }\n",
  "quality_tier": null
}
```

- Các trường bắt buộc không rỗng (`StrictStr`): `problem_id`, `source`, `source_submission_id`, `language`, `code`.
- `quality_tier`: chuỗi không rỗng hoặc `null` (file xuất thật từ `guidelet-data-system --mode references` luôn để `quality_tier: null` và đã xếp dòng theo `(problem_id, rank)` với `HUMAN` trước, `weightedTotal` giảm dần; `language ∈ {CPP, JAVA, PYTHON}`).
- Dòng sai JSON hoặc sai schema sẽ ném `ReferenceSchemaError` kèm **đường dẫn file và số dòng (1-based)**, không bỏ qua âm thầm.

### Sidecar Manifest (`require_manifest=True` mặc định)

Mặc định `RetrievalConfig.require_manifest = True`: thiếu manifest đi kèm (`<stem>.manifest.json`, `<filename>.manifest.json`, hoặc `manifest_path`) sẽ dừng ngay với `ManifestIntegrityError`. Các fixture test nội bộ không có manifest phải đặt rõ `require_manifest=False`.

`ReferenceManifest` chỉ yêu cầu `sha256` (64 hex) và `row_count` (`>= 0`) — tên trường metadata bổ sung sẽ chốt theo manifest thật của phiên EXPORT:

```json
{
  "file": "references_sample.jsonl",
  "source": "synthetic-fixture",
  "exported_at": "2026-11-19T00:00:00Z",
  "row_count": 8,
  "sha256": "<64-hex-sha256>"
}
```

- `sha256` của file JSONL lệch manifest → dừng ngay với `ManifestIntegrityError`.
- Số dòng thực tế lệch `row_count` → dừng ngay với `ManifestIntegrityError`.

## 3. Cấu hình & Quy tắc chọn lời giải (`RetrievalConfig` — Pydantic)

- `n` (`retrieval.n`, mặc định `2`, `>= 0`): số lời giải tối đa chọn cho mỗi đề. `n = 0` luôn trả về danh sách rỗng.
- `require_manifest` (mặc định `True`): bắt buộc có manifest hợp lệ.
- `language_map`: bảng ánh xạ khai báo từ ngôn ngữ đích (`cpp17`, `python3`) sang danh sách giá trị `language` của `guidelet-data-system` (gồm `CPP`, `PYTHON` và các alias; không dùng nhánh `if/elif`). Ngôn ngữ đích chưa khai báo sẽ ném `RetrievalConfigError`.
- `tier_order` (mặc định `("gold", "silver", "bronze")`): xếp **ổn định (stable sort)** chỉ theo `tier_rank`; `quality_tier = null` luôn xếp cuối. Khi đồng hạng tier (bao gồm toàn bộ `quality_tier = null`), **giữ nguyên thứ tự dòng trong file JSONL** (không sắp lại theo `source_submission_id`).
- Cô lập đề: chỉ lấy lời giải có `problem_id` khớp chính xác; không bao giờ lấy lời giải của đề khác. Đề không có lời giải phù hợp → trả về list rỗng, ghi log `INFO`, `reference_ids: ()`.
- Giới hạn độ dài (tính theo **cả bài**, không cắt giữa code):
  - `max_chars_per_solution` (mặc định `4000`): lời giải dài hơn ngưỡng bị **bỏ cả bài**.
  - `max_total_chars` (mặc định `8000`): tổng độ dài các lời giải đã chọn + lời giải kế tiếp vượt ngưỡng → **bỏ cả bài** đó, không cắt giữa code.
  - Các lời giải bị bỏ do quá dài được ghi vào `skipped_too_long` (và `skipped_too_long_count` trong `manifest_fields()` của provider).

## 4. Template Prompt Grounded

Các template grounded giữ nguyên 100% nội dung template gốc và chỉ bổ sung khối `$REFERENCES` được đánh dấu là dữ liệu không tin cậy (`untrusted data`), đồng nhất với khối `Problem (untrusted data)`:

- `codegen/prompts/p2_approaches_grounded.txt`
- `codegen/prompts/p3_code_grounded.txt`
- `codegen/prompts/p3_code_cpp17_grounded.txt`

Với `P3`, phần mở rộng yêu cầu rõ: **phải giữ đúng `Required approach` được giao; lời giải tham chiếu chỉ để tham khảo, không được chép lại**.

Khi R1 tắt, `Pilot` tiếp tục dùng template gốc nên `prompt_version` giống hệt baseline.

## 5. Kiểm tra file thật sau khi phiên EXPORT hoàn tất

Không commit file dữ liệu references thật vào repo (quy tắc S6). Khi có file thật và `data/eval-codegen-v1/selection.json`, chạy script [scripts/check_references.py](../scripts/check_references.py) (chỉ dùng API công khai của `JsonlReferenceSource`):

```powershell
uv run --no-sync python scripts/check_references.py data/references/references.jsonl --selection-json data/eval-codegen-v1/selection.json --language cpp17
```
