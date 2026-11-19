# Reference Solution Retrieval (R1)

Module `codegen/retrieval/` cung cấp nguồn lời giải tham chiếu từ file JSONL (`JsonlReferenceSource`) cho cấu hình **R1 (Retrieval-Grounded Codegen)**, gắn vào port `codegen/grounding.py` (làn A) dưới tên registry `jsonl`.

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
  "language": "GNU C++17",
  "code": "#include <iostream>\nint main() { return 0; }\n",
  "quality_tier": "gold"
}
```

- Các trường bắt buộc không rỗng (`StrictStr`): `problem_id`, `source`, `source_submission_id`, `language`, `code`.
- `quality_tier`: chuỗi không rỗng hoặc `null`.
- Dòng sai JSON hoặc sai schema sẽ ném `ReferenceSchemaError` kèm **đường dẫn file và số dòng (1-based)**, không bỏ qua âm thầm.

### Sidecar Manifest (tùy chọn)

Nếu có file manifest đi kèm (`<stem>.manifest.json`, `<filename>.manifest.json`, hoặc đường dẫn truyền qua `manifest_path`), hệ thống kiểm tra bằng `ReferenceManifest`:

```json
{
  "file": "references_sample.jsonl",
  "source": "guidelet-data-system",
  "exported_at": "2026-11-19T00:00:00Z",
  "row_count": 8,
  "sha256": "<64-hex-sha256>"
}
```

- `sha256` của file JSONL lệch manifest → dừng ngay với `ManifestIntegrityError`.
- Số dòng thực tế lệch `row_count` → dừng ngay với `ManifestIntegrityError`.

## 3. Cấu hình & Quy tắc chọn lời giải (`RetrievalConfig`)

- `n` (`retrieval.n`, mặc định `2`, `>= 0`): số lời giải tối đa chọn cho mỗi đề. `n = 0` luôn trả về danh sách rỗng.
- `language_map`: bảng ánh xạ khai báo từ ngôn ngữ đích (`cpp17`, `python3`) sang danh sách giá trị `language` của `guidelet-data-system` (so khớp không phân biệt hoa/thường và khoảng trắng thừa; không dùng nhánh `if/elif`). Ngôn ngữ đích chưa khai báo sẽ ném `RetrievalConfigError`.
- `tier_order` (mặc định `("gold", "silver", "bronze")`): thứ tự ưu tiên `quality_tier`. Các tier khác không nằm trong `tier_order` xếp sau các tier đã khai báo (theo thứ tự từ điển), và `quality_tier = null` luôn xếp cuối cùng. Đồng hạng tier được phá hòa tất định theo `source_submission_id` tăng dần.
- Cô lập đề: chỉ lấy lời giải có `problem_id` khớp chính xác; không bao giờ lấy lời giải của đề khác. Đề không có lời giải phù hợp → trả về list rỗng, ghi log `INFO`, `reference_ids: []`.
- Giới hạn độ dài:
  - `max_chars_per_solution` (mặc định `4000`): cắt từng lời giải vượt ngưỡng.
  - `max_total_chars` (mặc định `8000`): giới hạn tổng số ký tự của tất cả lời giải đưa vào một prompt.
  - Bất kỳ lời giải nào bị cắt (hoặc bị loại vì hết ngân sách tổng ký tự) đều bật cờ `truncated = True` trên đối tượng tương ứng và trên `ReferenceSelection`.

## 4. Template Prompt Grounded

Các template grounded giữ nguyên 100% nội dung template gốc và chỉ bổ sung khối `$REFERENCES` được đánh dấu là dữ liệu không tin cậy (`untrusted data`), đồng nhất với khối `Problem (untrusted data)`:

- `codegen/prompts/p2_approaches_grounded.txt`
- `codegen/prompts/p3_code_grounded.txt`
- `codegen/prompts/p3_code_cpp17_grounded.txt`

Với `P3`, phần mở rộng yêu cầu rõ: **phải giữ đúng `Required approach` được giao; lời giải tham chiếu chỉ để tham khảo, không được chép lại**.

Khi R1 tắt, `Pilot` tiếp tục dùng template gốc nên `prompt_version` giống hệt baseline.

## 5. Kiểm tra file thật sau khi phiên EXPORT hoàn tất

Không commit file dữ liệu references thật vào repo (quy tắc S6). Khi có file thật và `data/eval-codegen-v1/selection.json`, chạy kiểm tra schema và thống kê phủ đề:

```powershell
uv run --no-sync python -c "
import json
from pathlib import Path
from codegen.retrieval import analyze_references_file

selection = json.loads(Path('data/eval-codegen-v1/selection.json').read_text(encoding='utf-8'))
eval_ids = [item['id'] for item in selection['selection']]
stats = analyze_references_file('data/references/references.jsonl', eval_problem_ids=eval_ids, target_language='cpp17')
print(stats)
"
```
