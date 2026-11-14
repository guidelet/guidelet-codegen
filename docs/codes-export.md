# Hợp đồng xuất code `codes_export.jsonl`

`codes_export.jsonl` là file giao diện giữa `guidelet-codegen` và repo chấm thực nghiệm `guidelet-experiments`. File được tạo ở `<run_dir>/codes_export.jsonl` ngay sau bước `P3` và là hợp đồng dữ liệu liên repo.

## 1. Quy tắc tạo file và lọc bản ghi

- **Thời điểm & cách ghi:** Được ghi ở cuối `Pilot.p3()` bằng `write_jsonl` (ghi UTF-8 LF ra file tạm `.tmp` rồi `replace()` nguyên tử).
- **Điều kiện xuất:** Chỉ xuất các bản ghi P3 có `code_valid == true` và `source` là chuỗi không rỗng (sau `.strip()`). Bản ghi sinh code lỗi (`code_valid == false` hoặc có `code_error`) không được đưa vào file xuất.
- **Thứ tự `approach_index`:** Chỉ số nguyên bắt đầu từ `0` (`0-based`) theo thứ tự xuất hiện của approach cho **cùng một `problem_id`** trong `approaches.jsonl` (kết quả bước P2). Mỗi `problem_id` đánh lại từ `0`.
- **Tái sử dụng / resume bản ghi cũ thiếu provenance:** Khi chạy lại với bản ghi P3 cũ vốn chưa lưu đủ provenance (`model_id`, `revision`, `serving_mode`, `prompt_version`, `source_sha256`), hệ thống vẫn xuất dòng code hợp lệ đó nhưng để nguyên giá trị `null` cho các trường bị thiếu, **không** suy ngược hoặc điền bù từ cấu hình hiện tại.
- **Nguồn `openr1` vs `eval-snapshot`:**
  - Khi `--problem-source openr1`, `dataset_id` và `dataset_revision` có giá trị `null`.
  - Khi `--problem-source eval-snapshot`, `dataset_id` là `"guidelet/eval-codegen-v1"` và `dataset_revision` lấy từ `--eval-snapshot-revision` (mặc định `"c68defd4"`).

## 2. Schema từng dòng (14 trường)

Mỗi dòng là một JSON object chứa đúng 14 khóa sau:

| Trường | Kiểu JSON | Có thể `null`? | Nguồn gốc & ý nghĩa |
| --- | --- | --- | --- |
| `problem_id` | `string \| null` | Có (thực tế luôn `string`) | ID đề bài (ví dụ `"1263/C"`), lấy từ bản ghi P3. |
| `approach_index` | `integer \| null` | Có | Thứ tự 0-based của `approach_id` trong `approaches.jsonl` cho riêng `problem_id` đó; `null` nếu không khớp được trong P2. |
| `approach_id` | `string \| null` | Có (thực tế luôn `string`) | Mã approach trong P2 (ví dụ `"A1"`, `"A2"`, `"A3"`). |
| `language` | `string` | Không | Ngôn ngữ đích đã chọn (ví dụ `"cpp17"` hoặc `"python3"`), lấy từ bản ghi P3 hoặc fallback tùy chọn `language` của run nếu bản ghi cũ không có khóa này. |
| `source` | `string` | Không | Mã nguồn đã trích xuất hợp lệ từ output LLM của bước P3. |
| `source_sha256` | `string \| null` | Có (bản ghi resume cũ) | SHA-256 hex của chuỗi `source` (UTF-8). |
| `model_id` | `string \| null` | Có (bản ghi resume cũ) | Định danh model đã sinh bản ghi P3 đó. |
| `revision` | `string \| null` | Có (bản ghi resume cũ) | Chuỗi revision gắn model/ngày UTC lúc sinh bản ghi P3. |
| `serving_mode` | `string \| null` | Có (bản ghi resume cũ) | Chế độ phục vụ LLM (ví dụ `"api"`). |
| `prompt_version` | `string \| null` | Có (bản ghi resume cũ) | Tên template và 12 ký tự đầu SHA-256 của prompt P3 (ví dụ `"p3_code_cpp17@0123456789ab"`). |
| `dataset_id` | `string \| null` | Có (`null` với `openr1`) | `"guidelet/eval-codegen-v1"` khi dùng `eval-snapshot`, `null` khi dùng `openr1`. |
| `dataset_revision` | `string \| null` | Có (`null` với `openr1`) | Giá trị `--eval-snapshot-revision` khi dùng `eval-snapshot` (mặc định `"c68defd4"`), `null` khi dùng `openr1`. |
| `run_id` | `string` | Không | Tên thư mục cuối của run (`run_dir.name`). |
| `created_at` | `string \| null` | Có (nếu thiếu manifest) | Timestamp ISO-8601 `created_at` đọc từ `manifest.json` của run. |

## 3. Quy ước khóa mới trong `manifest.json`

Để bảo toàn tương thích tuyệt đối với bộ snapshot test mặc định (`openr1` + `python3`), các khóa mới trong `manifest.json` chỉ được ghi khi run **khác mặc định** (`--problem-source eval-snapshot` hoặc `--language` khác `python3`):

- Khi chạy mặc định (`--problem-source openr1 --language python3`): `manifest.json` giữ nguyên 31 khóa nền cũ (không thêm `language`, `problem_source`, `dataset_*`), còn `codes_export.jsonl` vẫn được xuất bình thường sau P3 với `dataset_id: null` và `dataset_revision: null`.
- Khi chạy với `--problem-source eval-snapshot` hoặc `--language cpp17`: `manifest.json` ghi thêm `language`, `problem_source`, và (với `eval-snapshot`) `dataset_id`, `dataset_revision`, `dataset_files_sha256`, `dataset_problem_count`.

## 4. Ví dụ giá trị giả (`codes_export.jsonl`)

Dòng 1: bản ghi C++17 mới từ `eval-snapshot`. Dòng 2: bản ghi resume cũ thiếu provenance nên các trường provenance là `null`:

```json
{"problem_id": "1263/C", "approach_index": 0, "approach_id": "A1", "language": "cpp17", "source": "#include <iostream>\nint main() { return 0; }\n", "source_sha256": "deadbeef0123456789abcdef0123456789abcdef0123456789abcdef01234567", "model_id": "gemma4:31b-cloud", "revision": "gemma4:31b-cloud@2026-11-13", "serving_mode": "api", "prompt_version": "p3_code_cpp17@0123456789ab", "dataset_id": "guidelet/eval-codegen-v1", "dataset_revision": "c68defd4", "run_id": "baseline-m1-demo", "created_at": "2026-11-13T00:00:00+07:00"}
{"problem_id": "1263/C", "approach_index": 2, "approach_id": "A3", "language": "cpp17", "source": "#include <iostream>\nint main() { return 0; }\n", "source_sha256": null, "model_id": null, "revision": null, "serving_mode": null, "prompt_version": null, "dataset_id": "guidelet/eval-codegen-v1", "dataset_revision": "c68defd4", "run_id": "baseline-m1-demo", "created_at": "2026-11-13T00:00:00+07:00"}
```

## 5. Đối chiếu schema và B15/B16 (15/11/2026)

Nguồn đối chiếu là **nguyên văn người dùng cung cấp** trong chat “Kiểm tra Docker
Windows”: Decision log B15/B16 (tin nhắn `b951d75b-81d8-4c4d-90a3-18db273a1a2b`)
và Schema codes_export (tin nhắn `90821922-579a-4234-9d58-19d41bf4ddea`). Bản tóm
tắt schema xác nhận tài liệu tracked này và implementation tại `8b8bbff` là nguồn gốc.
Không cần có file local để xác nhận đã đọc nội dung do người dùng cung cấp.

Hợp đồng vẫn đúng 14 khóa ở trên. Khi tính `approach_index`, mọi dòng P2 có
`problem_id` và `approach_id` là chuỗi đều chiếm một vị trí, kể cả dòng lỗi.
Cặp ID trùng dùng chỉ số của lần xuất hiện đầu tiên; không khớp P2 thì `null`.
Lọc code P3 lỗi không đánh lại số các approach còn lại. Ví dụ A1 lỗi và A2 hợp lệ
thì A2 vẫn có chỉ số 1, không phải 0. pass@1 do phía experiments tính trên approach
đầu tiên của đề; không lấy approach đầu tiên sinh thành công. AC của mọi approach
báo cáo riêng. Không thêm token telemetry hoặc giá trị dự trù ngân sách vào export.
