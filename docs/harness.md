# Harness H1 — Vòng lặp sửa code đa vòng có phản hồi máy chấm

Tài liệu này mô tả thiết kế, quy ước thực nghiệm, phân loại lỗi và hợp đồng dữ liệu của bước **`PH` (Harness H1)** trong `codegen/harness/`, cùng điểm gắn **`ReferenceProvider` (R1)** trong `codegen/grounding.py` và **`CodegenFacade`** trong `codegen/facade.py`.

## 1. Quy ước thực nghiệm: `verdict_only` (số chính) vs `failing_test` (cận trên / oracle feedback)

Khi chạy trên snapshot đánh giá cố định `guidelet/eval-codegen-v1`, máy chấm (`PilotJudge`, URL cấu hình qua `JUDGE_URL`) chấm trực tiếp trên bộ test chính thức của `eval-codegen-v1`:

- **`verdict_only` (số so sánh chính):** Chỉ đưa `verdict` tổng (`WA`, `RE`, `TLE`, `CE`, `MLE`, `OLE`), số lượng test theo từng verdict (`counts`) và `compileError` (nếu là `CE`, cắt theo `harness.max_feedback_chars`) vào prompt sửa code, tuyệt đối **không** đưa `input`, `expected_output` hay `stdout` của bất kỳ test nào. Đây là **số so sánh chính** của thực nghiệm ablation H1.
- **`failing_test` (cận trên — "oracle feedback"):** Đưa `verdict`, `counts` kèm `input`, `expected_output` và `stdout` của test sai đầu tiên từ **chính bộ test chấm `eval-codegen-v1`** (cắt độ dài tối đa theo `harness.max_feedback_chars`). Vì mô hình nhìn thấy trực tiếp test của bộ chấm đánh giá trong vòng sửa, kết quả của `failing_test` chỉ đóng vai trò **cận trên ("oracle feedback")**, **không dùng làm số so sánh chính**.

Mỗi run chỉ được dùng **một** chế độ feedback (`harness.feedback` bắt buộc khai báo, không có giá trị mặc định theo quy tắc C1). Hai chế độ phải chạy trên **hai `run-dir` riêng biệt**; nếu resume cùng `run-dir` với chế độ feedback khác, hệ thống dừng ngay và báo lỗi `HarnessConfigError`, không ghi đè `manifest.json` hay `harness.jsonl`.

## 2. Thiết kế và luồng vòng lặp (`codegen/harness/`)

- **Template Method (`RepairLoopTemplate` — A5):** Cố định khung vòng lặp `0..K` cho từng cặp `(problem_id, approach_id)`:
  - Vòng `0`: lấy code gốc từ bước `P3` (`codes.jsonl`), gửi máy chấm.
  - Nếu đạt `AC` hoặc đã hết `K` vòng sửa (`K = harness.max_repair_rounds`, mặc định `2`), dừng vòng lặp của cặp đó.
  - Nếu verdict là `WA`, `CE`, `RE`, `TLE`, `MLE` hoặc `OLE` và còn lượt sửa (`round < K`), định dạng phản hồi qua `FeedbackStrategy`, dựng prompt sửa từ `codegen/prompts/p3_repair_cpp17.txt` (hoặc `p3_repair.txt`), gọi LLM sinh code mới và chấm lại.
  - Hai lớp cài đặt cụ thể: `PilotHarnessRunner` (ghi checkpoint nguyên tử ra `harness.jsonl` và sidecar kết quả chấm) và `FacadeHarnessRunner` (chạy trong bộ nhớ cho `CodegenFacade`).
- **Strategy + Registry (`FeedbackStrategy` — A4):** Đăng ký trong `FEEDBACK_STRATEGY_REGISTRY` với hai chiến lược `verdict_only` (`VerdictOnlyFeedbackStrategy`) và `failing_test` (`FailingTestFeedbackStrategy`).
- **Dependency Injection (A7):** Mọi phụ thuộc (`llm`, `judge`, `config`, `feedback_strategy`, `language_spec`, `clock`) được truyền qua constructor; các lớp trong `codegen/harness/` không đọc `os.environ`.

## 3. Phân loại lỗi và cơ chế Resume

1. **Verdict `WA` / `CE` / `RE` / `TLE` / `MLE` / `OLE`:** Chuyển sang vòng sửa tiếp theo (nếu `round < K`). Với `CE` (kể cả response v1.1 hoặc `compileError` + `results: []`), feedback kèm `compileError` cắt theo `max_feedback_chars`.
2. **Lỗi hạ tầng của máy chấm (`JudgeError`, lỗi mạng, HTTP 5xx hết lượt retry, HTTP 401/422):**
   - **Dừng toàn bộ job ngay lập tức**, ghi bản ghi checkpoint của vòng lỗi (`verdict: null`, `error: "<JudgeError...>"`) vào `harness.jsonl` (hoặc `judge_results.jsonl` ở `P4`), cập nhật `manifest.json` và trả mã thoát `2`.
   - Tuyệt đối **không** biến lỗi hạ tầng thành `WA` và **không** chạy tiếp sang approach hay đề khác (E3).
3. **Lỗi kiểm đầu vào phía client trước khi gửi máy chấm (`ValueError` về độ dài/giới hạn hợp đồng trong `HTTPJudgeClient`):**
   - Là lỗi theo đề (áp dụng cho cả `PH` và `P4`): ghi `error: "judge_input_invalid"`, `verdict: null` vào bản ghi/vòng tương ứng, dừng cặp đó (nếu là `PH`) và **tiếp tục chạy các đề khác**.
4. **Lỗi LLM khi sửa (không trích xuất được code hợp lệ):**
   - Ghi dòng vòng đó vào `harness.jsonl` với `code_valid: false`, `verdict: null`, kèm thông tin `error`.
   - Dừng vòng lặp sửa của riêng cặp `(problem_id, approach_id)` đó và giữ lại code của vòng hợp lệ (`code_valid: true`) gần nhất trước đó.
5. **`BudgetStop` (hết hạn mức quota cục bộ/provider):**
   - Giữ nguyên cơ chế B16: bảo toàn checkpoint các vòng đã xong trong `harness.jsonl`, ghi `quota_stop` vào `manifest.json`, và thoát với mã `3`.
6. **Resume theo khóa `(problem_id, approach_id, round)`:**
   - Sau mỗi vòng, `harness.jsonl` được ghi nguyên tử (`.tmp` + `replace()`).
   - Khi chạy lại trên cùng `run-dir` với cùng `feedback_mode`, hệ thống bỏ qua các vòng đã có `verdict` hợp lệ (`AC`/`WA`/`CE`/`RE`/`TLE`/`MLE`/`OLE`), `error == null`, `code_valid == true` và khớp `prompt_sha256`.

## 4. Schema `harness.jsonl`, `codes_export.jsonl` và `codes_export.manifest.json`

### 4.1. `harness.jsonl`
Mỗi dòng tương ứng với một vòng chấm/sửa của một cặp `(problem_id, approach_id)`:
- `problem_id`, `approach_id`, `approach_index`, `round`
- `code_valid`, `source`
- `verdict`, `counts`, `failing_test_id` (`null` nếu `AC` hoặc không có test đơn lẻ)
- `source_sha256`, `prompt_sha256`
- `model_id`, `revision`, `serving_mode`, `prompt_version` (vòng 0 mang `prompt_version` của `P3`; vòng sửa `>= 1` mang `prompt_version` riêng của template sửa, ví dụ `p3_repair_cpp17@<sha12>`)
- `feedback_mode` (`"verdict_only"` hoặc `"failing_test"`)
- `judged_at` (timestamp ISO-8601 theo múi giờ **UTC**, P10)
- `error` (`null` nếu vòng hoàn tất bình thường)

### 4.2. Quy tắc chọn code cuối & hợp đồng `codes_export.jsonl`
- Với mỗi cặp `(problem_id, approach_id)`, code xuất ra là **code của vòng `AC` đầu tiên**; nếu không có vòng nào đạt `AC` thì lấy **code của vòng cuối cùng có `code_valid == true`**.
- File `codes_export.jsonl` giữ **đúng 14 khóa** theo hợp đồng tại [`docs/codes-export.md`](codes-export.md), không thêm bất kỳ khóa mới nào.
- Toàn bộ metadata của H1 (`harness_enabled`, `feedback_mode`, `max_repair_rounds`, `max_feedback_chars`, `harness_config_sha`, tổng số vòng `rounds` và danh sách `pairs`) được ghi vào file riêng `<run_dir>/codes_export.manifest.json`.

## 5. Điểm gắn R1 (`codegen/grounding.py`) và `CodegenFacade` (`codegen/facade.py`)

- **Grounding Port (R1):** `ReferenceProvider(Protocol)` và `NullReferenceProvider` (mặc định). Khi provider khác `NullReferenceProvider` và `--references-n N > 0`, bước `P2` và `P3` dùng template `<tên>_grounded.txt` (có biến `$REFERENCES`) và ghi `reference_provider`, `reference_ids` vào bản ghi `P2`/`P3` (không thêm vào `codes_export.jsonl`). Khi tắt R1, prompt và `prompt_version` của `P2`/`P3` trùng từng byte với baseline `main@dd37ac1`.
- **Facade cho làn C (`CodegenFacade`):** Nhận `PilotLLM`, `PilotJudge`, `ReferenceProvider`, `FacadeConfig` qua constructor; hàm `generate_approaches(request: ApproachRequest) -> ApproachResult` chạy `P2 → P3 → (H1 nếu bật)` cho một đề trực tiếp trong bộ nhớ và ánh xạ lỗi sang `InvalidProblem`, `LLMUnavailable`, `JudgeUnavailable`, `QuotaExhausted` (E2).

## 6. Lệnh chạy CLI

Chạy hai chế độ feedback của H1 trên hai `run-dir` riêng biệt (bước `PH` tự động chạy ngay sau `P3`, không thay thế `P4`):

```powershell
# 1. Chế độ so sánh chính: verdict_only
uv run --no-sync python scripts/pilot_codegen.py `
  --problem-source eval-snapshot --eval-snapshot-dir data/eval-codegen-v1 `
  --language cpp17 --approaches 3 `
  --harness --harness-rounds 2 --harness-feedback verdict_only `
  --steps P1,P2,P3,PH,P5,P6 --run-dir runs/h1-verdict-only

# 2. Chế độ cận trên (oracle feedback): failing_test
uv run --no-sync python scripts/pilot_codegen.py `
  --problem-source eval-snapshot --eval-snapshot-dir data/eval-codegen-v1 `
  --language cpp17 --approaches 3 `
  --harness --harness-rounds 2 --harness-feedback failing_test `
  --steps P1,P2,P3,PH,P5,P6 --run-dir runs/h1-failing-test
```
