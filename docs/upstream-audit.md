# Khảo sát CPTestcaseGenerator@fd07178

Commit đã đọc: `fd071785636d6f397404a85a0574a220cfebec72`.
Số dòng bên dưới là dòng nguồn, chưa thêm header của bản sao.

## A. Chuỗi import LLM ở cấp module

| File nguồn | Import nội bộ testgen trực tiếp | Chuỗi đệ quy còn lại |
| --- | --- | --- |
| `testgen/throttle.py` | Không | Không |
| `testgen/progress.py` | Không | Không |
| `testgen/structured_output.py` | Dòng 16: `from .coverage import TestModelResponse` | `testgen/coverage.py:10`: `from .domain import Case`; `testgen/domain.py` không import nội bộ |
| `testgen/input_recipe.py` | Không có import | Không |

Cần bổ sung **6 file**: `throttle.py`, `progress.py`, `structured_output.py`,
`coverage.py`, `domain.py`, `input_recipe.py`. Tính cả hai file LLM đã copy
(`ollama.py`, `llm_contract.py`), closure là **8 file testgen**.
`testgen/__init__.py` rỗng; nếu vendor và chuyển import tương đối thì không
cần giữ package testgen.

Chuỗi đụng `domain`, nên chọn nhánh **không copy thêm**.
`codegen/llm/client.py` là implementation mới, không import `testgen`.
Bản sao `ollama.py` cũ được giữ nguyên để truy xuất nguồn, vẫn thiếu phụ
thuộc; entry point pilot mới là `codegen.llm.client`.

## B. Giao thức judge thực tế

`testgen/remote_judge.py:38–56` chạy `ssh … <host> python
.testgen_remote_judge_worker.py`, gửi `json.dumps(payload)` vào stdin và đọc
JSON từ stdout. Worker được SCP ở dòng 27–35. **Không có URL path, HTTP
method, HTTP header hoặc API key.**

| Request field của execute_many | Kiểu | Cách tạo |
| --- | --- | --- |
| `action` | string | Luôn `"run_many"` |
| `run_id` | string | SHA-256 của chuỗi build root, lấy 20 ký tự; `_request` thêm tại dòng 39 |
| `work_key` | string | SHA-256 của chuỗi work path, lấy 20 ký tự |
| `image` | string | Tag Docker image đã chọn khi compile |
| `command` | string | Lệnh execute lấy từ runtime catalog |
| `inputs` | array of string | `[value for _, value in cases]`; không gửi `case_id` hay expected output |
| `timeout` | integer | `limits["run_timeout_seconds"]`, đơn vị giây |
| `limits` | object | Toàn bộ sandbox config hiện hành |
| `source_name` | string, có điều kiện | Tên file duy nhất trong source dir; chỉ gửi khi work key chưa đồng bộ |
| `source_b64` | string, có điều kiện | Base64 của byte file source; cùng điều kiện source_name |

Body được tạo ở `remote_judge.py:94–103`. Không có trường source dạng text
hoặc trường `language`. `RuntimeCatalog.resolve()` trong `testgen/runtime.py`
chọn runtime bằng cặp `(solution.language, solution.dialect)`.

Trước batch phải compile: `DockerJudge.compile()` tại dòng 76–97 chọn image,
chép file với tên `runtime.source_file`, rồi gọi override `RemoteDockerJudge._run`
bằng `runtime.compile`. `_run` tạo request `action: "run"` với các trường
`work_key`, `image`, `command`, `input: ""`, `timeout` (compile timeout),
`limits`, cộng `run_id` và source khi chưa đồng bộ. Response một lần chạy là
object `{code, out, err, timed_out}`. Sau compile thành công, `_compiled` giữ
work/image/lệnh execute; work key thường đã đồng bộ nên batch không gửi lại source.

Sandbox config từ `config/sandbox.json` của nguồn:

| Field | Kiểu / mặc định nguồn |
| --- | --- |
| `memory` | string, `"512m"` |
| `cpus` | string, `"1"` |
| `pids_limit` | integer, `64` |
| `tmpfs_size` | string, `"32m"` |
| `compile_timeout_seconds` | integer, `90` |
| `run_timeout_seconds` | integer, `5` |
| `docker_startup_grace_seconds` | integer, `30` |
| `container_cleanup_timeout_seconds` | integer, `15` |
| `stdout_limit_bytes` | integer, `65536` |
| `stderr_limit_bytes` | integer, `8192` |

`DockerJudge.apply_sandbox_spec()` tại dòng 27–32 kẹp thời gian đề ở
0,1–60 giây, RAM 32–4096 MiB; timeout chạy là `ceil(1.5 * time_limit)` với
tối thiểu 1 giây. Worker tiếp tục kẹp timeout request vào 1–120 giây, startup
grace vào 1–120 giây và cleanup timeout vào 1–60 giây.

| Response field | Kiểu | Ý nghĩa |
| --- | --- | --- |
| `runs` | array of object | Kết quả từng input, giữ nguyên thứ tự |
| `runs[i].code` | integer | Exit code của Docker invocation |
| `runs[i].out` | string | Stdout đã decode UTF-8, errors=replace |
| `runs[i].err` | string | Stderr đã decode UTF-8, errors=replace |
| `runs[i].timed_out` | boolean | Timeout chạy; worker đổi wall timeout Docker thành INFRA riêng |
| `error` | string, thay response bình thường | `"<ExceptionType>: <message>"` nếu worker gặp exception |

Response batch được tạo tại `scripts/remote_judge_worker.py:162–165`,
response mỗi test tại dòng 24–49 và 117–130. **Không có elapsed time, memory
usage hay verdict trong response.** Output bị cắt bằng slicing chuỗi theo
`stdout_limit_bytes`/`stderr_limit_bytes` (sau decode, thực tế là số ký tự).

`remote_judge.py:118–120` tự tạo Result: ưu tiên `timed_out → TLE`, tiếp
theo `code == 125 → INFRA`, `code == 0 → PASS`, còn lại `RE`. Không gửi
expected output và không so đáp án ở đây. Lỗi compile được xử lý riêng thành
`INFRA` hoặc `CE` trong `DockerJudge.compile()`.

Xử lý batch/lỗi trong nguồn:

- Cases rỗng trả `[]`; chưa compile trả INFRA cho từng case, không gửi batch.
- Source chưa sync mà không có đúng một file: cả batch trả INFRA.
- Worker nhận tối đa 1000 inputs, mỗi input phải là string; không có cơ chế
  chia lô 200. Source decode base64 có giới hạn 4 MiB.
- Timeout SSH của batch là `len(cases) * (run_timeout + startup_grace + cleanup_timeout + 25)`.
- `_request` chuyển lỗi subprocess, timeout, exit status khác 0, JSON không
  hợp lệ hoặc response có error thành RuntimeError.
- `execute_many` bắt KeyError/RuntimeError quanh lấy runs và kiểm tra số
  lượng; chuyển cả batch thành INFRA nếu thiếu runs hoặc số lượng sai.
- Đọc trường của từng phần tử runs nằm ngoài khối bắt lỗi trên; phần tử sai
  cấu trúc có thể làm KeyError/TypeError thoát ra.
- Không tự retry lỗi mạng trong nguồn.

Chưa viết `codegen/judge/http_client.py`: cần hợp đồng HTTP thật về endpoint,
auth, body/response, cách chọn language, định dạng test và giới hạn tài nguyên.
Không thể khẳng định schema HTTP theo remote judge khi nguồn chỉ định nghĩa
JSON qua SSH. Không gọi judge thật.
