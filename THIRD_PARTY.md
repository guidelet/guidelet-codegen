# Mã nguồn bên thứ ba

Nguồn: [hauuto/CPTestcaseGenerator](https://github.com/hauuto/CPTestcaseGenerator), commit đầy đủ `fd071785636d6f397404a85a0574a220cfebec72` (`fd07178`).

Mọi file dưới đây giữ nguyên toàn bộ nội dung nguồn, chỉ thêm header ghi nguồn và đổi import như bảng. Không sao chép hoặc viết lại module phụ thuộc ngoài danh sách.

Đã đối chiếu 13 file: bỏ header và đảo ngược các đổi import trong bảng thu
được byte giống hệt `git show fd07178:<file nguồn>`. AST ngoài import cũng
được đối chiếu không đổi.

| File đích | File nguồn | Repo | Commit | Sửa gì |
| --- | --- | --- | --- | --- |
| `codegen/llm/ollama.py` | `testgen/infrastructure/llm/ollama.py` | `hauuto/CPTestcaseGenerator` | `fd07178` | Header nguồn; `from ...llm_contract import` → `from .llm_contract import`; `from ...input_recipe import` → `from testgen.input_recipe import`; `from ...progress import` → `from testgen.progress import`; `from ...structured_output import` → `from testgen.structured_output import`; `from ...throttle import` → `from testgen.throttle import` |
| `codegen/llm/llm_contract.py` | `testgen/llm_contract.py` | `hauuto/CPTestcaseGenerator` | `fd07178` | Header nguồn; `from .structured_output import` → `from testgen.structured_output import` |
| `codegen/judge/remote_judge.py` | `testgen/remote_judge.py` | `hauuto/CPTestcaseGenerator` | `fd07178` | Header nguồn; `from .domain import` → `from testgen.domain import`; `from .runtime import` → `from testgen.runtime import` |
| `codegen/judge/docker_judge.py` | `testgen/docker_judge.py` | `hauuto/CPTestcaseGenerator` | `fd07178` | Header nguồn; `from .domain import` → `from testgen.domain import`; `from .runtime import` → `from testgen.runtime import` |
| `codegen/judge/checkers/__init__.py` | `testgen/checkers/__init__.py` | `hauuto/CPTestcaseGenerator` | `fd07178` | Header nguồn; không sửa import |
| `codegen/judge/checkers/decimal_exact.py` | `testgen/checkers/decimal_exact.py` | `hauuto/CPTestcaseGenerator` | `fd07178` | Header nguồn; `from ..checker import` → `from testgen.checker import` |
| `codegen/judge/checkers/exact.py` | `testgen/checkers/exact.py` | `hauuto/CPTestcaseGenerator` | `fd07178` | Header nguồn; `from ..checker import` → `from testgen.checker import` |
| `codegen/judge/checkers/float.py` | `testgen/checkers/float.py` | `hauuto/CPTestcaseGenerator` | `fd07178` | Header nguồn; `from ..checker import` → `from testgen.checker import` |
| `codegen/judge/checkers/formatting.py` | `testgen/checkers/formatting.py` | `hauuto/CPTestcaseGenerator` | `fd07178` | Header nguồn; không sửa import |
| `codegen/judge/checkers/generated_python.py` | `testgen/checkers/generated_python.py` | `hauuto/CPTestcaseGenerator` | `fd07178` | Header nguồn; `from ..checker import` → `from testgen.checker import` |
| `codegen/judge/checkers/generated_runner.py` | `testgen/checkers/generated_runner.py` | `hauuto/CPTestcaseGenerator` | `fd07178` | Header nguồn; không sửa import |
| `codegen/judge/checkers/python_script.py` | `testgen/checkers/python_script.py` | `hauuto/CPTestcaseGenerator` | `fd07178` | Header nguồn; `from ..checker import` → `from testgen.checker import` |
| `codegen/judge/checkers/token.py` | `testgen/checkers/token.py` | `hauuto/CPTestcaseGenerator` | `fd07178` | Header nguồn; `from ..checker import` → `from testgen.checker import` |

## Phụ thuộc chưa sao chép

Các module dưới đây đã được đọc tại cùng commit để xác nhận phụ thuộc.
Import tới file đã copy dùng đường dẫn mới; import tới module chưa copy dùng
`testgen.*` để chỉ đúng implementation nguồn, không tạo stub hoặc thay logic.
Repo này không đóng gói `testgen`; import các adapter sẽ báo thiếu module nếu
chưa cung cấp package nguồn qua `PYTHONPATH`.

| File sử dụng | Module/file nguồn còn thiếu | Thành phần cần dùng |
| --- | --- | --- |
| `codegen/llm/ollama.py` | `testgen/input_recipe.py` | `COMPACT_RETRY_INSTRUCTION`, `COMPACT_WITNESS_RETRY_INSTRUCTION`, `REPAIR_WITNESS_OUTPUT_CONTRACT`, `SEMANTIC_PROBE_JSON_REMINDER`, `SEMANTIC_PROBE_RECIPE_INSTRUCTION` |
| `codegen/llm/ollama.py` | `testgen/progress.py` | `ConsoleProgress` |
| `codegen/llm/ollama.py` | `testgen/structured_output.py` | `dump_validated_response` |
| `codegen/llm/ollama.py` | `testgen/throttle.py` | `endpoint_request_gate` |
| `codegen/llm/llm_contract.py` | `testgen/structured_output.py` | `response_model_for_task` |
| `codegen/judge/docker_judge.py` | `testgen/domain.py` | `Judge`, `Result`, `Solution` |
| `codegen/judge/remote_judge.py` | `testgen/domain.py` | `Result`, `Solution` |
| Cả hai judge | `testgen/runtime.py` | `RuntimeCatalog`; module này cũng import `testgen.domain.Solution` |
| `decimal_exact.py`, `exact.py`, `float.py`, `generated_python.py`, `python_script.py`, `token.py` trong `codegen/judge/checkers/` | `testgen/checker.py` | `Checker`, `register_checker` |
| Gián tiếp từ `testgen/structured_output.py` | `testgen/coverage.py` | `TestModelResponse`; module này cũng import `testgen.domain.Case` |

`pydantic>=2.12,<3` là phụ thuộc ngoài thư viện chuẩn đã khai báo trong
`pyproject.toml`, lấy đúng ràng buộc của `requirements.txt` nguồn.

Các tài nguyên và công cụ chạy còn cần:

- `config/sandbox.json` từ nguồn: cấu hình giới hạn Docker. Do giữ nguyên
  logic `parents[1]`, bản sao `docker_judge.py` mặc định tìm tại
  `codegen/config/sandbox.json`. Có thể truyền `sandbox_config` rõ ràng theo
  constructor nguồn; chưa sửa đường dẫn mặc định.
- `config/runtimes.json` từ nguồn: catalog của `testgen.runtime.RuntimeCatalog`.
  Đường dẫn mặc định phụ thuộc vị trí package nguồn, hoặc truyền catalog đã
  cấu hình vào constructor judge.
- `scripts/remote_judge_worker.py` từ nguồn: worker SSH. Bản sao
  `remote_judge.py` giữ nguyên `parents[1]`, nên tìm worker tại
  `codegen/scripts/remote_judge_worker.py`. Chưa copy worker hoặc sửa hằng số
  `WORKER` vì ngoài phạm vi chỉ sửa import.
- Docker CLI/daemon và runtime images tương ứng catalog; Dockerfile nằm dưới
  `docker/` ở nguồn. Remote judge cần thêm `ssh`, `scp`, máy đích Windows có
  Python và Docker được cấu hình cho worker.
- `testgen.checker` tự khám phá `testgen.checkers`, không tự khám phá
  `codegen.judge.checkers`. Chưa đổi cơ chế registry; dùng cả hai bộ plugin
  trong cùng tiến trình có thể đăng ký trùng kind.

`JUDGE_URL` và `JUDGE_API_KEY` trong settings chưa gắn với judge nguồn:
`RemoteDockerJudge(build_root, host, catalog=None, sandbox_config=None)` dùng
SSH/SCP. Không bổ sung hoặc suy diễn API HTTP.

## LLM client độc lập

`codegen/llm/client.py` được viết mới, thiết kế theo `ollama.py@fd07178`,
không sao chép. Không thêm file vendored nào. Khảo sát đệ quy cho thấy 6
file hỗ trợ cần bổ sung, gồm `domain.py`, nên chọn nhánh client độc lập theo
quy tắc của dự án. Bảng import và giao thức judge đầy đủ ở
[khảo sát nguồn](docs/upstream-audit.md).

## HTTP judge client cho pilot

`codegen/judge/http_client.py` viết mới: **hợp đồng lấy từ OpenAPI service đang
chạy, 28/10/2026; khác fd07178**. Không sao chép implementation từ repo nguồn.
Request được đối chiếu với OpenAPI, response đối chiếu bằng một POST live có
kết quả AC và WA. OpenAPI chỉ khai báo response 200 là object tự do; các trường
`results` lấy từ mẫu live, không được suy diễn từ SSH judge.

Fixture ẩn danh `tests/fixtures/judge_openapi.json` chứa route và schema liên
quan, không chứa server URL/key. `tests/fixtures/judge_response.json` là mẫu
AC/WA đã bỏ thông tin kết nối. Chi tiết: [hợp đồng judge](docs/judge-http-contract.md).

## Gemini adapter (28/10/2026)

`codegen/llm/client.py` bổ sung implementation mới cho Gemini generateContent,
không sao chép SDK hoặc implementation từ bên thứ ba. Request fields được
đối chiếu tài liệu Google; tách thought/answer được xác minh bằng response
live tại `_probe/gemini_sample.json`. Tài liệu, cấu hình thinking và cách đếm
token: [Gemini client](docs/gemini-client.md). Không đổi các file vendored.
