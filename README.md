# guidelet-codegen

Python 3.11+, khung cho module sinh nhiều Approach và code tham chiếu từ đề
Codeforces. Pilot P1–P6 gồm chọn đề từ Open-R1 cục bộ, sinh approach/code,
chấm HTTP và suy luận fidelity độc lập. 13 file cũ từ
`hauuto/CPTestcaseGenerator@fd07178` chỉ giữ để truy xuất nguồn, không dùng cho pilot.

Cài trong PowerShell tại thư mục repo:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
Copy-Item .env.example .env
```

Nếu Python trên máy lỗi `ensurepip` và `.venv` chưa có pip, dùng pip của Python
chính để cài vào môi trường vừa tạo: `python -m pip --python .venv install -e .`.

Điền `.env` để lưu cấu hình riêng. Settings chỉ đọc biến môi trường của tiến
trình, không tự nạp `.env`. Để kiểm tra, đặt biến trong PowerShell:

```powershell
$env:OLLAMA_URL = "http://localhost:11434"
$env:JUDGE_URL = "http://localhost:8000"
$env:JUDGE_API_KEY = Read-Host "Judge API key"
$env:OPENR1_ROOT = "D:\datasets\OpenR1"
.\.venv\Scripts\python.exe -m config.settings
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Pilot mới dùng `LLM_URL=https://generativelanguage.googleapis.com`,
`LLM_API_STYLE=gemini`, `LLM_MODEL=gemma-4-31b-it`, `GOOGLE_API_KEY` trong `.env`.
Đây là Gemma 4 31B qua Google AI Studio; module sinh test dùng cùng model qua
Ollama Cloud. Không dùng Ollama/OpenRouter cho run mới. `LLM_*` ưu tiên hơn
`OLLAMA_*`; fallback cũ được giữ. Xem [Gemini client](docs/gemini-client.md).

Đối với cấu hình cũ, `OLLAMA_URL`, `JUDGE_URL`, `JUDGE_API_KEY`, `OPENR1_ROOT` bắt buộc và không được
rỗng. `OLLAMA_MODEL` mặc định `gemma4:31b-cloud`; `OLLAMA_API_STYLE` mặc định
`ollama`, chỉ nhận `ollama` hoặc `openai`. URL Ollama là base URL: client tự
thêm `/api/chat` hoặc `/v1/chat/completions`. `OPENR1_ROOT` được resolve theo
gốc repo, không theo cwd; chưa kiểm tra dữ liệu tồn tại. Dùng `config.settings.load_settings()` khi cần
cấu hình; import module không yêu cầu có sẵn môi trường. CLI trả mã 2 nếu lỗi.

Pilot LLM dùng `codegen.llm.client` mới, độc lập với `testgen`:

```python
from codegen.llm.client import LLMClient

client = LLMClient.from_env(timeout_seconds=60, raw_output_dir="runs/pilot/llm")
text = client.chat("Solve the problem...", system="Return a solution.", temperature=0, seed=42)
result = client.chat_json(
    "Return an answer.",
    schema={"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]},
)
```

Module cũng có `chat(prompt, system, temperature, seed)` và
`chat_json(..., schema=...)`, đọc riêng các biến môi trường LLM.
`api_style` là gemini, ollama hoặc openai. JSON được validate bằng jsonschema;
`json_attempts` tối đa 3 lượt sinh (gồm lần đầu), retry cả lỗi parse và schema.
Với adapter cũ, mỗi lượt có `transport_attempts` tối đa 3 HTTP attempts, backoff cho 429/5xx
và lỗi mạng. Timeout là timeout I/O mỗi HTTP attempt, không phải tổng deadline.
Mỗi HTTP attempt lưu raw `.request.json`, `.response.txt` và `.meta.json`;
metadata không lưu header Authorization. Tests HTTP được mock, không gọi server thật.
Gemini dùng x-goog-api-key không lưu vào log; tách thought/answer bằng cờ
thought, chỉ parse answer. 429/503 backoff 15/30/60/120/240 giây, tối đa 5 retry.
Mặc định không gửi thinkingConfig; có thể đặt LLM_THINKING_LEVEL=high|minimal.
Manifest/report có provider, model, thinking, token/latency và retry theo bước.

Để tiếp tục P3/P5 bị lỗi, dùng `--retry-failed --steps P3,P4,P5,P6` trên cùng
run-dir. Code thành công chỉ được giữ khi hash source và prompt đầu vào khớp;
fidelity được giữ khi source/khai báo không đổi. Raw lịch sử vẫn được giữ.
P1, P4 và phép tính metric P6 giữ nguyên; CLI trả 1 nếu bước đã chạy còn lỗi bản ghi.

Pilot dùng `codegen.judge.http_client.HTTPJudgeClient`, hợp đồng OpenAPI service
đã xác minh AC/WA ngày 28/10/2026; xem [schema judge](docs/judge-http-contract.md)
và [THIRD_PARTY.md](THIRD_PARTY.md). Không import adapter Ollama/SSH cũ.

```powershell
# CLI tự nạp .env tại gốc repo; environment hiện hành có ưu tiên.
.\.venv\Scripts\python.exe scripts/pilot_codegen.py --problems 2 --approaches 3 --seed 42 --run-dir runs/smoke
# Chạy lại từ JSONL có sẵn, không sinh/chấm lại:
.\.venv\Scripts\python.exe scripts/pilot_codegen.py --steps P6 --run-dir runs/smoke
# Khi không có judge, truyền rõ --judge-mode mock (không tự rơi về mock; không tính AC giả):
.\.venv\Scripts\python.exe scripts/pilot_codegen.py --problems 2 --judge-mode mock --run-dir runs/offline
```

`--judge-mode` (mặc định `auto`): khi các bước sẽ chạy có `P4`, `auto` bắt buộc phải có
đủ `JUDGE_URL` và `JUDGE_API_KEY` không rỗng — nếu thiếu sẽ dừng ngay trước P1/LLM
(mã thoát 2) và **không** tự rơi về mock judge. Muốn chạy không cần judge thì truyền
rõ `--judge-mode mock`. Chế độ `real` dùng `HTTPJudgeClient` từ biến môi trường khi
chạy `P4`.

Các cờ khác: `--problem-ids 641/A,1225/C`, `--temperature 0.2`,
`--steps P1,P2,P3,P4,P5,P6`, `--concept-threshold 0.5`, `--dedup-threshold 0.8`.
Nếu OPENR1_ROOT trống, riêng CLI pilot dùng đường dẫn đã cung cấp cho pilot
`data/raw/open-r1/2026-10-15` và log cảnh báo; settings vẫn kiểm tra biến bắt buộc.
Chưa được chạy đủ 10 đề trước khi người dùng xác nhận.

Mỗi bước đọc JSONL, thay thế nguyên file của bước đó, không tự xóa bước sau.
Khi sửa P2/P3 phải chạy lại các bước phụ thuộc; P6 chỉ đọc dữ liệu đã ghi.
Exit 1 nếu bước P2/P3/P4/P5 đã chạy còn lỗi bản ghi; exit 2 cho lỗi cấu hình/input toàn bước.
Lỗi từng code/judge/fidelity lưu tại bản ghi và metrics.errors, không dừng các đề khác.
Manifest ghi model, seed, options, prompt, schemas, data version, git commit/dirty
và hash source; mỗi lần chạy lại có execution entry. Nếu repo chưa có HEAD thì
git_commit=null, không tự tạo commit.

Mọi bản ghi mới ở P2 (`approaches.jsonl`), P3 (`codes.jsonl`), P5 (`fidelity.jsonl`),
bản ghi P4 (`judge_results.jsonl`, mang theo từ bản ghi P3 tương ứng) và cấp run trong
`manifest.json` ghi thêm 4 trường provenance mà không đổi tên, giá trị hay vị trí các trường cũ:
`model_id` (giá trị `model` đang cấu hình), `revision` (`<model_id>@<YYYY-MM-DD>` theo ngày UTC),
`serving_mode` (`api` cho `gemini`/`openai`/`ollama` theo mapping `SERVING_MODES`), và
`prompt_version` (`<tên_template>@<sha256_12_ký_tự>` cho `p2_approaches`, `p3_code`, `p5_fidelity`;
trong `manifest.json` là dict theo khóa `P2`/`P3`/`P5`). Khi resume từ checkpoint cũ không có
4 trường này, bản ghi được giữ nguyên không điền bù; bản ghi cache đã có trường giữ nguyên
`revision` và giá trị cũ.

Không có cột constraints riêng: giữ input_format làm constraints; yêu cầu có
chữ số/dấu bất đẳng thức là heuristic được ghi manifest. Ưu tiên >=2 submission
AC phân biệt, mọi ngôn ngữ. Giữ cờ official_tests_complete: AC trên tập official
có sẵn không bảo đảm pass toàn bộ đề. Chấm TOKEN, không chạy checker sinh sẵn.
P2 yêu cầu JSON array nên dùng LLMClient.chat rồi validate jsonschema; P5 dùng
chat_json và không nhận approach. Jaccard so tập ID nguyên dạng, không dùng alias,
không tự thêm prerequisite; hai tập rỗng cho điểm 0. Loại trùng dùng greedy theo thứ
tự, cùng timeTypical và Jaccard >=0.8. Các ngưỡng/ước lượng expectsFullPass chưa hiệu chỉnh.

Trong sandbox Windows nếu thư mục TEMP không ghi được, trước khi test đặt
`$env:TMPDIR = (Resolve-Path runs).Path`; các test chỉ mock LLM/judge, không gọi mạng.

Từ vựng cố định lấy từ bảng **concept của `guidelet-data-system`**, xuất ngày
**29/10/2026**: `data/concepts.csv` có 46 concept (id, nameVi, level, category);
`data/concept_prerequisites.csv` có 56 quan hệ (conceptId, prerequisiteId).
Không tự thêm/sửa concept khi model đề xuất tên mới. Prerequisites chỉ được
kiểm tra tham chiếu/DAG và ghi provenance, không tự mở rộng tập ID so khớp.

Schema `pilot-concepts-v2` bắt buộc P2/P5 trả `unmappedConcepts` (có thể rỗng)
và `requiredConcepts` chỉ chứa ID trong enum CSV. Nếu mọi khái niệm đều ngoài
danh sách, cho phép requiredConcepts=[] và unmappedConcepts phải khác rỗng;
không ép model bịa ID để điền. Hai danh sách không được đồng thời rỗng.
Manifest giữ nguyên toàn bộ catalog, prerequisite và SHA-256 của hai CSV.
Chạy lại với schema/catalog khác sẽ bị chặn trước khi sửa artifact: các smoke
cũ dùng tên tự do phải được giữ nguyên, không trộn số liệu với lượt ID mới.

P6 bổ sung `level_consistent` (tử/mẫu chỉ gồm approach có ID đã map):
prerequisiteLevel >= max(level của requiredConcepts). Approach chỉ có unmapped
cho kết quả N/A, không được coi là nhất quán. `unmapped_rate` lấy số approach
JSON hợp lệ có unmapped khác rỗng / tổng approach JSON hợp lệ. Report liệt kê
nguyên tên và bản ghi từ P2/P5 để người dùng duyệt; không tự tạo concept.
`ac_against_expectation` liệt kê từng AC có expectsFullPass=false, kèm
concept_match của chính bản ghi (N/A nếu P5 lỗi); đây là cờ nghi lệch approach,
không thay đổi verdict hay công thức adjusted_correct_rate.

Chưa chạy smoke concept hoặc gọi mạng trước khi người dùng cấp JUDGE_URL mới.
Sau khi có URL, P1 sẽ giữ 1225/C và chọn thêm một đề có test đầy đủ bằng seed 42:

```powershell
# Chỉ chạy sau khi có JUDGE_URL mới; không dùng lại thư mục smoke cũ.
.\.venv\Scripts\python.exe -B scripts/pilot_codegen.py --problems 2 --approaches 3 --include-problem-ids 1225/C --require-complete-tests --seed 42 --run-dir runs/20261029-smoke-concepts
```

`--include-problem-ids` là danh sách bắt buộc có, phần còn lại do P1 chọn;
khác `--problem-ids` vốn chỉ chọn chính xác danh sách truyền vào. Cờ complete
chỉ áp dụng cho lượt yêu cầu nó, không thay 641/A trong các run cũ.

## Baseline M1 (eval-codegen-v1, C++17)

Tải snapshot cố định (đã nằm trong `.gitignore` tại `data/eval-codegen-v1/`):

```powershell
hf download guidelet/eval-codegen-v1 --repo-type dataset --revision c68defd4 --local-dir data/eval-codegen-v1
```

Chạy pilot baseline M1 với C++17 (bỏ qua P4 khi chưa bật judge):

```powershell
uv run --no-sync python scripts/pilot_codegen.py --problem-source eval-snapshot --eval-snapshot-dir data/eval-codegen-v1 --language cpp17 --approaches 3 --steps P1,P2,P3,P5,P6 --run-dir runs/<tên>
```

- Thêm `P4` vào `--steps` khi judge đã chạy; verdict judge trong run này là số phụ theo B15 (số chính thức chấm ở `guidelet-experiments`).
- Với `--problem-source eval-snapshot`, hệ thống kiểm tra SHA-256 của `problems.json` và `selection.json` theo `manifest.json`, lấy toàn bộ danh sách theo đúng thứ tự `selection.json` (bỏ qua `--problems` và `--seed`, không kết hợp với `--problem-ids` hay `--include-problem-ids`), và chuyển `time_limit` từ giây sang mili-giây.
- Tùy chọn mới (tất cả đều giữ nguyên hành vi mặc định cũ khi không truyền):
  - `--problem-source {openr1,eval-snapshot}` (mặc định `openr1`)
  - `--eval-snapshot-dir <path>` (bắt buộc khi `--problem-source eval-snapshot`, không dùng cùng `openr1`)
  - `--eval-snapshot-revision <rev>` (mặc định `c68defd4`)
  - `--language {python3,cpp17}` (mặc định `python3`)
- File xuất liên repo `codes_export.jsonl` được ghi atomic sau bước `P3`; chi tiết schema, xử lý bản ghi resume cũ (`null` cho trường provenance thiếu), và quy ước khóa mới trong `manifest.json` (chỉ thêm `language`, `problem_source`, `dataset_*` khi chạy khác mặc định `openr1` + `python3`) xem tại [`docs/codes-export.md`](docs/codes-export.md).

```text
codegen/
  concepts.py, data.py, languages.py, problem_sources.py, pilot.py
  llm/        client.py, ollama.py, llm_contract.py
  prompts/    p2_approaches.txt, p3_code*.txt, p5_fidelity*.txt
  judge/      http_client.py, docker_judge.py, remote_judge.py, checkers/
  fidelity/   metrics.py
config/       settings.py
schemas/
scripts/
data/pilot/
data/         concepts.csv, concept_prerequisites.csv (export 29/10/2026)
runs/         report.md
finetune/
tests/        settings, LLM, HTTP judge, dataset, pilot, baseline + fixtures ẩn danh
docs/         upstream-audit.md, judge-http-contract.md, codes-export.md
```

Các thư mục package có `__init__.py`; thư mục trống có `.gitkeep`.
Git chỉ giữ file tên `report.md` dưới `runs/`, kể cả thư mục con nhiều cấp.
Không commit `.env`, `_probe/`, dữ liệu thô hoặc secret. Tests chỉ dùng key giả.

## Groq M1 / OpenAI-compatible (B16)

See [Groq M1 configuration, quota/resume policy and post-merge PowerShell commands](docs/groq-m1.md). Offline tests only; baseline execution is a separate post-merge action.

## Harness H1 (sửa code đa vòng có phản hồi máy chấm)

Bật vòng lặp sửa code H1 (bước `PH` chạy ngay sau `P3`, không thay thế `P4`) với `--harness`, `--harness-rounds K` (mặc định `2`), và `--harness-feedback {verdict_only,failing_test}` (bắt buộc khai báo khi bật `--harness`, hai chế độ chạy ở hai `run-dir` riêng):

```powershell
uv run --no-sync python scripts/pilot_codegen.py --problem-source eval-snapshot --eval-snapshot-dir data/eval-codegen-v1 --language cpp17 --approaches 3 --harness --harness-rounds 2 --harness-feedback verdict_only --steps P1,P2,P3,PH,P5,P6 --run-dir runs/h1-verdict-only
```

- `verdict_only` chỉ đưa verdict và số lượng test theo verdict vào prompt sửa code và là **số so sánh chính**; `failing_test` đưa thêm input/expected/stdout của test sai đầu tiên từ bộ test chấm `eval-codegen-v1` (cắt theo `--harness-max-feedback-chars`) nên là **cận trên ("oracle feedback")**, không dùng làm số so sánh chính.
- Kết quả từng vòng ghi nguyên tử vào `harness.jsonl`; code thắng của mỗi cặp (vòng `AC` đầu tiên, hoặc vòng `code_valid=true` cuối cùng) được xuất ra `codes_export.jsonl` giữ nguyên đúng 14 khóa, kèm metadata harness tại `codes_export.manifest.json`.
- Cờ `--references-file PATH` và `--references-n N` cung cấp điểm gắn cho R1 (`ReferenceProvider` trong `codegen/grounding.py`); `CodegenFacade` trong `codegen/facade.py` cung cấp giao diện sinh code đơn đề cho service làn C. Xem chi tiết tại [`docs/harness.md`](docs/harness.md).

## Retrieval Grounding (R1)

Module `codegen/retrieval/` cài `JsonlReferenceSource` theo port `codegen.grounding.ReferenceProvider` (`references(problem_id, limit)`, đăng ký tên `jsonl` qua `register_jsonl_provider()`, dùng `format_references_for_prompt` của `codegen.grounding`) với cấu hình Pydantic `RetrievalConfig`, kiểm schema từng dòng, bắt buộc xác minh `sha256`/`row_count` từ manifest đi kèm (`require_manifest=True` mặc định), lọc ngôn ngữ theo bảng ánh xạ khai báo (`CPP`/`PYTHON`...), xếp hạng ổn định theo `tier_rank` (hòa giữ nguyên thứ tự file, `null` xếp cuối), và bỏ nguyên bài vượt giới hạn độ dài (`skipped_too_long`, không cắt giữa code). Các template grounded nằm tại `codegen/prompts/p2_approaches_grounded.txt`, `p3_code_grounded.txt`, `p3_code_cpp17_grounded.txt` (giữ nguyên template gốc, thêm khối `$REFERENCES` đánh dấu dữ liệu không tin cậy).

**Lưu ý đánh giá:** R1 trên `eval-codegen-v1` dùng lời giải AC của chính đề đó nên là cấu hình **"có lời giải tham chiếu"**, không phải `pass@1` thuần; báo cáo ablation phải ghi rõ. Chi tiết xem [docs/retrieval.md](docs/retrieval.md). Không commit dữ liệu references thật (S6).
