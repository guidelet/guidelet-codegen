# Hợp đồng HTTP `v1` — guidelet-codegen service

Phiên bản hợp đồng: **`v1`** (tiền tố đường dẫn `/v1/`, trường `contract_version` trong `/healthz`).
Mọi thay đổi không tương thích (đổi/xoá trường, đổi ngữ nghĩa, đổi mã lỗi) ⇒ tăng phiên bản (`/v2/`); `v1` giữ nguyên.

## Địa chỉ kết nối và giờ hoạt động (A6000)

- **Host Tailscale:** `100.100.88.46` (`a6000`). Service chỉ bind `127.0.0.1:8090` trên A6000 (**không** bật Tailscale Serve):
  - Từ máy ngoài (Khôi): mở SSH port-forward qua tài khoản `thanhkhoi`:
    ```bash
    ssh -N -L 8090:127.0.0.1:8090 thanhkhoi@100.100.88.46
    # Sau khi forward, gọi http://127.0.0.1:8090
    ```
  - Khi `KtoxzJudge` chạy trực tiếp trên A6000: gọi thẳng `http://127.0.0.1:8090` (không cần tunnel).
- **Giờ hoạt động hằng ngày:** **12:00–05:50 (+07)** (`guidelet-start.timer` bật vLLM + service lúc `12:00`, `guidelet-stop.timer` dừng service rồi vLLM lúc `05:50`). Ngoài khung giờ này (05:50–12:00) service ngừng chạy để tránh tự bật lại ngoài giờ làm việc.

## Xác thực

- Header `X-API-Key: <key>` **bắt buộc** cho mọi đường dẫn `/v1/*`. `/healthz` không cần key.
- Thiếu hoặc sai key ⇒ `401 UNAUTHORIZED`.
- Sinh key (≥ 32 ký tự): `python -c "import secrets;print(secrets.token_urlsafe(32))"`.
- Người vận hành đặt key vào `SERVICE_API_KEY` trong `.env` trên máy chủ (`chmod 600`) và gửi key cho bên gọi qua kênh riêng tư (tin nhắn trực tiếp, không dán vào issue/PR/chat nhóm). Đổi key = sửa `.env` rồi khởi động lại service.

## Endpoint

| Method | Đường dẫn | Mục đích | Thành công |
|---|---|---|---|
| POST | `/v1/approaches` | Tạo job sinh hướng giải | `202` |
| GET | `/v1/jobs/{job_id}` | Xem trạng thái/kết quả job | `200` |
| GET | `/healthz` | Sức khoẻ service và phụ thuộc | `200` / `503` |

## POST `/v1/approaches`

Body JSON (trường lạ bị từ chối):

| Trường | Kiểu | Bắt buộc | Giới hạn / mặc định |
|---|---|---|---|
| `problem.problem_id` | string | **có khi `options.references=true`** | 1–128 ký tự; dùng để tra cứu references |
| `problem.statement` | string | có | 1–20 000 ký tự |
| `problem.input_format` | string | không | ≤ 20 000, mặc định `""` |
| `problem.output_format` | string | không | ≤ 20 000, mặc định `""` |
| `problem.examples` | array `{input, output}` | có | 1–10 phần tử; mỗi chuỗi ≤ 100 000 |
| `problem.time_limit_ms` | int | có | 100–20 000 |
| `problem.memory_limit_mb` | int | có | 16–2048 |
| `problem.tests` | array `{input, output}` | **có, không rỗng, khi `harness=true`** | ≤ 200 phần tử; mỗi chuỗi ≤ 100 000 |
| `language` | `"cpp17"` \| `"python3"` | có | |
| `n_approaches` | int | không | 1–5, mặc định 1 |
| `options.references` | bool | không | mặc định `false` |
| `options.harness` | bool | không | mặc định `false` |
| `options.harness_rounds` | int | không | 1–3, mặc định theo cấu hình service (`SERVICE_HARNESS_ROUNDS`, hiện là `1`) |
| `options.harness_feedback` | `"verdict_only"` \| `"failing_test"` | **có khi `harness=true`** | |

Ví dụ:

```json
{
  "problem": {
    "statement": "Cho n, in tổng 1..n.",
    "input_format": "Một số nguyên n (1 ≤ n ≤ 10^9).",
    "output_format": "Một số nguyên.",
    "examples": [{"input": "3\n", "output": "6\n"}],
    "time_limit_ms": 1000,
    "memory_limit_mb": 256,
    "tests": [{"input": "3\n", "output": "6\n"}, {"input": "1000000000\n", "output": "500000000500000000\n"}]
  },
  "language": "cpp17",
  "n_approaches": 2,
  "options": {"references": true, "harness": true, "harness_rounds": 2, "harness_feedback": "verdict_only"}
}
```

`202 Accepted`:

```json
{"job_id": "3f2c9a0e5b9d4c56a1e0f7b2d4c8a901", "status": "queued"}
```

## GET `/v1/jobs/{job_id}`

| Trường | Kiểu | Ghi chú |
|---|---|---|
| `job_id` | string | 32 ký tự hex |
| `status` | `queued` \| `running` \| `succeeded` \| `failed` | |
| `created_at`, `started_at`, `finished_at` | ISO-8601 UTC \| null | |
| `result.approaches[]` | object | null trừ khi `succeeded`; xem bảng Approach |
| `result.approaches[].rounds[]` | `{round, verdict, detail}` | verdict từng vòng harness (`AC`/`WA`/`RE`/`TLE`/null) |
| `model_id`, `revision`, `serving_mode`, `prompt_version` | string \| null | nguồn gốc (V3) |
| `reference_provider` | string \| null | id nguồn references (ví dụ `"jsonl"`), null nếu `references=false` |
| `reference_ids` | string[] | danh sách `source_submission_id` đã dùng, `[]` nếu không dùng |
| `error` | `{code, message}` \| null | chỉ khi `failed` |

Approach (theo `schemas/approach.schema.json` của P2, thêm `code` và `rounds`):

| Trường | Kiểu | Ghi chú |
|---|---|---|
| `name` | string | ≥ 1 ký tự |
| `ideaSummary` | string | ≥ 1 ký tự |
| `requiredConcepts` | string[] | id concept trong catalog (`data/concepts.csv`) |
| `prerequisiteLevel` | `L1`…`L5` | |
| `timeTypical`, `timeWorst`, `spaceWorst` | string | ví dụ `O(n log n)` |
| `expectsFullPass` | bool | hướng này kỳ vọng qua hết test |
| `unmappedConcepts` | string[] | concept ngoài catalog (bắt buộc; có thể rỗng) |
| `code` | string \| null | lời giải tham chiếu, null nếu `references=false` |
| `rounds` | array | rỗng nếu `harness=false` |

`200` — succeeded:

```json
{
  "job_id": "3f2c9a0e5b9d4c56a1e0f7b2d4c8a901",
  "status": "succeeded",
  "created_at": "2026-11-20T02:00:01Z",
  "started_at": "2026-11-20T02:00:02Z",
  "finished_at": "2026-11-20T02:01:30Z",
  "result": {"approaches": [{
    "name": "Công thức Gauss",
    "ideaSummary": "Tổng = n(n+1)/2, dùng long long.",
    "requiredConcepts": ["variable", "data-type"],
    "prerequisiteLevel": "L1",
    "timeTypical": "O(1)",
    "timeWorst": "O(1)",
    "spaceWorst": "O(1)",
    "expectsFullPass": true,
    "unmappedConcepts": [],
    "code": "#include <bits/stdc++.h>\n...",
    "rounds": [{"round": 1, "verdict": "AC", "detail": null}]
  }]},
  "model_id": "gemma-4-31b-it",
  "revision": "2026-11-15",
  "serving_mode": "api",
  "prompt_version": "approach-v3",
  "reference_provider": null,
  "reference_ids": [],
  "error": null
}
```

`200` — failed (job thất bại vẫn trả 200 vì **truy vấn** thành công; lỗi nằm ở `status`/`error`):

```json
{
  "job_id": "3f2c9a0e5b9d4c56a1e0f7b2d4c8a901",
  "status": "failed",
  "created_at": "2026-11-20T02:00:01Z",
  "started_at": "2026-11-20T02:00:02Z",
  "finished_at": "2026-11-20T02:00:05Z",
  "result": null,
  "model_id": null, "revision": null, "serving_mode": null, "prompt_version": null,
  "reference_provider": null, "reference_ids": [],
  "error": {"code": "JUDGE_UNAVAILABLE", "message": "judge timeout"}
}
```

Mã `error.code` của job: `JUDGE_UNAVAILABLE`, `LLM_UNAVAILABLE`, `QUOTA_EXHAUSTED`, `REFERENCES_UNAVAILABLE`, `INVALID_PROBLEM`, `INTERRUPTED` (service khởi động lại khi job đang chạy; **không** tự chạy lại — gửi job mới), `INTERNAL`. Không có fallback model.

## GET `/healthz`

`200` khi máy chấm trả lời; `503` khi máy chấm lỗi/timeout:

```json
{"status": "degraded", "contract_version": "v1",
 "judge": {"status": "error", "detail": "ConnectTimeout"},
 "llm": {"model_id": "google/gemma-4-31B-it", "serving_mode": "self-hosted-vllm"}, "queue_depth": 0}
```

## Mã lỗi HTTP

Mọi lỗi có dạng `{"error": {"code": "...", "message": "..."}}`; không bao giờ trả 200 kèm lỗi.

| HTTP | `code` | Khi nào |
|---|---|---|
| 401 | `UNAUTHORIZED` | thiếu/sai `X-API-Key` |
| 404 | `JOB_NOT_FOUND` | `job_id` không tồn tại |
| 422 | `INVALID_PROBLEM` | body sai schema/giới hạn, thiếu `harness_feedback` hoặc `problem.tests` khi `harness=true`, thiếu `problem.problem_id` khi `references=true` |
| 429 | `QUEUE_FULL` | hàng đợi đầy (mặc định 8 job chờ) |
| 503 | `JUDGE_UNAVAILABLE` / `LLM_UNAVAILABLE` / `QUOTA_EXHAUSTED` / `REFERENCES_UNAVAILABLE` | `POST /v1/approaches` trả ngay 503 `REFERENCES_UNAVAILABLE` (không xếp job) nếu `options.references=true` khi chưa cấu hình nguồn references; các lỗi phụ thuộc khác xuất hiện ở `error` của job; `/healthz` trả 503 |

```json
// 401
{"error": {"code": "UNAUTHORIZED", "message": "missing or invalid X-API-Key"}}
// 429
{"error": {"code": "QUEUE_FULL", "message": "job queue is full; retry later"}}
```

## Ngữ nghĩa polling

- Một worker chạy tuần tự (API LLM free có rate limit); job chờ theo thứ tự gửi.
- Poll `GET /v1/jobs/{id}` mỗi **5–10 giây**; dừng khi `status` là `succeeded` hoặc `failed`.
- Thời gian tối đa gợi ý: **30 phút** tính từ `created_at` (một job có harness thường vài phút; job chờ sau hàng đợi lâu hơn). Quá hạn ⇒ coi như lỗi phía client, có thể poll tiếp sau.
- Gặp `429`: chờ ≥ 60 giây rồi gửi lại.
- Service dừng hằng ngày lúc **05:50 (+07)** trên A6000 (và bật lại lúc **12:00 (+07)**; nếu dùng gpu3 thì tắt lúc 21:00); job đang chạy khi dừng ⇒ `failed/INTERRUPTED`; job đang chờ được giữ trên đĩa và chạy khi service lên lại.
