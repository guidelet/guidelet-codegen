# OPS LOG

## 2026-11-22 — Deploy `codegen-service` lên A6000

- **Host:** `a6000` (`megalab-HP-Z8-G4-Workstation`, Tailscale `100.100.88.46`, user `thanhkhoi`)
- **Đường dẫn repo:** `/mnt/thanhkhoi/guidelet-codegen`
- **Đường dẫn dữ liệu (bind mount):** `/mnt/thanhkhoi/codegen-service/{jobs,runs}` → `/data/{jobs,runs}`
- **References (read-only):** `/mnt/thanhkhoi/exports/2026-11-19/references.jsonl`
- **Cổng lắng nghe:** `127.0.0.1:8090` (`network_mode: host`, compose `deploy/compose.a6000.yml`)
- **Systemd user units (`~/.config/systemd/user/`):**
  - `codegen-service.service` (Requires/After `vllm-gemma4.service` + `testgen-api.service`; không enable lúc boot)
  - `guidelet-start.timer` + `guidelet-start.service` (12:00 hằng ngày: start `vllm-gemma4` rồi `codegen-service`)
  - `guidelet-stop.timer` + `guidelet-stop.service` (05:50 hằng ngày: stop `codegen-service` rồi `vllm-gemma4`, thay `vllm-gemma4-stop.timer`)
  - `testgen-api.service.d/cpu-quota.conf`: `CPUQuota=200%` (giới hạn process API; container chấm do rootful `dockerd` quản lý theo `sandbox.json` `--cpus 1` × 1 slot)
- **LLM & Provenance:** `LLM_PROVIDER=vllm`, `LLM_MODEL=google/gemma-4-31B-it`, `serving_mode=self-hosted-vllm`, `LLM_QUANTIZATION=fp8-w8a16-marlin`
- **Commit:** `55e6019a74a1b60b1197405f7682b4b8fa8f94fc`
- **Docker image (`guidelet-codegen-service:local`):** `sha256:3b8e70a796e81699477a321d1eb455b88e002910e7475d115b54cd9e15dea116` (cài user-local `docker compose` v2.40.3 tại `~/.docker/cli-plugins/docker-compose`)
- **vLLM startup 2026-11-22 21:02:01 (+07):** `Available KV cache memory: 13.9 GiB`, `GPU KV cache size: 44,059 tokens` (concurrency `2.69x` cho `16,384` tokens/request)
- **Smoke test 2026-11-22:**
  - `GET /healthz` → `200` (`judge=ok`, `model_id=google/gemma-4-31B-it`, `serving_mode=self-hosted-vllm`)
  - `GET /v1/jobs/x` (không key) → `401 UNAUTHORIZED`
  - Job harness (`006dcc9e037c42449419d4f2e16ee9a5`, `harness=true`, `verdict_only`, mặc định `1` vòng) → `succeeded`, round 0 `AC`
  - Job references (`abb51bc2d65448b6b26f8ecb14910ef3`, `references=true`, `problem_id="1263/C"`, `cpp17`) → `succeeded`, `reference_provider=jsonl`, `reference_ids=["65969089", "65969875"]`

## 2026-11-22 (D22.7) — Bật `LLM_JSON_MODE=schema` trên A6000

- **Commit:** `438681cb8bb3286160c67372498a3378b949dca1` (`git_dirty=false`)
- **Docker image (`guidelet-codegen-service:local`):** `sha256:832b215b524cf16c3a42c2ed3c51ee27e3d33ec62d9bc2b33881efa6836f27c6`
- **Cấu hình LLM mới:** `LLM_JSON_MODE=schema` (`LLM_JSON_SCHEMA_STRIP` để mặc định `uniqueItems`)
- **Smoke test (sau khi xác nhận vLLM `Application startup complete.`):**
  - `GET /healthz` → `200` (`judge=ok`, `model_id=google/gemma-4-31B-it`, `serving_mode=self-hosted-vllm`)
  - Job `1263/C` (`1707835142b846c5a5c33b196887e999`, `references=true`, `cpp17`, `harness=false`) → `succeeded`, `reference_ids=["65969089", "65969875"]`
  - Job `232/B` (`24acd7a0569f4644b5e313983a45ac25`, `references=true`, `cpp17`, `harness=false`) → `succeeded`, `reference_ids=["19481289", "2343966"]`, approach `Dynamic Programming with Combinatorial Counting` (`L4`) hợp lệ schema P2
## 2026-11-25T08:08Z (D25.1) — Dựng song song `codegen-service` trên `gpu3` (24/7)

- **Host:** `gpu3` (Ubuntu 24.04.5 LTS, Intel i7-7820X 8C/16T, RAM 31 GiB, đĩa trống 187 GiB, Tailscale `100.119.224.107`, user `hau`, `uid=1000`, `gid=1000`, `Linger=yes`)
- **Đường dẫn repo:** `/home/hau/guidelet-codegen`
- **Đường dẫn dữ liệu (bind mount):** `/home/hau/guidelet-data/codegen-service/{jobs,runs}` → `/data/{jobs,runs}`
- **References (read-only):** `/home/hau/guidelet-data/exports/2026-11-19/references.jsonl` → `/data/exports/2026-11-19/references.jsonl` (85,359,135 bytes; xác minh `JsonlReferenceSource.validate_ready()` + `references("1263/C", limit=2)` trả 2 kết quả `provider_id=jsonl`)
- **Compose:** `/home/hau/guidelet-data/codegen-service/compose.gpu3.yml` (dựa trên `deploy/compose.a6000.yml`, `network_mode: host`, `restart: "no"`, `--env-file /home/hau/guidelet-codegen/.env` quyền `600`)
- **Cổng lắng nghe:** `127.0.0.1:8090` (xác minh qua `ss -ltnp`)
- **Systemd user unit (`~/.config/systemd/user/`):**
  - `codegen-service.service` (`active (running)`, `enabled` 24/7, `Wants/After=testgen-api.service`, không dùng timer)
- **Kết nối phụ thuộc:** `JUDGE_URL=http://127.0.0.1:8010` (`JUDGE_HOST=gpu3`), `LLM_URL=http://100.100.88.46:8001/v1` (`LLM_PROVIDER=vllm`, `LLM_MODEL=google/gemma-4-31B-it`, `LLM_JSON_MODE=schema`, Bearer key)
- **Commit deploy:** `a3d3b4667e9c89ce570ae0d3f1823fc8f344653a`
- **Docker image (`guidelet-codegen-service:local`):** `sha256:8a57a2610862c91f6d753d167310c9e50027f26d6bd4d09ff70c2c1ed5f7fd58` (`load_catalog()` đạt)
- **Kết quả smoke thật (`2026-11-25T08:07Z–08:09Z`, không lộ secret):**
  - `GET http://127.0.0.1:8090/healthz` → `200`: `{"status":"ok","contract_version":"v1","judge":{"status":"ok","detail":null},"llm":{"model_id":"google/gemma-4-31B-it","serving_mode":"self-hosted-vllm"},"queue_depth":0}`
  - `GET http://127.0.0.1:8090/v1/jobs/x` (không key) → `401 UNAUTHORIZED`
  - Job harness (`8b7d0ff4067f4004b39d67220a9190ef`, `harness=true`, `harness_feedback=verdict_only`) → `202 queued` → `failed` với `error.code=LLM_UNAVAILABLE` (`"P2 approach generation failed: LLM HTTP request failed: network error"`) do `vllm-gemma4.service` trên A6000 đang tắt từ `2026-11-24 13:36`
  - Job references (`6d8b71381a8e44f19faa874793e9fadd`, `references=true`, `problem_id="1263/C"`, `cpp17`) → `202 queued` → `failed` với `error.code=LLM_UNAVAILABLE` cùng nguyên nhân trên (xác nhận hành vi báo lỗi rõ khi vLLM tắt)
- **Trạng thái cắt chuyển:** chạy song song trên `gpu3`; **chưa cắt chuyển trên A6000** (bản A6000 hiện vốn đang `inactive/disabled`) chờ chạy lại 2 job harness + references=true đạt khi `vllm-gemma4.service` hoạt động lại.
