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
- **Commit / Image:** *(cập nhật ngay sau khi merge & build trên A6000)*
