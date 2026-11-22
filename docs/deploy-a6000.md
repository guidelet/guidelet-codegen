# Triển khai service trên A6000

Không ghi secret vào file này. Mọi giá trị nhạy cảm nằm trong `/mnt/thanhkhoi/guidelet-codegen/.env` (`chmod 600`).

## Kiến trúc A6000

- Docker rootful (image store containerd ở `/mnt/thanhkhoi`), user chạy service là `thanhkhoi` (`uid=1001`, `gid=1001`).
- `vllm-gemma4.service`: `http://100.100.88.46:8001/v1` (API key trong `/mnt/thanhkhoi/vllm-gemma4/api.key`).
- `testgen-api.service`: `127.0.0.1:8010` (API key trong `~/.config/testgen/api.env`).
- `codegen-service.service`: container dùng `network_mode: host`, `uvicorn` bind `127.0.0.1:${SERVICE_HOST_PORT:-8090}`, `restart: "no"` (do systemd quản lý).
- Dữ liệu lưu trên host tại `SERVICE_DATA_DIR=/mnt/thanhkhoi/codegen-service` (`jobs/` và `runs/`), references mount read-only từ `/mnt/thanhkhoi/exports`.
- Giới hạn CPU máy chấm: drop-in `CPUQuota=200%` trên `testgen-api.service` chỉ giới hạn process API Python. **Lưu ý:** các container sandbox chấm bài do `dockerd` rootful tạo ra nằm ngoài cgroup của systemd user unit; giới hạn của chúng đến từ `--cpus` trong `/mnt/thanhkhoi/guidelet-testgen/sandbox.json` (`"1"` CPU) × `1` slot (`Semaphore(1)`).

## 1. Chuẩn bị mã nguồn và thư mục dữ liệu

> **Điều kiện trước:** `testgen-api.service` và `vllm-gemma4.service` hoạt động. Không tự bật `codegen-service.service` lúc boot (máy có thể khởi động trong khung 06:00–12:00).

```bash
cd /mnt/thanhkhoi/guidelet-codegen
git fetch origin && git switch main && git pull --ff-only
mkdir -p /mnt/thanhkhoi/codegen-service/jobs /mnt/thanhkhoi/codegen-service/runs
```

Nếu đóng gói từ Windows (tránh CRLF):

```powershell
git -c core.autocrlf=false archive --format=tar.gz -o guidelet-codegen.tar.gz main
scp guidelet-codegen.tar.gz a6000:/mnt/thanhkhoi/
```

## 2. Cấu hình `.env` (`chmod 600`)

Copy `.env.example` → `.env`, `chmod 600 .env`, điền đủ các biến (không in/commit key):

- `SERVICE_API_KEY` — sinh bằng `python3 -c "import secrets;print(secrets.token_urlsafe(32))"`.
- `SERVICE_HOST_PORT=8090`, `SERVICE_DATA_DIR=/mnt/thanhkhoi/codegen-service`, `SERVICE_UID=1001`, `SERVICE_GID=1001`
- `SERVICE_HARNESS_ROUNDS=1`, `SERVICE_REFERENCES_N=2`
- `SERVICE_REFERENCES_FILE=/mnt/thanhkhoi/exports/2026-11-19/references.jsonl`
- `JUDGE_URL=http://127.0.0.1:8010`, `SERVICE_JUDGE_HEALTH_PATH=/healthz`, `JUDGE_API_KEY` (từ `~/.config/testgen/api.env`), `JUDGE_HOST=a6000`
- `LLM_URL=http://100.100.88.46:8001/v1`, `LLM_API_STYLE=openai`, `LLM_PROVIDER=vllm`
- `LLM_MODEL=google/gemma-4-31B-it`
- `LLM_MODEL_REVISION=0def573f1183891a2c86e0261db7291dd1545400`
- `LLM_QUANTIZATION=fp8-w8a16-marlin`
- `LLM_API_KEY_ENV=VLLM_API_KEY`, `VLLM_API_KEY` (từ `/mnt/thanhkhoi/vllm-gemma4/api.key`)
- `LLM_MAX_OUTPUT_TOKENS=8192`

## 3. Build image và kiểm catalog

```bash
cd /mnt/thanhkhoi/guidelet-codegen
docker compose -f deploy/compose.a6000.yml --env-file .env build
docker run --rm guidelet-codegen-service:local python -c "from codegen.concepts import load_catalog; load_catalog()"
```

## 4. Cài đặt systemd user units và gỡ timer dừng vLLM cũ

Gỡ `vllm-gemma4-stop.timer` cũ (nay được thay bằng `guidelet-stop.timer` dừng `codegen-service` trước rồi mới dừng `vllm-gemma4`):

```bash
systemctl --user disable --now vllm-gemma4-stop.timer
rm -f ~/.config/systemd/user/vllm-gemma4-stop.timer ~/.config/systemd/user/vllm-gemma4-stop.service
```

Cài các unit mới và drop-in CPU cho `testgen-api.service`:

```bash
mkdir -p ~/.config/systemd/user/testgen-api.service.d
cp deploy/a6000/codegen-service.service ~/.config/systemd/user/
cp deploy/a6000/guidelet-start.service deploy/a6000/guidelet-start.timer ~/.config/systemd/user/
cp deploy/a6000/guidelet-stop.service deploy/a6000/guidelet-stop.timer ~/.config/systemd/user/
cp deploy/a6000/testgen-api-cpu.conf ~/.config/systemd/user/testgen-api.service.d/cpu-quota.conf
systemctl --user daemon-reload
systemctl --user restart testgen-api.service
# Chỉ enable 2 timer; KHÔNG enable codegen-service.service để tránh tự bật lúc boot trong 06:00-12:00.
systemctl --user enable --now guidelet-start.timer guidelet-stop.timer
```

## 5. Khởi động và kiểm tra (giờ hoạt động 12:00–05:50)

```bash
systemctl --user start vllm-gemma4.service
systemctl --user start codegen-service.service
systemctl --user list-timers --all --no-pager
systemctl --user status codegen-service.service --no-pager
curl -s http://127.0.0.1:8090/healthz
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8090/v1/jobs/x   # 401
```
