# Triển khai service trên gpu3

Không ghi secret vào file này. Mọi giá trị nhạy cảm nằm trong `.env` trên máy.

## 1. Chuẩn bị

> **Điều kiện trước:** Máy chấm `testgen` phải đang chạy trên `127.0.0.1:8010` **trước** khi khởi động service (vì `HEALTHCHECK` và `/healthz` kiểm tra `JUDGE_URL`).

Trên `gpu3`:

```bash
cd /home/hau/src/guidelet-codegen
git fetch origin && git switch main && git pull --ff-only
cp .env.example .env && chmod 600 .env
```

Hoặc nếu đóng gói mã nguồn từ máy Windows (tránh CRLF trong `Dockerfile`/`*.yml`/`*.sh`):

```powershell
git -c core.autocrlf=false archive --format=tar.gz -o guidelet-codegen.tar.gz main
scp guidelet-codegen.tar.gz gpu3:/home/hau/src/
# trên gpu3: tar -xzf /home/hau/src/guidelet-codegen.tar.gz -C /home/hau/src/guidelet-codegen
```

Sửa `.env` (chỉ bind `127.0.0.1`; dùng `network_mode: host` để gọi được máy chấm testgen ở `127.0.0.1:8010`):

- `SERVICE_API_KEY` — sinh bằng `python3 -c "import secrets;print(secrets.token_urlsafe(32))"`.
- `JUDGE_URL` — `http://127.0.0.1:8010` (máy chấm testgen chạy trên host gpu3).
- `JUDGE_API_KEY` — key của máy chấm testgen.
- `SERVICE_JUDGE_HEALTH_PATH` — đường dẫn health của máy chấm (mặc định `/healthz`; testgen trả 200 ở đó).
- `SERVICE_HOST_PORT` — cổng service lắng nghe trên `127.0.0.1` (mặc định `8090`).
- `SERVICE_JOB_DIR`, `SERVICE_RUN_DIR` — thư mục ghi dữ liệu tuyệt đối trong container (`/data/jobs`, `/data/runs`, gắn volume trong compose).
- Biến `LLM_*` / khoá provider theo cấu hình API (T8). Không đặt `SERVICE_REFERENCES_FILE` nếu chưa có file references thật.

## 2. Build và chạy

```bash
docker compose -f deploy/compose.gpu3.yml --env-file .env up -d --build
docker compose -f deploy/compose.gpu3.yml ps        # chờ trạng thái healthy
```

## 3. Kiểm

Image có đủ schemas và catalog concept (Pilot đọc lúc khởi tạo):

```bash
docker run --rm guidelet-codegen-service:local python -c "from codegen.concepts import load_catalog; load_catalog()"
```

```bash
set -a; . ./.env; set +a
PORT="${SERVICE_HOST_PORT:-8090}"
curl -s "http://127.0.0.1:$PORT/healthz"                                              # 200 nếu judge sống, 503 kèm chi tiết nếu không
curl -s -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:$PORT/v1/jobs/x"           # 401
curl -s -H "X-API-Key: $SERVICE_API_KEY" -H 'Content-Type: application/json' \
  -d @sample-request.json "http://127.0.0.1:$PORT/v1/approaches"                      # 202 + job_id
docker compose -f deploy/compose.gpu3.yml logs -f --tail=100
```

## 4. Dừng / cập nhật

```bash
docker compose -f deploy/compose.gpu3.yml down            # giữ volume job store
git pull && docker compose -f deploy/compose.gpu3.yml --env-file .env up -d --build
```

Job store nằm ở volume `codegen-jobs` (`/data/jobs`). Khi gpu3 tắt lúc 21:00, job đang chạy được đánh dấu `INTERRUPTED` ở lần khởi động sau; `restart: unless-stopped` tự đưa service lên khi Docker khởi động. Xoá dữ liệu job: `docker compose -f deploy/compose.gpu3.yml down -v` (không hoàn tác được).
