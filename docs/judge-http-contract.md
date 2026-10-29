# HTTP judge contract — verified 28/10/2026

Hợp đồng lấy từ OpenAPI service đang chạy, 28/10/2026; khác fd07178.
OpenAPI đầy đủ: `_probe/openapi.json` (gitignored; không đưa URL tunnel vào Git).
Bản rút gọn ẩn danh: `tests/fixtures/judge_openapi.json`.
Một POST live trả đúng AC và WA: `_probe/judge_sample.json`; response ẩn danh
ở `tests/fixtures/judge_response.json`. Không có key trong các artifact này.

| Mục | Giá trị / nguồn |
| --- | --- |
| Method/path | POST `/v1/judge/evaluate`; OpenAPI paths |
| Headers | Content-Type: application/json; X-API-Key; components.securitySchemes.TestGenApiKey |
| Success | 200, object tự do (additionalProperties=true); OpenAPI không định nghĩa model chi tiết |
| Validation | 422 HTTPValidationError, detail: array of {loc, msg, type, input?, ctx?} |
| Authentication | Security scheme khai báo X-API-Key; không cố gửi key sai để thử 401 |

| Body field | Type | Required? | Limits / default |
| --- | --- | --- | --- |
| mode | string | yes | const ONLINE_JUDGE |
| language | string | yes | length 1..30; python3 đã kiểm thực tế, OpenAPI không liệt kê enum |
| source | string | yes | length 1..65536 characters |
| timeLimitMs | integer | no | 50..60000; default 2000 |
| memoryLimitMb | integer | no | 32..4096; default 256 |
| checkerType | string enum | no | TOKEN, EXACT, CASE_INSENSITIVE_TOKEN; default TOKEN |
| tests | array of JudgeCase | yes | 1..200 per POST |
| tests[].id | string | yes | length 1..100 |
| tests[].input_text | string | yes | maxLength 1000000 |
| tests[].expected_output | string | yes | maxLength 1000000 |

JudgeRequest và JudgeCase có additionalProperties=false.

Response **quan sát được từ POST live**, không phải model đảm bảo bởi OpenAPI:

| Field | Observed type |
| --- | --- |
| mode | string, ONLINE_JUDGE |
| results | array, một kết quả cho mỗi test |
| results[].id | string |
| results[].verdict | string; AC và WA đã kiểm live; client hỗ trợ AC/WA/RE/TLE theo hợp đồng cung cấp |
| results[].stdout | string |
| results[].stderr | string |
| results[].elapsedMs | integer; client chấp nhận number không âm hoặc vắng mặt (None) |

Sample: sum-ac → AC, stdout `3\n`; sum-wa → WA, stdout `10\n` so với
expected `11\n`. elapsedMs trong mẫu là 906 và 766; không khẳng định đây là
CPU time thuần của chương trình.

Client chuẩn hóa CRLF, kẹp giới hạn và chia batch 200. Gộp theo ID, giữ thứ tự
test đầu vào; verdict tổng là lỗi đầu tiên theo thứ tự hoặc AC nếu tất cả AC.
Batch thiếu/thừa/sai ID hoặc verdict lạ là lỗi giao thức, không biến thành AC.
401/422 không retry; lỗi mạng và 5xx thử tối đa 3 lượt với exponential backoff.
Không ánh xạ lỗi hạ tầng thành WA/RE. Batch rỗng trả verdict=None, không gửi.
Mẫu 401/422 thực tế chưa được cố tình gọi; hành vi client được test HTTP mock.
