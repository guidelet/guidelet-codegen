# Direct Google AI Studio / Gemma client

The pilot uses Google AI Studio directly: model `gemma-4-31b-it`, provider
`google-ai-studio`, api_style `gemini`. Per the project decision this is Gemma
4 31B, the same model family/size used by the test-generation module as
`gemma4:31b-cloud` via Ollama Cloud. Hosting and inference defaults differ;
identical serving configuration or bitwise identical outputs are not claimed.

## Verified request and response

Primary sources read on 28/10/2026:

- [Gemma on Gemini API](https://gemma.ai/deployment/gemini-api/) (Google DeepMind documentation; rechecked 29/10/2026)
- [generateContent / GenerationConfig / Part / UsageMetadata](https://ai.google.dev/api/generate-content)

REST: POST `{LLM_URL}/v1beta/models/{model}:generateContent`, JSON body,
`x-goog-api-key` header. The key is not put in the URL or persisted headers.
`contents[].parts[].text` carries user content; system text maps to
`systemInstruction.parts[].text`. `temperature`, `seed`, `maxOutputTokens`
map to `generationConfig`.

The live `1+1=?` probe saved its entire successful response in
`_probe/gemini_sample.json`. First part: `thought:true`, 69 characters; second
part: unflagged text `1 + 1 = 2`; finishReason STOP. usageMetadata reported
4 prompt, 7 candidate, 27 thought, and 38 total tokens on 28/10. That sample
is preserved as `_probe/gemini_sample_20261028.json`. A new sequential probe on
29/10 replaced `_probe/gemini_sample.json` with its full response: 5 prompt,
7 answer, 27 thought, 39 total tokens, STOP and answer `1 + 1 = 2` after one
HTTP 500 retry. Probe requests are outside the pilot's token totals.

Each Gemini response is saved whole as `.response.txt`, with a `.parsed.json`
sidecar containing answer_text (concatenated non-thought parts), thought_text,
usageMetadata, finishReason, and the effective system/thinking settings.
Only answer_text reaches JSON parsing or Python-fence extraction. A missing
answer or non-STOP finish is an explicit LLMFinishError, not a JSON repair retry.

Gemma JSON-schema generation support is not assumed. For chat_json the schema
is included as prompt text and validated locally; only documented Gemini
request fields are sent. Fenced final JSON is unwrapped locally, never from
thought_text. P2 retains its existing JSON-array parser.

System instructions are normally supported. If and only if a 400 explicitly
rejects systemInstruction, the client records a compatibility fallback and
prepends the system text to the user prompt once. Other 400/401/403 errors
are not retried.

## Thinking and retry configuration

Google's Gemma documentation supports thinkingLevel high (enabled) and minimal
(disabled). Default: omit thinkingConfig, preserving provider/model behavior.
Optional `LLM_THINKING_LEVEL=high|minimal` configures that documented field.
Manifest records whether the field was omitted or explicitly configured.
`LLM_MAX_OUTPUT_TOKENS` defaults to 32768 and is recorded as well.
The live model metadata confirms outputTokenLimit=32768. Gemini HTTP I/O timeout
defaults to 600 seconds, configurable through LLM_TIMEOUT_SECONDS; the earlier
120-second timeout was insufficient for a smoke request. `--resume-p2` reuses
only complete schema-valid P2 checkpoints; P2 checkpoints each completed problem.
It does not skip P3/P4/P5. Other steps and P6 metric logic remain unchanged.

`--retry-failed` resumes P3/P5 without discarding successful records. P3 reuses
code only when its source hash and input prompt match (legacy prompt matching
is checked against saved raw requests). P5 requires the same source hash and
declared concepts/complexities, and revalidates inference against the schema.
Historical error records were copied to `_probe/gemini_before_retry_20261029/`
before retrying; all raw attempts remain in the run. The old Ollama run is
untouched. CLI exit 1 now also flags per-record P3/P4/P5 errors, not just P2.

429/503 use 15, 30, 60, 120, 240 second delays, at most five retries after the
initial request. Network errors and other 5xx also use the same bounded
transient-error policy (the probe encountered 500). Sleeps are split into
chunks <=60 seconds. Calls remain sequential; no LLM worker pool is added.

Every HTTP attempt records status, measured I/O time and scheduled backoff.
Manifest aggregates these by P2/P3/P5, including 429/503 counts. Token counters
come from every response with usageMetadata, including parse/finish failures.
input=promptTokenCount; answer=candidatesTokenCount; output=answer+thought;
total=totalTokenCount as reported, without double counting thought tokens.
No usageMetadata means unknown tokens; omitted counters within an existing
usageMetadata object are zero. Report appends this usage table without changing
P6 metric calculations. Run wall time includes P1/P4 and the other stages.
Backoff counters are scheduled durations; an interrupted wait may be shorter.
Interrupted-execution wall time estimated from timestamps is explicitly marked;
end-to-end time includes the interruption/configuration gap.

## Environment

LLM_URL, LLM_API_STYLE and LLM_MODEL take precedence, falling back individually
to OLLAMA_URL, OLLAMA_API_STYLE and OLLAMA_MODEL for older callers. Gemini
requires GOOGLE_API_KEY. Secret dataclass fields are excluded from repr.
Pilot CLI loads `.env` at the repo root. No key or tunnel URL is committed;
raw/probe files remain gitignored. The old Ollama smoke directory is preserved.
