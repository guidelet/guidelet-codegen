# B16: Groq M1 (run only after merge)

OpenAI-compatible authentication uses `LLM_API_KEY_ENV=GROQ_API_KEY`; a configured
missing/blank key fails before generation. `LLM_PROVIDER=groq` requires an explicit
shared `LLM_BUDGET_PATH`. Never commit the private config, ledger, runs, dataset,
raw responses, or keys. The generic OpenAI-compatible path still supports local
servers without authentication when `LLM_API_KEY_ENV` is unset.

## Generation and comparison

Groq uses `openai/gpt-oss-120b`, `reasoning_effort=low`,
`max_completion_tokens=2048`, temperature 0.2 and base seed 42. The cap includes
reasoning and answer tokens. This modest cap reserves space under the 8,000 TPM
limit for the problem, catalog and schema. It is a deliberate experimental
configuration, not evidence of optimal solution quality: long reasoning/code can
truncate. A non-stop finish is a generation failure, never a valid code sample.
No cap, prompt, provider, model or key is automatically changed to get around quota.

Gemini retains provider-default thinking unless explicitly configured. Its
thinking policy and Groq's low reasoning/cap differ and must be reported when
comparing the baselines. P3 `code_valid` means code extraction succeeded; P4 is
testgen's auxiliary judge. The primary baseline score comes from the Docker judge
in guidelet-experiments, using `codes_export.jsonl`, not an ad hoc Groq probe.

`--max-output-tokens` and `--reasoning-effort` override file/environment settings.
`--env-file` loads that file instead of the repository `.env`; explicit file
values override inherited environment values. Put the key only in the process
environment or your secret manager, not in the example config. The manifest
records effective generation, quota policy and provenance. Resume rejects
changes to model/provider, prompts/schema, generation, selection, seed, language,
dataset hashes/revision and shared budget configuration before overwriting it.
Per-record revision remains the model plus its generation UTC date; cached
records keep their original provenance. The 14-field export follows the existing
[`codes-export.md`](codes-export.md) contract, including nullable legacy fields.

## Admission, accounting and restart

All Groq HTTP attempts (network failures, HTTP failures, retries and JSON retries)
reserve estimated input plus the full output cap **before** dispatch. Input uses
`ceil(UTF-8 serialized request bytes / 3) + 512`. This is a padded heuristic, not a
tokenizer count or a guaranteed upper bound; Unicode, unusual code and tokenizer
behavior can exceed it. Successful positive integer `usage.total_tokens` replaces
the reservation with actual usage, including reasoning. Missing/invalid usage and
failed/ambiguous attempts retain the entire reservation. Actual usage can also
exceed the estimate and remains charged. Each attempt stores its accounting policy.

The account's configured limits are 8,000 tokens/60 seconds, 200,000 tokens/rolling
24 hours, 30 requests/60 seconds and 1,000 requests/rolling 24 hours. Rolling daily
windows are conservative, not a claim about Groq's reset timezone. Long waits stop
with exit 3 and a local earliest-resume Unix UTC timestamp. Waiting is bounded by
`LLM_QUOTA_MAX_WAIT_SECONDS` (0..300), including provider cooldowns; individual
sleeps are at most 60 seconds. A request too large for a single window stops
without changing it; time alone cannot fix it. Choose a new experimental
configuration/run only after explicitly deciding how to handle that limitation.

One **absolute shared ledger path per account per host** must be reused across
P2/P3/P5, restarts and runs. This is local accounting: another machine, application
or key on the same account can consume quota. Do not use separate ledgers to
parallelize spending. Response rate-limit remaining/reset headers constrain the
next reservation, including a larger next request. HTTP 429 and Retry-After are
persisted; a missing usable reset on an exhausted limit produces a conservative
24-hour cooldown and an instruction to verify the account. No key rotation or
provider/model fallback exists. Headers are hints about account state, not a
guarantee that a request will be accepted.

Ledger writes use flush/fsync plus atomic replace before HTTP. Exclusive owner
files prevent concurrent ledger access, and a separate run lock prevents two
processes changing the same checkpoint. A hard crash leaves a fail-closed `.lock`
file. Verify its PID is no longer running before removing **only that lock**;
preserve the ledger and manifest. Do not automate stale-lock deletion. File locks
coordinate a single host/filesystem; this is not a distributed quota service.

P2 checkpoints each problem group; P3/P5 checkpoint each record. Quota stops
propagate out of the record loop, leave remaining records unattempted, and record
an incomplete execution in the manifest. Completed records are always reused;
resume flags remain accepted for compatibility. Existing failed records are
retried, not mistaken for successful completion of the whole step. A crash between
receiving a response and checkpointing it may require a repeated request; its
original reservation is still charged. Raw transport artifacts support auditing
but do not provide exactly-once generation.

## PowerShell 5.1 commands after merge

Use a **new checkout** of merged main, never the active Gemini worktree. Replace
the snapshot path below with the existing authorized local snapshot directory.
The eval-snapshot source verifies manifest hashes and uses the **entire**
selection.json; `--problems 40` is recorded but does not subset this source.
Before running, confirm the selection has exactly 40 entries and revision
c68defd4. Dataset revision is a provenance label, not a remote fetch command.

```powershell
# AFTER MERGE ONLY. This PR does not execute any of these commands.
git clone --branch main https://github.com/guidelet/guidelet-codegen.git D:\Github\guidelet-codegen-groq-m1
Set-Location D:\Github\guidelet-codegen-groq-m1
uv sync --locked --extra dev --python 3.14.5
$configDir = Join-Path $env:USERPROFILE '.guidelet-config'
New-Item -ItemType Directory -Path $configDir -Force | Out-Null
$groqConfig = Join-Path $configDir 'groq-m1.env'
Copy-Item -LiteralPath .\config\groq.env.example -Destination $groqConfig
# Enter privately; no key is printed or saved in the config.
$secureKey = Read-Host 'GROQ_API_KEY' -AsSecureString
$keyPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
try { $env:GROQ_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($keyPointer) }
finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($keyPointer) }
$snapshot = 'D:\PATH\TO\eval-codegen-v1'
$selection = Get-Content -LiteralPath (Join-Path $snapshot 'selection.json') -Raw | ConvertFrom-Json
if (@($selection.selection).Count -ne 40) { throw 'Expected all 40 selected problems' }
$run = Join-Path (Get-Location).Path ('runs\m1-groq-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& .\scripts\run_groq_m1.ps1 -EnvFile $groqConfig -SnapshotDir $snapshot -RunDir $run
$baselineExit = $LASTEXITCODE
# 0=completed without record errors; 1=record errors; 2=config/other fatal; 3=quota stop.
Write-Host ('Baseline exit code: ' + $baselineExit)
```

After a quota stop, retain `$run`, config and shared ledger. Check the manifest's
`quota_stop` reason and provider/account state. At/after the stated time, resume
with exactly the same settings (in a fresh terminal re-enter the key privately,
restore the same paths, and do not recopy or edit config):

```powershell
& .\scripts\run_groq_m1.ps1 -EnvFile $groqConfig -SnapshotDir $snapshot -RunDir $run -Resume
$baselineExit = $LASTEXITCODE
```

The wrapper logs ISO start/end times, elapsed seconds and exit code in a separate
console log for each invocation. It requests P1,P2,P3,P5,P6; no P4 or real judge.
It does not modify Gemini's `.env`. Do not resume with a different cap to repair
truncation: that requires a separately declared experimental run.

## Time estimate, not a schedule promise

With no retries, 40 P2 + 120 P3 + 120 P5 = **280 HTTP requests**. If average input
is 1,000..3,000 tokens and output actually consumes the full 2,048 cap, total usage
is roughly 0.85..1.41 million tokens: **5..8 daily budget windows**, rather than a
promise of 2..3 days. Pure minute-limit lower bounds are about 107..177 minutes,
plus latency; daily limits dominate those examples. Real usage may be lower;
retries, missing usage, external account usage, oversized prompts, truncation and
manual resume delays may make it higher. Use actual ledger usage after the first
merged run to revise the estimate. No live probing is needed or authorized here.

## Telemetry: provider usage versus budget accounting

`summarize_raw()` reads each HTTP attempt's `.meta.json` and `.response.txt` once,
independent of code/JSON parsing or finish validation. It also reads the existing
Gemini `.parsed.json` usageMetadata without counting the same response twice.
The original PR's OpenAI artifacts without an api_style marker remain readable.
Resume recomputes from the raw artifact set; it never adds a previous manifest's
sums. Genuine additional retries count as additional attempts.

For OpenAI-compatible responses, prompt_tokens, completion_tokens and total_tokens
are reported per P2/P3/P5 and for the whole run. Completion tokens already include
reasoning; completion_tokens_details.reasoning_tokens is a breakdown, not extra
output. A provider's top-level usage.reasoning_tokens is accepted as a fallback;
if both exist, the nested breakdown wins. Neither reasoning nor ledger charges
are added again to completion_tokens or total_tokens. Missing reasoning is unknown,
not zero, and answer-only tokens are derived only from a known, consistent pair.
See the [Groq SDK usage contract](https://github.com/groq/groq-python/blob/main/src/groq/types/completion_usage.py).

Missing/invalid OpenAI fields remain null; numeric totals are sums of the known
provider counters, not an estimate of missing responses. token_responses records
coverage per counter; usage_responses and unknown_usage_attempts distinguish
responses with any known counter from attempts with no known usage. The report
labels partial sums and N/A. A malformed generated JSON answer, bad response
content envelope or abnormal finish still contributes any valid usage in the
persisted response. A response body that is itself invalid JSON cannot supply
reliable counters and remains unknown.

Ledger reserved/estimated-input/charged token columns are separate snapshots for
this run's raw HTTP attempts. Charges may be actual usage or a conservative full
reservation; they are not account-wide ledger totals or additional measured tokens.
Gemini retains its answer+thought output semantics and existing field mappings.

## Confirmed requirement sources and export contract

The Decision log and schema contents were supplied **verbatim by the user** in
chat “Kiểm tra Docker Windows” (chat ID
`6af6a677-9474-83ec-9971-00bf8695fcef`), retrieved for this review on 15 November
2026. The source messages are:

- Decision-log-2026-11-10-benchmark-M1-M2.md, including B15/B16:
  user message `b951d75b-81d8-4c4d-90a3-18db273a1a2b`.
- claude/Schema-codes-export-M1-2026-11-13.md:
  user message `90821922-579a-4234-9d58-19d41bf4ddea`.

These user-supplied contents are the reviewed sources even though no matching
local source files were located. The schema summary explicitly identifies the
tracked docs/codes-export.md and code at 8b8bbff as its canonical sources.
The earlier PR statement that their contents were unavailable is superseded.
Repository conventions, CI workflow and the existing implementation/tests were
also read; no AGENTS.md was found in the implementation checkout.

B15/B16 require the full 40-problem eval-codegen-v1 @ c68defd4 selection, C++17,
three approaches, separate Gemini/Groq runs, low reasoning and a declared output
cap for openai/gpt-oss-120b. Gemini gemma-4-31b-it continues its existing run;
this work neither modifies nor stops that worktree. GPT-OSS 20B is not a B16
baseline. The two configurations' reasoning/output differences must be disclosed;
they do not satisfy B9's same-generation-parameters condition for a claim of
“clearly better”. Historical progress numbers in the log are not final results.

The export remains exactly the 14 keys in [codes-export.md](codes-export.md), with
UTF-8/LF, atomic replacement, source hashes and model/dataset/prompt provenance.
P2 rows, including failed rows with string IDs, occupy their original per-problem
indices; duplicate pairs retain their first index, and unmatched pairs yield null.
Filtering failed P3 code never renumbers the surviving approaches. For pass@1 the
first approach of each problem is used: an unsuccessful/missing A1 must not promote
A2 to index 0 or become the “first successful” approach. AC across all approaches
is reported separately.

Primary scoring remains the guidelet-experiments Docker judge and its M1 metric
code. Its judge-only work is outside this PR and must be scheduled outside
06:00–12:00. Testgen verdicts remain auxiliary; its 1,000,000-character/test limit
is unchanged. No eval-snapshot subset feature or unrelated judge changes are added.

Provider references: [OpenAI compatibility](https://console.groq.com/docs/openai),
[reasoning](https://console.groq.com/docs/reasoning),
[rate limits](https://console.groq.com/docs/rate-limits).
