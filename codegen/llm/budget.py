"""Local, shared rolling-window admission control; never a provider quota oracle."""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any


class BudgetStop(RuntimeError):
    """Stop the pipeline without treating unattempted records as failures."""


@contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    """Nonblocking single-host lock; fail closed on a stale owner."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise BudgetStop(
            "Run/budget is locked; verify live or crashed owner before removing ONLY the lock"
        ) from None
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        path.unlink()


class Budget:
    """Reserve before every HTTP attempt, including retries.

    Rolling 24h is deliberately more conservative than calendar-day resets.
    Lock files fail closed after crashes: verify the owner is dead before removing
    ONLY the .lock file. Never delete the ledger to resume a run.
    """

    ESTIMATOR = (
        "ceil(UTF-8 serialized request bytes / 3) + 512; heuristic, not tokenizer-exact"
    )

    def __init__(
        self,
        path: Path,
        *,
        scope: str,
        tpm: int = 8000,
        tpd: int = 200000,
        rpm: int = 30,
        rpd: int = 1000,
        max_wait: float = 60,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if any(type(v) is not int or v < 1 for v in (tpm, tpd, rpm, rpd)):
            raise ValueError("Quota limits must be positive integers")
        if not math.isfinite(max_wait) or not 0 <= max_wait <= 300:
            raise ValueError(
                "Quota max_wait must be finite and between 0 and 300 seconds"
            )
        self.path, self.scope = path.resolve(), scope
        self.limits = {"tpm": tpm, "tpd": tpd, "rpm": rpm, "rpd": rpd}
        self.max_wait, self.clock, self.sleep = max_wait, clock, sleep
        self.state: dict[str, Any] = {}

    @contextmanager
    def locked(self) -> Iterator[None]:
        with exclusive_lock(self.path.with_suffix(self.path.suffix + ".lock")):
            try:
                self.state = (
                    json.loads(self.path.read_text(encoding="utf-8"))
                    if self.path.exists()
                    else {
                        "version": 1,
                        "scope": self.scope,
                        "limits": self.limits,
                        "attempts": [],
                        "blocked_until": 0,
                    }
                )
                if not isinstance(self.state, dict) or not isinstance(
                    self.state.get("attempts"), list
                ):
                    raise ValueError("Invalid ledger structure")
                if not math.isfinite(self.state["blocked_until"]):
                    raise ValueError("Invalid ledger cooldown")
                for entry in self.state["attempts"]:
                    if (
                        not math.isfinite(entry["at"])
                        or type(entry["charged"]) is not int
                        or entry["charged"] < 0
                    ):
                        raise ValueError("Invalid ledger attempt")
            except ValueError, TypeError, KeyError:
                raise BudgetStop(
                    "Budget ledger is invalid; preserve it for inspection; accounting was not reset"
                ) from None
            if (
                self.state.get("version") != 1
                or self.state.get("scope") != self.scope
                or self.state.get("limits") != self.limits
            ):
                raise BudgetStop(
                    "Budget ledger scope/limits mismatch; preserve ledger and use matching configuration"
                )
            yield

    def save(self) -> None:
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(self.state, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.path)

    def reserve(self, body: bytes, output_cap: int) -> dict[str, Any]:
        input_estimate = math.ceil(len(body) / 3) + 512
        reserve = input_estimate + output_cap
        if reserve > min(self.limits["tpm"], self.limits["tpd"]):
            raise BudgetStop(
                f"Request reservation {reserve} exceeds token limit; prompt/output cap unchanged"
            )
        started = self.clock()
        while True:
            current = self.clock()
            attempts = [a for a in self.state["attempts"] if a["at"] > current - 86400]
            self.state["attempts"] = attempts
            until = max(current, self.state["blocked_until"])
            reason = "provider cooldown"
            for resource, info in self.state.get("provider_remaining", {}).items():
                needed = reserve if resource == "tokens" else 1
                if info["until"] > current and info["remaining"] < needed:
                    until = max(until, info["until"])
                    reason = "provider remaining quota"
            for seconds, token_limit, request_limit in (
                (60, self.limits["tpm"], self.limits["rpm"]),
                (86400, self.limits["tpd"], self.limits["rpd"]),
            ):
                window = [a for a in attempts if a["at"] > current - seconds]
                total = sum(a["charged"] for a in window)
                count = len(window)
                for entry in window:
                    if total + reserve <= token_limit and count + 1 <= request_limit:
                        break
                    expiry = entry["at"] + seconds + 0.01
                    if expiry > until:
                        until, reason = expiry, f"local rolling {seconds}s budget"
                    total -= entry["charged"]
                    count -= 1
            delay = until - current
            if delay <= 0:
                break
            if until - started > self.max_wait:
                self.save()
                raise BudgetStop(
                    f"{reason}; earliest local resume Unix UTC {until:.2f}; external usage may delay it"
                )
            self.sleep(min(delay, 60))
            if self.clock() <= current:
                raise BudgetStop("Quota clock did not advance; stopping bounded wait")
        entry = {
            "at": self.clock(),
            "input_estimate": input_estimate,
            "reserved": reserve,
            "charged": reserve,
            "usage_policy": "missing-or-failed: full reservation",
        }
        for resource, info in self.state.get("provider_remaining", {}).items():
            if info["until"] > self.clock():
                info["remaining"] -= reserve if resource == "tokens" else 1
        self.state["attempts"].append(entry)
        self.save()  # A crash or network failure still consumes the reservation.
        return entry

    @staticmethod
    def reset_seconds(value: str) -> float | None:
        try:
            result = float(value)
        except ValueError:
            parts = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", value)
            if not parts or "".join(n + unit for n, unit in parts) != value:
                return None
            result = sum(
                float(n) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
                for n, unit in parts
            )
        return result if math.isfinite(result) and result >= 0 else None

    def reconcile(
        self,
        entry: dict[str, Any],
        body: bytes,
        headers: Mapping[str, str],
        status: int,
    ) -> None:
        if 200 <= status < 300:
            try:
                usage = json.loads(body).get("usage", {})
                total = usage.get("total_tokens")
                if type(total) is int and total > 0:
                    entry.update(
                        charged=total,
                        usage_policy="provider total_tokens",
                        actual_tokens=total,
                    )
            except ValueError, AttributeError, TypeError:
                pass
        normalized = {k.lower(): v for k, v in headers.items()}
        cooldown = 0.0
        unknown = False
        for resource in ("tokens", "requests"):
            remaining = normalized.get(f"x-ratelimit-remaining-{resource}")
            try:
                exhausted = remaining is not None and float(remaining) < (
                    entry["reserved"] if resource == "tokens" else 1
                )
            except ValueError:
                exhausted = False
            if remaining is not None:
                reset = self.reset_seconds(
                    normalized.get(f"x-ratelimit-reset-{resource}", "")
                )
                try:
                    amount = float(remaining)
                except ValueError:
                    amount = 0.0
                if math.isfinite(amount):
                    self.state.setdefault("provider_remaining", {})[resource] = {
                        "remaining": amount,
                        "until": self.clock() + (reset if reset is not None else 86400),
                    }
                if exhausted:
                    unknown |= reset is None
                    cooldown = max(cooldown, reset or 0)
        if status == 429:
            retry_value = normalized.get("retry-after", "")
            retry = self.reset_seconds(retry_value)
            if retry is None:
                try:
                    retry = max(
                        0.0,
                        parsedate_to_datetime(retry_value).timestamp() - self.clock(),
                    )
                except ValueError, TypeError, OverflowError:
                    pass
            unknown |= retry is None and cooldown == 0
            cooldown = max(cooldown, retry or 0)
        entry["status"] = status
        entry["provider_limit_headers"] = {
            k: v
            for k, v in normalized.items()
            if k.startswith("x-ratelimit-") or k == "retry-after"
        }
        if unknown:
            self.state["blocked_until"] = max(
                self.state["blocked_until"], self.clock() + 86400
            )
        elif cooldown:
            self.state["blocked_until"] = max(
                self.state["blocked_until"], self.clock() + cooldown
            )
        self.save()
        if unknown and status == 429:
            raise BudgetStop(
                "Provider quota exhausted without usable reset; conservative 24h cooldown persisted; verify account quota before resume"
            )
