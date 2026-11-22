"""HTTP-agnostic facade for single-problem P2 -> P3 -> (H1) code generation (lane C)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import cast

from jsonschema import ValidationError as JsonSchemaValidationError
from jsonschema import validate
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from codegen.concepts import ConceptCatalog, load_catalog, validate_schema_catalog
from codegen.grounding import (
    GroundingConfigError,
    NullReferenceProvider,
    ReferenceProvider,
    ReferenceSolution,
    format_references_for_prompt,
    is_grounding_enabled,
)
from codegen.harness import (
    REPAIR_TEMPLATES,
    FacadeHarnessRunner,
    HarnessConfig,
    HarnessConfigError,
    PairContext,
    format_repair_prompt_version,
    resolve_feedback_strategy,
    select_winning_round,
    sha256_text,
)
from codegen.judge.http_client import JudgeConfigError, JudgeError, JudgeTest
from codegen.languages import CodeExtractionError, LanguageSpec, resolve_language
from codegen.llm.budget import BudgetStop
from codegen.llm.client import LLMFinishError, LLMResponseError, LLMTransportError
from codegen.pilot import (
    SYSTEM,
    Pilot,
    PilotJudge,
    PilotLLM,
    parse_json_array,
    safe_error,
)
from codegen.provenance import (
    ProvenanceError,
    format_prompt_version,
    resolve_llm_provenance,
    utc_now,
)
from config.settings import (
    DEFAULT_LLM_JSON_MODE,
    REPO_ROOT,
    resolve_llm_json_mode,
)


class CodegenFacadeError(RuntimeError):
    """Base domain exception for ``CodegenFacade`` (E2)."""


class JudgeUnavailable(CodegenFacadeError):
    """Judge service is unreachable, misconfigured, or returned a protocol error."""


class LLMUnavailable(CodegenFacadeError):
    """LLM service failed transport, response validation, or code generation."""


class StorageUnavailable(CodegenFacadeError):
    """Local prompt or artifact storage failed during generation."""


class QuotaExhausted(CodegenFacadeError):
    """LLM token or request budget is exhausted."""


class InvalidProblem(CodegenFacadeError):
    """Problem request is malformed or missing required fields/tests."""


def _reject_bool(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("Boolean is not valid for numeric field")
    return value


class ProblemTestCase(BaseModel):
    """Single test case supplied directly in an ``ApproachRequest``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    input_text: str
    expected_output: str

    @model_validator(mode="before")
    @classmethod
    def _coerce_test_shape(cls, value: object) -> object:
        if isinstance(value, JudgeTest):
            return {
                "id": value.id,
                "input_text": value.input_text,
                "expected_output": value.expected_output,
            }
        if isinstance(value, Mapping):
            raw = dict(value)
            if "input" in raw and "input_text" not in raw:
                raw["input_text"] = raw.pop("input")
            if "output" in raw and "expected_output" not in raw:
                raw["expected_output"] = raw.pop("output")
            return raw
        return value

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Test id must not be blank")
        return value

    def to_judge_test(self) -> JudgeTest:
        """Convert to a ``JudgeTest`` instance."""
        return JudgeTest(
            id=self.id,
            input_text=self.input_text,
            expected_output=self.expected_output,
        )


class FacadeConfig(BaseModel):
    """Configuration injected into ``CodegenFacade``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    language: str = "cpp17"
    approaches: int = Field(default=3, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    seed: int = 42
    model_id: str = "gemma-4-31b-it"
    api_style: str = "gemini"
    provider: str | None = None
    model_revision: str | None = None
    quantization: str | None = None
    harness_enabled: bool = False
    harness: HarnessConfig | None = None
    references_n: int = Field(default=0, ge=0)
    prompts_dir: Path | None = None

    @field_validator("approaches", "seed", "references_n", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: object) -> object:
        return _reject_bool(value)

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str) -> str:
        resolve_language(value)
        return value

    @field_validator("model_id")
    @classmethod
    def _validate_model_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model_id must not be blank")
        return value.strip()

    def provenance_env(self) -> dict[str, str]:
        """Build an env mapping representing this facade provenance configuration."""
        env = {
            "LLM_MODEL": self.model_id,
            "LLM_API_STYLE": self.api_style,
        }
        if self.provider is not None and self.provider.strip():
            env["LLM_PROVIDER"] = self.provider.strip()
        if self.model_revision is not None and self.model_revision.strip():
            env["LLM_MODEL_REVISION"] = self.model_revision.strip()
        if self.quantization is not None and self.quantization.strip():
            env["LLM_QUANTIZATION"] = self.quantization.strip()
        return env

    @model_validator(mode="after")
    def _validate_provenance(self) -> FacadeConfig:
        resolve_llm_provenance(self.provenance_env(), utc_now)
        return self


class ApproachRequest(BaseModel):
    """Pydantic request model for single-problem generation in ``CodegenFacade``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    problem_id: str = "inline"
    title: str = ""
    statement: str
    input_spec: str = ""
    output_spec: str = ""
    constraints: str = ""
    time_limit_ms: int = 2000
    memory_limit_mb: int = 256
    tests: list[ProblemTestCase] = Field(default_factory=list)
    language: str | None = None
    approaches: int | None = None
    harness_enabled: bool | None = None
    harness: HarnessConfig | None = None
    references_n: int | None = None

    def __init__(self, **data: object) -> None:
        try:
            super().__init__(**data)
        except ValidationError as error:
            raise InvalidProblem(f"Invalid problem request: {error}") from error

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        raw = dict(value)
        if "id" in raw and "problem_id" not in raw:
            raw["problem_id"] = raw.pop("id")
        if isinstance(raw.get("tests"), list):
            normalized_tests: list[object] = []
            for idx, item in enumerate(raw["tests"], 1):
                if isinstance(item, Mapping) and "id" not in item:
                    normalized_tests.append({"id": str(idx), **item})
                else:
                    normalized_tests.append(item)
            raw["tests"] = normalized_tests
        return raw

    @field_validator("problem_id", "statement")
    @classmethod
    def _require_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be blank")
        return value

    @field_validator(
        "time_limit_ms",
        "memory_limit_mb",
        "approaches",
        "references_n",
        mode="before",
    )
    @classmethod
    def _reject_bool_fields(cls, value: object) -> object:
        return _reject_bool(value)

    @field_validator("time_limit_ms", "memory_limit_mb")
    @classmethod
    def _require_positive_limits(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("Time and memory limits must be positive integers")
        return value

    @field_validator("approaches")
    @classmethod
    def _validate_optional_approaches(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("approaches must be >= 1")
        return value

    @field_validator("references_n")
    @classmethod
    def _validate_optional_references_n(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError("references_n must be >= 0")
        return value


class RoundVerdict(BaseModel):
    """Per-round verdict and provenance returned by ``CodegenFacade``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    round: int
    verdict: str | None
    counts: dict[str, int]
    failing_test_id: str | None = None
    code_valid: bool = True
    source: str | None = None
    source_sha256: str | None = None
    prompt_sha256: str
    model_id: str | None = None
    revision: str | None = None
    serving_mode: str | None = None
    prompt_version: str | None = None
    feedback_mode: str
    judged_at: str
    error: str | None = None


class GeneratedApproach(BaseModel):
    """One generated approach, its final code, and per-round H1 history."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    approach_id: str
    approach_index: int
    approach: dict[str, object]
    code: str | None
    code_valid: bool
    source_sha256: str | None
    verdict: str | None = None
    rounds: list[RoundVerdict] = Field(default_factory=list)
    model_id: str
    revision: str
    serving_mode: str
    prompt_version: str
    reference_provider: str | None = None
    reference_ids: list[str] = Field(default_factory=list)

    @property
    def source(self) -> str | None:
        """Alias for ``code``."""
        return self.code

    @property
    def final_verdict(self) -> str | None:
        """Alias for ``verdict``."""
        return self.verdict


class ApproachResult(BaseModel):
    """Pydantic response model returned by ``CodegenFacade.generate_approaches``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    problem_id: str
    language: str
    approaches: list[GeneratedApproach]
    model_id: str
    revision: str
    serving_mode: str
    prompt_version: dict[str, str]
    reference_provider: str | None = None
    reference_ids: list[str] = Field(default_factory=list)

    @property
    def items(self) -> list[GeneratedApproach]:
        """Alias for ``approaches``."""
        return self.approaches


def _coerce_facade_config(
    config: FacadeConfig | HarnessConfig | Mapping[str, object] | None,
) -> FacadeConfig:
    if config is None:
        return FacadeConfig()
    if isinstance(config, FacadeConfig):
        return config
    if isinstance(config, HarnessConfig):
        return FacadeConfig(harness_enabled=True, harness=config)
    if isinstance(config, Mapping):
        raw = dict(config)
        if "feedback" in raw and "harness" not in raw:
            harness_cfg = HarnessConfig(**raw)
            return FacadeConfig(harness_enabled=True, harness=harness_cfg)
        return FacadeConfig.model_validate(raw)
    raise TypeError(f"Unsupported facade config type: {type(config).__name__}")


class CodegenFacade:
    """Single-problem orchestration facade for lane C service integration."""

    def __init__(
        self,
        llm: PilotLLM,
        judge: PilotJudge | None = None,
        reference_provider: ReferenceProvider | None = None,
        config: FacadeConfig | HarnessConfig | Mapping[str, object] | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
        catalog: ConceptCatalog | None = None,
    ) -> None:
        self._llm = llm
        self._judge = judge
        self._reference_provider: ReferenceProvider = (
            NullReferenceProvider()
            if reference_provider is None
            else reference_provider
        )
        self.config = _coerce_facade_config(config)
        self._clock: Callable[[], datetime] = utc_now if clock is None else clock
        self.catalog = catalog or load_catalog()
        self.schemas = {
            name: json.loads(
                (REPO_ROOT / f"schemas/{filename}").read_text(encoding="utf-8")
            )
            for name, filename in {
                "approach": "approach.schema.json",
                "fidelity": "fidelity.schema.json",
            }.items()
        }
        validate_schema_catalog(self.schemas, self.catalog)

    def _seed(self, step: str, problem_id: str, suffix: str = "") -> int:
        raw = f"{self.config.seed}:{step}:{problem_id}:{suffix}".encode()
        return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big") & 0x7FFFFFFF

    @staticmethod
    def _load_templates(
        language_spec: LanguageSpec,
        prompt_root: Path,
        *,
        grounded: bool,
    ) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
        names: dict[str, tuple[str, str]] = {}
        contents: dict[str, str] = {}
        for step, (base_name, base_file) in language_spec.prompt_templates().items():
            use_grounded = grounded and step in ("P2", "P3")
            try:
                name, filename, content = Pilot._load_step_template(
                    prompt_root, base_name, base_file, grounded=use_grounded
                )
            except OSError as error:
                raise StorageUnavailable(
                    f"Failed to read {step} prompt template {base_file!r}: {error}"
                ) from error
            names[step] = (name, filename)
            contents[step] = content
        return names, contents

    @staticmethod
    def _render_prompt(template: str, **values: object) -> str:
        rendered = template
        for key, value in values.items():
            rendered = rendered.replace("$" + key, str(value))
        return rendered

    def generate_approaches(self, request: ApproachRequest) -> ApproachResult:
        """Run P2 -> P3 -> (H1 if enabled) for one problem without HTTP coupling."""
        if not isinstance(request, ApproachRequest):
            try:
                request = ApproachRequest.model_validate(request)
            except (ValidationError, InvalidProblem) as error:
                raise InvalidProblem(str(error)) from error

        language_name = request.language or self.config.language
        try:
            language_spec = resolve_language(language_name)
        except ValueError as error:
            raise InvalidProblem(str(error)) from error

        k_approaches = (
            request.approaches
            if request.approaches is not None
            else self.config.approaches
        )
        references_n = (
            request.references_n
            if request.references_n is not None
            else self.config.references_n
        )
        harness_cfg = request.harness or self.config.harness
        harness_enabled = (
            request.harness_enabled
            if request.harness_enabled is not None
            else (self.config.harness_enabled or harness_cfg is not None)
        )
        if harness_enabled:
            if harness_cfg is None:
                raise HarnessConfigError(
                    "harness.feedback configuration is required when harness is enabled"
                )
            if self._judge is None:
                raise JudgeUnavailable(
                    "Judge is not configured but H1 harness is enabled"
                )
            if not request.tests:
                raise InvalidProblem(
                    "At least one test case is required when H1 harness is enabled"
                )

        prov_env = self.config.provenance_env()
        try:
            provenance = resolve_llm_provenance(prov_env, self._clock)
        except ProvenanceError as error:
            raise LLMUnavailable(str(error)) from error
        model_id = provenance.model_id
        serving_mode = provenance.serving_mode
        revision = provenance.revision

        if references_n > 0 and (
            isinstance(self._reference_provider, NullReferenceProvider)
            or self._reference_provider.provider_id == "null"
        ):
            raise GroundingConfigError(
                "Reference grounding is requested (references_n > 0) "
                "but reference_provider is null"
            )

        grounded = is_grounding_enabled(self._reference_provider, references_n)
        refs: list[ReferenceSolution] = []
        ref_ids: list[str] = []
        ref_provider_id: str | None = None
        if grounded:
            refs = self._reference_provider.references(request.problem_id, references_n)
            ref_ids = [item.source_submission_id for item in refs]
            ref_provider_id = self._reference_provider.provider_id

        prompt_root = self.config.prompts_dir or (REPO_ROOT / "codegen/prompts")
        template_meta, templates = self._load_templates(
            language_spec, prompt_root, grounded=grounded
        )
        step_prompt_versions: dict[str, str] = {
            "P2": format_prompt_version(template_meta["P2"][0], templates["P2"]),
            "P3": format_prompt_version(template_meta["P3"][0], templates["P3"]),
        }

        problem_dict: dict[str, object] = {
            "id": request.problem_id,
            "title": request.title,
            "statement": request.statement,
            "input_spec": request.input_spec,
            "output_spec": request.output_spec,
            "constraints": request.constraints or request.input_spec,
            "time_limit_ms": request.time_limit_ms,
            "memory_limit_mb": request.memory_limit_mb,
        }
        problem_text = Pilot.problem_text(problem_dict)
        schema = {
            **self.schemas["approach"],
            "minItems": k_approaches,
            "maxItems": k_approaches,
        }

        p2_kwargs: dict[str, object] = {
            "K": k_approaches,
            "PROBLEM": problem_text,
            "SCHEMA": json.dumps(schema),
            "CONCEPTS": json.dumps(self.catalog.prompt_rows(), ensure_ascii=False),
        }
        if grounded:
            p2_kwargs["REFERENCES"] = format_references_for_prompt(refs)
        p2_prompt = self._render_prompt(templates["P2"], **p2_kwargs)

        raw_json_mode = getattr(self._llm, "json_mode", None)
        client_style = getattr(self._llm, "api_style", None)
        json_mode = (
            resolve_llm_json_mode(
                {"LLM_JSON_MODE": raw_json_mode},
                api_style=(
                    client_style
                    if isinstance(client_style, str)
                    else self.config.api_style
                ),
            )
            if isinstance(raw_json_mode, str)
            else DEFAULT_LLM_JSON_MODE
        )

        try:
            self._llm.current_step = "P2"
            if json_mode == "schema":
                items_raw = self._llm.chat_json(
                    p2_prompt,
                    SYSTEM,
                    self.config.temperature,
                    self._seed("P2", request.problem_id),
                    schema=schema,
                    schema_name="approach",
                    max_attempts=1,
                )
                if not isinstance(items_raw, list):
                    raise LLMResponseError("P2 schema response must be a JSON array")
                validate(items_raw, schema)
                parsed_approaches = items_raw
            else:
                p2_raw = self._llm.chat(
                    p2_prompt,
                    SYSTEM,
                    self.config.temperature,
                    self._seed("P2", request.problem_id),
                )
                parsed_approaches = parse_json_array(p2_raw, schema)
        except BudgetStop as error:
            raise QuotaExhausted(str(error)) from error
        except OSError as error:
            raise StorageUnavailable(
                f"Local storage failure during P2 generation: {error}"
            ) from error
        except (
            LLMTransportError,
            LLMResponseError,
            LLMFinishError,
            json.JSONDecodeError,
            JsonSchemaValidationError,
        ) as error:
            raise LLMUnavailable(f"P2 approach generation failed: {error}") from error

        repair_runner: FacadeHarnessRunner | None = None
        if harness_enabled and harness_cfg is not None and self._judge is not None:
            repair_name, repair_file = REPAIR_TEMPLATES[language_name]
            try:
                repair_content = (prompt_root / repair_file).read_text(encoding="utf-8")
            except OSError as error:
                raise StorageUnavailable(
                    f"Failed to read repair template {repair_file!r}: {error}"
                ) from error
            step_prompt_versions["PH"] = format_repair_prompt_version(
                repair_name, repair_content
            )
            repair_runner = FacadeHarnessRunner(
                llm=self._llm,
                judge=self._judge,
                config=harness_cfg,
                feedback_strategy=resolve_feedback_strategy(harness_cfg.feedback),
                language_spec=language_spec,
                repair_template_name=repair_name,
                repair_template_content=repair_content,
                model_id=model_id,
                serving_mode=serving_mode,
                clock=self._clock,
                seed_fn=lambda pid, aid, round_idx: self._seed(
                    "PH", pid, f"{aid}:R{round_idx}"
                ),
                system_prompt=SYSTEM,
                temperature=self.config.temperature,
                error_formatter=safe_error,
                provenance_fn=lambda: resolve_llm_provenance(prov_env, self._clock),
            )

        judge_tests = tuple(test.to_judge_test() for test in request.tests)
        generated_items: list[GeneratedApproach] = []

        for index, approach_obj in enumerate(parsed_approaches):
            aid = f"A{index + 1}"
            approach_json = json.dumps(approach_obj, ensure_ascii=False)
            p3_kwargs: dict[str, object] = {
                "PROBLEM": problem_text,
                "APPROACH": approach_json,
            }
            if grounded:
                p3_kwargs["REFERENCES"] = format_references_for_prompt(refs)
            p3_prompt = self._render_prompt(templates["P3"], **p3_kwargs)
            p3_prompt_sha = sha256_text(p3_prompt)

            try:
                self._llm.current_step = "P3"
                p3_raw = self._llm.chat(
                    p3_prompt,
                    SYSTEM,
                    self.config.temperature,
                    self._seed("P3", request.problem_id, aid),
                )
                initial_source = language_spec.extract_code(p3_raw)
            except BudgetStop as error:
                raise QuotaExhausted(str(error)) from error
            except OSError as error:
                raise StorageUnavailable(
                    f"Local storage failure during P3 generation for {aid}: {error}"
                ) from error
            except (
                LLMTransportError,
                LLMResponseError,
                LLMFinishError,
                CodeExtractionError,
            ) as error:
                raise LLMUnavailable(
                    f"P3 code generation failed for {aid}: {error}"
                ) from error

            initial_source_sha = sha256_text(initial_source)
            p3_revision = resolve_llm_provenance(prov_env, self._clock).revision
            p3_pv = step_prompt_versions["P3"]

            if repair_runner is None:
                generated_items.append(
                    GeneratedApproach(
                        approach_id=aid,
                        approach_index=index,
                        approach=cast(dict[str, object], approach_obj),
                        code=initial_source,
                        code_valid=True,
                        source_sha256=initial_source_sha,
                        verdict=None,
                        rounds=[],
                        model_id=model_id,
                        revision=p3_revision,
                        serving_mode=serving_mode,
                        prompt_version=p3_pv,
                        reference_provider=ref_provider_id,
                        reference_ids=list(ref_ids),
                    )
                )
                continue

            pair = PairContext(
                problem_id=request.problem_id,
                problem_text=problem_text,
                time_limit_ms=request.time_limit_ms,
                memory_limit_mb=request.memory_limit_mb,
                tests=judge_tests,
                approach_id=aid,
                approach_index=index,
                approach_json=approach_json,
                initial_code_valid=True,
                initial_source=initial_source,
                initial_source_sha256=initial_source_sha,
                initial_prompt_sha256=p3_prompt_sha,
                initial_model_id=model_id,
                initial_revision=p3_revision,
                initial_serving_mode=serving_mode,
                initial_prompt_version=p3_pv,
            )
            try:
                round_records = repair_runner.run_pair(pair)
            except BudgetStop as error:
                raise QuotaExhausted(str(error)) from error
            except (JudgeError, JudgeConfigError) as error:
                raise JudgeUnavailable(str(error)) from error
            except OSError as error:
                raise StorageUnavailable(
                    f"Local storage failure during H1 repair for {aid}: {error}"
                ) from error
            except (
                LLMTransportError,
                LLMResponseError,
                LLMFinishError,
            ) as error:
                raise LLMUnavailable(str(error)) from error

            winner = select_winning_round(round_records)
            final_code = winner.source if winner is not None else initial_source
            final_sha = (
                winner.source_sha256 if winner is not None else initial_source_sha
            )
            final_verdict = winner.verdict if winner is not None else None
            final_model = (
                winner.model_id
                if winner is not None and winner.model_id is not None
                else model_id
            )
            final_revision = (
                winner.revision
                if winner is not None and winner.revision is not None
                else p3_revision
            )
            final_serving = (
                winner.serving_mode
                if winner is not None and winner.serving_mode is not None
                else serving_mode
            )
            final_pv = (
                winner.prompt_version
                if winner is not None and winner.prompt_version is not None
                else p3_pv
            )
            round_verdicts = [
                RoundVerdict(
                    round=rec.round,
                    verdict=rec.verdict,
                    counts=dict(rec.counts),
                    failing_test_id=rec.failing_test_id,
                    code_valid=rec.code_valid,
                    source=rec.source,
                    source_sha256=rec.source_sha256,
                    prompt_sha256=rec.prompt_sha256,
                    model_id=rec.model_id,
                    revision=rec.revision,
                    serving_mode=rec.serving_mode,
                    prompt_version=rec.prompt_version,
                    feedback_mode=rec.feedback_mode,
                    judged_at=rec.judged_at,
                    error=rec.error,
                )
                for rec in round_records
            ]
            generated_items.append(
                GeneratedApproach(
                    approach_id=aid,
                    approach_index=index,
                    approach=cast(dict[str, object], approach_obj),
                    code=final_code,
                    code_valid=final_code is not None and bool(final_code.strip()),
                    source_sha256=final_sha,
                    verdict=final_verdict,
                    rounds=round_verdicts,
                    model_id=final_model,
                    revision=final_revision,
                    serving_mode=final_serving,
                    prompt_version=final_pv,
                    reference_provider=ref_provider_id,
                    reference_ids=list(ref_ids),
                )
            )

        return ApproachResult(
            problem_id=request.problem_id,
            language=language_name,
            approaches=generated_items,
            model_id=model_id,
            revision=revision,
            serving_mode=serving_mode,
            prompt_version=step_prompt_versions,
            reference_provider=ref_provider_id,
            reference_ids=ref_ids,
        )
