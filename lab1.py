from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol, runtime_checkable


@dataclass(frozen=True)
class AIDeclaration:
    used: bool = False
    model: str | None = None
    details: str | None = None


@dataclass(frozen=True)
class Submission:
    submission_id: str
    student_id: str
    assignment_id: str
    timestamp: datetime
    text: str
    code: str
    ai_declaration: AIDeclaration
    schema_version: int = 1


@dataclass(frozen=True)
class Assignment:
    assignment_id: str
    title: str
    template_lines: tuple[str, ...] = ()


@dataclass(frozen=True)
class Evidence:
    line_no: int
    source: str
    excerpt: str


@dataclass(frozen=True)
class RubricFeedback:
    criterion_id: str
    status: str
    score: float | None
    explanation: str


@dataclass(frozen=True)
class AnalysisReport:
    analyzer_id: str
    analyzer_version: str
    submission_id: str
    similarity: float | None
    rubric_feedback: tuple[RubricFeedback, ...]
    evidence: tuple[Evidence, ...]
    review_required: bool = False


@dataclass(frozen=True)
class AnalysisContext:
    assignment: Assignment
    settings: dict[str, Any]


@dataclass(frozen=True)
class ValidationError:
    code: str
    field: str
    message: str
    line_no: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": self.line_no,
            "code": self.code,
            "field": self.field,
            "message": self.message,
        }


@dataclass(frozen=True)
class StoredSubmission:
    submission: Submission
    content_hash: str


REQUIRED_FIELDS = (
    "submission_id",
    "student_id",
    "assignment_id",
    "timestamp",
    "text",
    "code",
)
OPTIONAL_FIELDS = ("ai_declaration", "schema_version")
KNOWN_FIELDS = frozenset(REQUIRED_FIELDS + OPTIONAL_FIELDS)


def canonical_content(submission: Submission) -> str:
    return json.dumps(asdict(submission), sort_keys=True, default=str, separators=(",", ":"))


def submission_content_hash(submission: Submission) -> str:
    return hashlib.sha256(canonical_content(submission).encode("utf-8")).hexdigest()


def _parse_timestamp(value: Any, line_no: int | None) -> tuple[datetime | None, list[ValidationError]]:
    if not isinstance(value, str):
        return None, [ValidationError("invalid_type", "timestamp", "timestamp должен быть строкой", line_no)]
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None, [ValidationError("invalid_timestamp", "timestamp", f"Некорректный timestamp: {value!r}", line_no)]
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None, [ValidationError("invalid_timestamp", "timestamp", "timestamp должен содержать часовой пояс", line_no)]
    return parsed, []


def _parse_ai_declaration(value: Any, line_no: int | None) -> tuple[AIDeclaration | None, list[ValidationError]]:
    if value is None:
        return AIDeclaration(), []
    if not isinstance(value, dict):
        return None, [ValidationError("invalid_type", "ai_declaration", "ai_declaration должен быть объектом", line_no)]
    errors: list[ValidationError] = []
    unknown = sorted(set(value) - {"used", "model", "details"})
    for name in unknown:
        errors.append(ValidationError("unknown_field", f"ai_declaration.{name}", "Неизвестное поле AI-декларации", line_no))
    used = value.get("used", False)
    if not isinstance(used, bool):
        errors.append(ValidationError("invalid_type", "ai_declaration.used", "used должен быть логическим", line_no))
    model = value.get("model")
    details = value.get("details")
    if model is not None and not isinstance(model, str):
        errors.append(ValidationError("invalid_type", "ai_declaration.model", "model должен быть строкой", line_no))
    if details is not None and not isinstance(details, str):
        errors.append(ValidationError("invalid_type", "ai_declaration.details", "details должен быть строкой", line_no))
    if errors:
        return None, errors
    return AIDeclaration(used=used, model=model, details=details), []


def parse_submission(raw: Any, line_no: int | None = None) -> tuple[Submission | None, list[ValidationError]]:
    if not isinstance(raw, dict):
        return None, [ValidationError("invalid_type", "$", "Запись должна быть JSON-объектом", line_no)]
    errors: list[ValidationError] = []
    for name in REQUIRED_FIELDS:
        if name not in raw:
            errors.append(ValidationError("missing_value", name, "Обязательное поле отсутствует", line_no))
    for name in sorted(set(raw) - KNOWN_FIELDS):
        errors.append(ValidationError("unknown_field", name, "Неизвестное поле", line_no))
    for name in ("submission_id", "student_id", "assignment_id"):
        if name in raw:
            value = raw[name]
            if not isinstance(value, str):
                errors.append(ValidationError("invalid_type", name, "Значение должно быть строкой", line_no))
            elif not value.strip():
                errors.append(ValidationError("missing_value", name, "Значение не может быть пустым", line_no))
    for name in ("text", "code"):
        if name in raw and not isinstance(raw[name], str):
            errors.append(ValidationError("invalid_type", name, "Значение должно быть строкой", line_no))
    schema_version = raw.get("schema_version", 1)
    if not isinstance(schema_version, int) or isinstance(schema_version, bool) or schema_version < 1:
        errors.append(ValidationError("invalid_type", "schema_version", "schema_version должен быть положительным целым", line_no))
    timestamp = None
    if "timestamp" in raw:
        timestamp, timestamp_errors = _parse_timestamp(raw["timestamp"], line_no)
        errors.extend(timestamp_errors)
    declaration = None
    if "ai_declaration" in raw:
        declaration, declaration_errors = _parse_ai_declaration(raw["ai_declaration"], line_no)
        errors.extend(declaration_errors)
    else:
        declaration = AIDeclaration()
    if errors:
        return None, errors
    assert timestamp is not None and declaration is not None
    return (
        Submission(
            submission_id=raw["submission_id"],
            student_id=raw["student_id"],
            assignment_id=raw["assignment_id"],
            timestamp=timestamp,
            text=raw["text"],
            code=raw["code"],
            ai_declaration=declaration,
            schema_version=schema_version,
        ),
        [],
    )


@dataclass(frozen=True)
class IntakeOutcome:
    status: str
    submission_id: str
    line_no: int | None
    content_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": self.line_no,
            "submission_id": self.submission_id,
            "content_hash": self.content_hash,
            "status": self.status,
        }


class InMemorySubmissionRepository:
    def __init__(self) -> None:
        self._items: dict[str, StoredSubmission] = {}

    def get(self, submission_id: str) -> StoredSubmission | None:
        return self._items.get(submission_id)

    def add(self, submission: Submission) -> StoredSubmission:
        if submission.submission_id in self._items:
            raise KeyError(submission.submission_id)
        stored = StoredSubmission(submission, submission_content_hash(submission))
        self._items[submission.submission_id] = stored
        return stored

    def all(self) -> list[StoredSubmission]:
        return list(self._items.values())


class SubmissionIntakeService:
    def __init__(self, repository: InMemorySubmissionRepository) -> None:
        self.repository = repository

    def submit(self, raw: Any, line_no: int | None = None) -> tuple[IntakeOutcome | None, list[ValidationError]]:
        submission, errors = parse_submission(raw, line_no)
        if errors or submission is None:
            return None, errors
        content_hash = submission_content_hash(submission)
        existing = self.repository.get(submission.submission_id)
        if existing is not None:
            if existing.content_hash == content_hash:
                return IntakeOutcome("duplicate", submission.submission_id, line_no, content_hash), []
            return None, [
                ValidationError(
                    "conflict",
                    "submission_id",
                    "submission_id уже принят с другим содержимым",
                    line_no,
                )
            ]
        self.repository.add(submission)
        return IntakeOutcome("accepted", submission.submission_id, line_no, content_hash), []


@dataclass(frozen=True)
class ImportResult:
    accepted: tuple[IntakeOutcome, ...]
    duplicate: tuple[IntakeOutcome, ...]
    errors: tuple[ValidationError, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": [item.to_dict() for item in self.accepted],
            "duplicate": [item.to_dict() for item in self.duplicate],
            "errors": [item.to_dict() for item in self.errors],
        }


class JsonlSubmissionSource:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._handle = None

    def __enter__(self) -> "JsonlSubmissionSource":
        self._handle = self.path.open("r", encoding="utf-8", newline="")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        return False

    def lines(self) -> Iterator[tuple[int, str]]:
        if self._handle is None:
            raise RuntimeError("Источник должен открываться через with")
        for line_no, line in enumerate(self._handle, 1):
            yield line_no, line


def iter_jsonl_records(path: str | Path) -> Iterator[tuple[int, Any, ValidationError | None]]:
    with JsonlSubmissionSource(path) as source:
        for line_no, line in source.lines():
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line), None
            except json.JSONDecodeError as exc:
                yield line_no, None, ValidationError(
                    "invalid_json",
                    "$",
                    f"Повреждённый JSON: {exc.msg} (позиция {exc.pos})",
                    line_no,
                )


class InMemorySubmissionSource:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = [dict(record) for record in records]
        self._open = False

    def __enter__(self) -> "InMemorySubmissionSource":
        self._open = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._open = False
        return False

    def lines(self) -> Iterator[tuple[int, str]]:
        if not self._open:
            raise RuntimeError("Источник должен открываться через with")
        for index, record in enumerate(self.records, 1):
            yield index, json.dumps(record, ensure_ascii=False)


def import_source(source: Any, service: SubmissionIntakeService) -> ImportResult:
    accepted: list[IntakeOutcome] = []
    duplicate: list[IntakeOutcome] = []
    errors: list[ValidationError] = []
    with source:
        for line_no, line in source.lines():
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(
                    ValidationError(
                        "invalid_json",
                        "$",
                        f"Повреждённый JSON: {exc.msg} (позиция {exc.pos})",
                        line_no,
                    )
                )
                continue
            outcome, validation_errors = service.submit(raw, line_no)
            if outcome is not None:
                if outcome.status == "accepted":
                    accepted.append(outcome)
                else:
                    duplicate.append(outcome)
            errors.extend(validation_errors)
    return ImportResult(tuple(accepted), tuple(duplicate), tuple(errors))


def import_jsonl(path: str | Path, service: SubmissionIntakeService) -> ImportResult:
    return import_source(JsonlSubmissionSource(path), service)


@runtime_checkable
class Analyzer(Protocol):
    analyzer_id: str
    analyzer_version: str

    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        ...


class LengthAnalyzer:
    analyzer_id = "length"
    analyzer_version = "1.0"

    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        text_lines = sum(1 for line in submission.text.splitlines() if line.strip())
        code_lines = sum(1 for line in submission.code.splitlines() if line.strip())
        feedback = (
            RubricFeedback(
                "text_nonempty_lines",
                "insufficient_evidence",
                None,
                f"Непустых строк текста: {text_lines}",
            ),
            RubricFeedback(
                "code_nonempty_lines",
                "insufficient_evidence",
                None,
                f"Непустых строк кода: {code_lines}",
            ),
        )
        return AnalysisReport(
            analyzer_id=self.analyzer_id,
            analyzer_version=self.analyzer_version,
            submission_id=submission.submission_id,
            similarity=None,
            rubric_feedback=feedback,
            evidence=(),
        )


class TemplateAnalyzer:
    analyzer_id = "template"
    analyzer_version = "1.0"

    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        template = tuple(line.strip() for line in context.assignment.template_lines if line.strip())
        if not template:
            return AnalysisReport(
                self.analyzer_id,
                self.analyzer_version,
                submission.submission_id,
                None,
                (RubricFeedback("template", "insufficient_evidence", None, "Шаблон задания не задан"),),
                (),
            )
        evidence: list[Evidence] = []
        matched: set[str] = set()
        for source_name, content in (("text", submission.text), ("code", submission.code)):
            for line_no, line in enumerate(content.splitlines(), 1):
                stripped = line.strip()
                if stripped in template and stripped not in matched:
                    matched.add(stripped)
                    evidence.append(Evidence(line_no, source_name, stripped))
        similarity = round(len(matched) / len(template), 3)
        status = "satisfied" if len(matched) == len(template) else "not_satisfied"
        return AnalysisReport(
            analyzer_id=self.analyzer_id,
            analyzer_version=self.analyzer_version,
            submission_id=submission.submission_id,
            similarity=similarity,
            rubric_feedback=(
                RubricFeedback(
                    "template_match",
                    status,
                    similarity,
                    f"Совпало строк шаблона: {len(matched)} из {len(template)}",
                ),
            ),
            evidence=tuple(evidence),
        )


class AIDeclarationAnalyzer:
    analyzer_id = "ai-declaration"
    analyzer_version = "1.0"

    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        declaration = submission.ai_declaration
        if declaration.used and not (declaration.model or declaration.details):
            return AnalysisReport(
                self.analyzer_id,
                self.analyzer_version,
                submission.submission_id,
                None,
                (RubricFeedback("ai_declaration", "not_satisfied", None, "AI заявлен без модели и пояснения"),),
                (),
                review_required=True,
            )
        message = "AI не заявлен" if not declaration.used else "AI-декларация заполнена"
        return AnalysisReport(
            self.analyzer_id,
            self.analyzer_version,
            submission.submission_id,
            None,
            (RubricFeedback("ai_declaration", "satisfied", None, message),),
            (),
        )


class AnalyzerRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], Analyzer]] = {}

    def register(self, analyzer_id: str, factory: Callable[[], Analyzer]) -> None:
        self._factories[analyzer_id] = factory

    def create(self, analyzer_id: str) -> Analyzer:
        try:
            factory = self._factories[analyzer_id]
        except KeyError:
            raise LookupError(f"Неизвестный анализатор: {analyzer_id}") from None
        return factory()

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))


class AnalysisService:
    def __init__(self, registry: AnalyzerRegistry) -> None:
        self.registry = registry

    def analyze(
        self,
        analyzer_id: str,
        submission: Submission,
        assignment: Assignment,
        settings: dict[str, Any] | None = None,
    ) -> AnalysisReport:
        analyzer = self.registry.create(analyzer_id)
        context = AnalysisContext(assignment=assignment, settings=dict(settings or {}))
        return analyzer.analyze(submission, context)


def default_registry() -> AnalyzerRegistry:
    registry = AnalyzerRegistry()
    registry.register("length", LengthAnalyzer)
    registry.register("template", TemplateAnalyzer)
    registry.register("ai-declaration", AIDeclarationAnalyzer)
    return registry


def report_to_dict(report: AnalysisReport) -> dict[str, Any]:
    data = asdict(report)
    data["rubric_feedback"] = list(data["rubric_feedback"])
    data["evidence"] = list(data["evidence"])
    return data


def analyzer_contract_tests(submission: Submission, assignment: Assignment) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    service = AnalysisService(default_registry())
    original = canonical_content(submission)
    lines = {"text": submission.text.splitlines(), "code": submission.code.splitlines()}
    for analyzer_id in ("length", "template", "ai-declaration"):
        report = service.analyze(analyzer_id, submission, assignment)
        first = report_to_dict(report)
        second = report_to_dict(service.analyze(analyzer_id, submission, assignment))
        checks = {
            "identity": report.analyzer_id == analyzer_id and report.submission_id == submission.submission_id,
            "score": report.similarity is None or 0 <= report.similarity <= 1,
            "feedback": len(report.rubric_feedback) > 0,
            "scores": all(item.score is None or 0 <= item.score <= 1 for item in report.rubric_feedback),
            "evidence": all(
                1 <= item.line_no <= len(lines.get(item.source, [])) for item in report.evidence
            ),
            "deterministic": first == second,
        }
        results.append(
            {
                "analyzer_id": analyzer_id,
                "passed": all(checks.values()),
                "checks": checks,
            }
        )
    results.append(
        {
            "analyzer_id": "input-immutability",
            "passed": canonical_content(submission) == original,
            "checks": {"unchanged": canonical_content(submission) == original},
        }
    )
    return results


def run_demo() -> dict[str, Any]:
    sample = {
        "submission_id": "sub-001",
        "student_id": "student-17",
        "assignment_id": "hw-01",
        "timestamp": "2026-09-10T12:00:00+03:00",
        "text": "Решение сортирует список пузырьком.\nСложность O(n^2).",
        "code": "def solve(data):\n    for i in range(len(data)):\n        for j in range(len(data) - 1):\n            if data[j] > data[j + 1]:\n                data[j], data[j + 1] = data[j + 1], data[j]\n    return data\n",
        "ai_declaration": {"used": False},
    }
    conflict = dict(sample)
    conflict["text"] = "Другое содержимое"
    cases = [
        ("valid", sample),
        ("duplicate", sample),
        ("conflict", conflict),
        ("invalid_timestamp", {**sample, "submission_id": "sub-002", "timestamp": "вчера"}),
        ("empty_student", {**sample, "submission_id": "sub-003", "student_id": "   "}),
        ("unknown_field", {**sample, "submission_id": "sub-004", "grade": 5}),
        ("wrong_type", {**sample, "submission_id": "sub-005", "code": 42}),
    ]
    repository = InMemorySubmissionRepository()
    service = SubmissionIntakeService(repository)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "submissions.jsonl"
        lines = []
        for name, record in cases:
            lines.append(json.dumps(record, ensure_ascii=False))
        lines.append('{"submission_id": "broken", ')
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        result = import_jsonl(path, service)
        memory_service = SubmissionIntakeService(InMemorySubmissionRepository())
        memory_result = import_source(InMemorySubmissionSource([sample, sample, conflict]), memory_service)
        closing_source = JsonlSubmissionSource(path)
        try:
            with closing_source:
                raise RuntimeError("stop")
        except RuntimeError:
            pass
        assignment = Assignment(
            "hw-01",
            "Сортировка",
            ("def solve(data):", "    for i in range(len(data)):"),
        )
        analysis = AnalysisService(default_registry())
        stored = repository.get("sub-001")
        reports = []
        if stored is not None:
            for analyzer_id in analysis.registry.ids():
                reports.append(report_to_dict(analysis.analyze(analyzer_id, stored.submission, assignment)))
        return {
            "import": result.to_dict(),
            "analyzers": list(analysis.registry.ids()),
            "reports": reports,
            "source_contract": {
                "file_accepted": len(result.accepted),
                "memory_accepted": len(memory_result.accepted),
                "memory_duplicate": len(memory_result.duplicate),
                "memory_conflicts": [item.code for item in memory_result.errors],
                "file_closed": closing_source._handle is None,
                "passed": len(result.accepted) == 1
                and len(memory_result.accepted) == 1
                and len(memory_result.duplicate) == 1
                and [item.code for item in memory_result.errors] == ["conflict"]
                and closing_source._handle is None,
            },
            "analyzer_contract": analyzer_contract_tests(stored.submission, assignment) if stored else [],
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lab1")
    subparsers = parser.add_subparsers(dest="command")
    import_parser = subparsers.add_parser("import", help="Импорт JSONL")
    import_parser.add_argument("path")
    subparsers.add_parser("demo", help="Показать сценарии приёма и анализа")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "import":
        service = SubmissionIntakeService(InMemorySubmissionRepository())
        result = import_jsonl(args.path, service)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0
    print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
