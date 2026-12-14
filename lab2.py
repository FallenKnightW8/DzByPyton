from __future__ import annotations

import ast
import builtins
import gc
import hashlib
import io
import itertools
import json
import keyword
import platform
import re
import statistics
import sys
import tempfile
import time
import tokenize
import tracemalloc
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

TEMPLATE_LINES = (
    "def solve(data):",
    "    result = []",
    "    return result",
)

BASE_SOLUTIONS = (
    (
        "bubble_sort",
        "hw1",
        "def solve(data):\n"
        "    for i in range(len(data)):\n"
        "        for j in range(len(data) - i - 1):\n"
        "            if data[j] > data[j + 1]:\n"
        "                data[j], data[j + 1] = data[j + 1], data[j]\n"
        "    return data\n",
    ),
    (
        "sum_even",
        "hw1",
        "def solve(data):\n"
        "    total = 0\n"
        "    for value in data:\n"
        "        if value % 2 == 0:\n"
        "            total += value\n"
        "    return total\n",
    ),
    (
        "count_vowels",
        "hw1",
        "def solve(data):\n"
        "    vowels = set('aeiou')\n"
        "    count = 0\n"
        "    for char in data.lower():\n"
        "        if char in vowels:\n"
        "            count += 1\n"
        "    return count\n",
    ),
    (
        "fibonacci",
        "hw1",
        "def solve(data):\n"
        "    result = []\n"
        "    first, second = 0, 1\n"
        "    while len(result) < data:\n"
        "        result.append(first)\n"
        "        first, second = second, first + second\n"
        "    return result\n",
    ),
    (
        "dedup",
        "hw1",
        "def solve(data):\n"
        "    seen = set()\n"
        "    result = []\n"
        "    for item in data:\n"
        "        if item not in seen:\n"
        "            seen.add(item)\n"
        "            result.append(item)\n"
        "    return result\n",
    ),
    (
        "transpose",
        "hw1",
        "def solve(data):\n"
        "    result = []\n"
        "    for column in range(len(data[0])):\n"
        "        row = []\n"
        "        for line in data:\n"
        "            row.append(line[column])\n"
        "        result.append(row)\n"
        "    return result\n",
    ),
    (
        "word_freq",
        "hw2",
        "def solve(data):\n"
        "    counts = {}\n"
        "    for word in data.split():\n"
        "        counts[word] = counts.get(word, 0) + 1\n"
        "    return counts\n",
    ),
    (
        "binary_search",
        "hw2",
        "def solve(data):\n"
        "    target = data[0]\n"
        "    values = sorted(data[1])\n"
        "    low, high = 0, len(values) - 1\n"
        "    while low <= high:\n"
        "        middle = (low + high) // 2\n"
        "        if values[middle] == target:\n"
        "            return middle\n"
        "        if values[middle] < target:\n"
        "            low = middle + 1\n"
        "        else:\n"
        "            high = middle - 1\n"
        "    return -1\n",
    ),
)

TEMPLATE_OPERATIONS = (
    "item + 1",
    "item + 2",
    "item + 3",
    "item + 4",
    "item + 5",
    "item + 6",
    "item + 7",
    "item + 8",
)


@dataclass(frozen=True)
class SubmissionRecord:
    submission_id: str
    student_id: str
    assignment_id: str
    family_id: str
    split_group: str
    variant: str
    code: str


@dataclass(frozen=True)
class TokenItem:
    text: str
    line: int


@dataclass
class CodeFeatures:
    submission_id: str
    method: str
    ngrams: frozenset[tuple[str, ...]]
    line_map: dict[tuple[str, ...], int]
    template_matches: int
    error: str | None = None


@dataclass(frozen=True)
class Evidence:
    submission_id: str
    line_no: int
    excerpt: str


@dataclass(frozen=True)
class MethodResult:
    submission_a: str
    submission_b: str
    method: str
    score: float | None
    undefined: bool
    template_only: bool
    fallback: bool
    error: str | None
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class LabeledPair:
    submission_a: str
    submission_b: str
    assignment_id: str
    derivation_relation: bool
    template_only: bool
    split: str


TOKEN_IGNORED = {
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENCODING,
    tokenize.ENDMARKER,
}


def stable_bucket(value: str, modulo: int = 2) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest(), 16) % modulo


def reformat(code: str) -> str:
    return "\n\n".join(code.splitlines()) + "\n"


def rename_identifiers(code: str) -> str:
    tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    mapping: dict[str, str] = {}
    rebuilt: list[tuple[int, str]] = []
    for token in tokens:
        if (
            token.type == tokenize.NAME
            and not keyword.iskeyword(token.string)
            and not hasattr(builtins, token.string)
        ):
            if token.string not in mapping:
                mapping[token.string] = f"var_{len(mapping)}"
            rebuilt.append((token.type, mapping[token.string]))
        else:
            rebuilt.append((token.type, token.string))
    return tokenize.untokenize(rebuilt)


def template_variant_code(index: int) -> str:
    operation = TEMPLATE_OPERATIONS[index % len(TEMPLATE_OPERATIONS)]
    return (
        "def solve(data):\n"
        "    result = []\n"
        "    for item in data:\n"
        f"        result.append({operation})\n"
        "    return result\n"
    )


def build_corpus() -> list[SubmissionRecord]:
    submissions: list[SubmissionRecord] = []
    for index, (name, assignment, code) in enumerate(BASE_SOLUTIONS):
        family = f"fam_{name}"
        variants = (
            ("original", code),
            ("copy", reformat(code)),
            ("rename", rename_identifiers(code)),
        )
        for variant, variant_code in variants:
            submissions.append(
                SubmissionRecord(
                    submission_id=f"{family}-{variant}",
                    student_id=f"student-{name}-{variant}",
                    assignment_id=assignment,
                    family_id=family,
                    split_group=family,
                    variant=variant,
                    code=variant_code,
                )
            )
        submissions.append(
            SubmissionRecord(
                submission_id=f"{family}-template",
                student_id=f"student-{name}-template",
                assignment_id=assignment,
                family_id=f"{family}-template",
                split_group=family,
                variant="template",
                code=template_variant_code(index),
            )
        )
    first = submissions[0]
    submissions.append(
        SubmissionRecord(
            submission_id=f"{first.family_id}-version2",
            student_id=first.student_id,
            assignment_id=first.assignment_id,
            family_id=first.family_id,
            split_group=first.split_group,
            variant="version2",
            code=first.code.replace("j + 1", "k + 1"),
        )
    )
    submissions.append(
        SubmissionRecord(
            submission_id="broken-hw1-a",
            student_id="student-broken-a",
            assignment_id="hw1",
            family_id="fam_broken",
            split_group="fam_broken",
            variant="broken",
            code="def solve(data)\n    return data\n",
        )
    )
    submissions.append(
        SubmissionRecord(
            submission_id="broken-hw1-b",
            student_id="student-broken-b",
            assignment_id="hw1",
            family_id="fam_broken",
            split_group="fam_broken",
            variant="broken",
            code="def solve(data):\nreturn data\n",
        )
    )
    submissions.append(
        SubmissionRecord(
            submission_id="empty-hw2-a",
            student_id="student-empty-a",
            assignment_id="hw2",
            family_id="fam_empty_a",
            split_group="fam_empty",
            variant="empty",
            code="",
        )
    )
    submissions.append(
        SubmissionRecord(
            submission_id="empty-hw2-b",
            student_id="student-empty-b",
            assignment_id="hw2",
            family_id="fam_empty_b",
            split_group="fam_empty",
            variant="empty",
            code="",
        )
    )
    return submissions


def assignment_of(submission_id: str, submissions: dict[str, SubmissionRecord]) -> str:
    return submissions[submission_id].assignment_id


def split_map(submissions: Iterable[SubmissionRecord]) -> dict[str, str]:
    groups = sorted({item.split_group for item in submissions})
    return {
        group: ("tuning" if index % 2 == 0 else "evaluation")
        for index, group in enumerate(groups)
    }


def build_labels(submissions: list[SubmissionRecord]) -> list[LabeledPair]:
    sides = split_map(submissions)
    labels: list[LabeledPair] = []
    for left, right in itertools.combinations(submissions, 2):
        if left.assignment_id != right.assignment_id:
            continue
        if left.student_id == right.student_id:
            continue
        if sides[left.split_group] != sides[right.split_group]:
            continue
        template_only = left.variant == "template" and right.variant == "template"
        derivation = left.family_id == right.family_id and not template_only
        labels.append(
            LabeledPair(
                submission_a=left.submission_id,
                submission_b=right.submission_id,
                assignment_id=left.assignment_id,
                derivation_relation=derivation,
                template_only=template_only,
                split=sides[left.split_group],
            )
        )
    return labels


def template_line_numbers(code: str) -> tuple[set[int], int]:
    normalized = {line.strip() for line in TEMPLATE_LINES}
    matched: set[int] = set()
    for line_no, line in enumerate(code.splitlines(), 1):
        if line.strip() in normalized:
            matched.add(line_no)
    return matched, len(matched)


def token_features(record: SubmissionRecord) -> CodeFeatures:
    excluded_lines, template_matches = template_line_numbers(record.code)
    items: list[TokenItem] = []
    try:
        stream = tokenize.generate_tokens(io.StringIO(record.code).readline)
        for token in stream:
            if token.type in TOKEN_IGNORED:
                continue
            if token.start[0] in excluded_lines:
                continue
            items.append(TokenItem(token.string, token.start[0]))
    except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
        message = str(exc)
        return CodeFeatures(record.submission_id, "token", frozenset(), {}, template_matches, message)
    tokens = tuple(item.text for item in items)
    ngrams: set[tuple[str, ...]] = set()
    line_map: dict[tuple[str, ...], int] = {}
    for index in range(len(tokens) - 2):
        gram = tokens[index : index + 3]
        ngrams.add(gram)
        line_map.setdefault(gram, items[index].line)
    return CodeFeatures(record.submission_id, "token", frozenset(ngrams), line_map, template_matches)


class NormalizeNames(ast.NodeTransformer):
    def __init__(self) -> None:
        self.mapping: dict[str, str] = {}

    def rename(self, name: str) -> str:
        if name not in self.mapping:
            self.mapping[name] = f"v{len(self.mapping)}"
        return self.mapping[name]

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self.rename(node.id)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self.rename(node.arg)
        self.generic_visit(node)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self.rename(node.name)
        self.generic_visit(node)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.name = self.rename(node.name)
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.name = self.rename(node.name)
        self.generic_visit(node)
        return node


DUMP_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s\w]")


def ast_features(record: SubmissionRecord) -> CodeFeatures:
    _, template_matches = template_line_numbers(record.code)
    if not record.code.strip():
        return CodeFeatures(record.submission_id, "ast", frozenset(), {}, template_matches)
    try:
        tree = ast.parse(record.code)
    except SyntaxError as exc:
        message = f"SyntaxError: {exc.msg} (строка {exc.lineno})"
        return CodeFeatures(record.submission_id, "ast", frozenset(), {}, template_matches, message)
    normalized = NormalizeNames().visit(tree)
    ast.fix_missing_locations(normalized)
    dump = ast.dump(normalized, annotate_fields=False)
    tokens = DUMP_TOKEN.findall(dump)
    ngrams: set[tuple[str, ...]] = set()
    line_map: dict[tuple[str, ...], int] = {}
    for index in range(len(tokens) - 2):
        gram = tuple(tokens[index : index + 3])
        ngrams.add(gram)
        line_map[gram] = 0
    return CodeFeatures(record.submission_id, "ast", frozenset(ngrams), line_map, template_matches)


def jaccard(left: frozenset[tuple[str, ...]], right: frozenset[tuple[str, ...]]) -> float | None:
    union = left | right
    if not union:
        return None
    return len(left & right) / len(union)


class ComparisonService:
    def __init__(self, method: str = "token", config: dict[str, Any] | None = None) -> None:
        self.method = method
        self.config = dict(config or {"ngram": 3})
        self.config_hash = hashlib.sha256(
            json.dumps(self.config, sort_keys=True).encode("utf-8")
        ).hexdigest()
        self.submissions: dict[str, SubmissionRecord] = {}
        self._features: dict[tuple[str, str], CodeFeatures] = {}
        self._cache: dict[tuple[str, str], MethodResult] = {}

    def load(self, records: Iterable[SubmissionRecord]) -> None:
        for record in records:
            self.submissions[record.submission_id] = record

    def features(self, submission_id: str) -> CodeFeatures:
        record = self.submissions[submission_id]
        key = (hashlib.sha256(record.code.encode("utf-8")).hexdigest(), self.config_hash)
        if key not in self._features:
            extractor = token_features if self.method == "token" else ast_features
            self._features[key] = extractor(record)
        return self._features[key]

    def compare(self, left_id: str, right_id: str) -> MethodResult:
        key = tuple(sorted((left_id, right_id)))
        if key in self._cache:
            return self._cache[key]
        left_record = self.submissions[left_id]
        right_record = self.submissions[right_id]
        left = self.features(left_id)
        right = self.features(right_id)
        score = jaccard(left.ngrams, right.ngrams)
        template_only = (
            left.template_matches == len(TEMPLATE_LINES)
            and right.template_matches == len(TEMPLATE_LINES)
        )
        fallback = False
        error = None
        evidence: list[Evidence] = []
        if self.method == "ast" and (left.error or right.error):
            fallback = True
            error = left.error or right.error
            token_left = token_features(left_record)
            token_right = token_features(right_record)
            score = jaccard(token_left.ngrams, token_right.ngrams)
            left, right = token_left, token_right
        if score is not None:
            common = sorted(left.ngrams & right.ngrams, key=lambda gram: (len(gram), gram))[:5]
            for gram in common:
                left_line = left.line_map.get(gram, 0)
                right_line = right.line_map.get(gram, 0)
                if left_line > 0:
                    evidence.append(Evidence(left_id, left_line, " ".join(gram)[:80]))
                if right_line > 0:
                    evidence.append(Evidence(right_id, right_line, " ".join(gram)[:80]))
        result = MethodResult(
            submission_a=left_id,
            submission_b=right_id,
            method=self.method,
            score=None if score is None else round(score, 4),
            undefined=score is None,
            template_only=template_only,
            fallback=fallback,
            error=error,
            evidence=tuple(evidence),
        )
        self._cache[key] = result
        return result

    def candidate_pairs(self) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        ids = sorted(self.submissions)
        for left_id, right_id in itertools.combinations(ids, 2):
            left = self.submissions[left_id]
            right = self.submissions[right_id]
            if left.assignment_id != right.assignment_id:
                continue
            if left.student_id == right.student_id:
                continue
            pairs.append((left_id, right_id))
        return pairs

    def top_k(self, submission_id: str, k: int = 5) -> list[tuple[str, float]]:
        target = self.submissions[submission_id]
        scored: list[tuple[str, float]] = []
        for other_id, other in self.submissions.items():
            if other_id == submission_id:
                continue
            if other.assignment_id != target.assignment_id:
                continue
            if other.student_id == target.student_id:
                continue
            result = self.compare(submission_id, other_id)
            if result.score is not None:
                scored.append((other_id, result.score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]


def iter_corpus(path: str | Path) -> Iterator[SubmissionRecord]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if raw.get("assignment_id") not in {"hw1", "hw2"}:
                raise ValueError(f"Строка {line_no}: неизвестное задание")
            if not isinstance(raw.get("code"), str):
                raise ValueError(f"Строка {line_no}: код должен быть строкой")
            yield SubmissionRecord(
                submission_id=raw["submission_id"],
                student_id=raw["student_id"],
                assignment_id=raw["assignment_id"],
                family_id=raw["family_id"],
                split_group=raw["split_group"],
                variant=raw["variant"],
                code=raw["code"],
            )


def lazy_features(path: str | Path, method: str) -> Iterator[CodeFeatures]:
    extractor = token_features if method == "token" else ast_features
    for record in iter_corpus(path):
        yield extractor(record)


@dataclass(frozen=True)
class Metrics:
    tp: int
    fp: int
    tn: int
    fn: int
    undefined: int
    total: int

    @property
    def precision(self) -> float:
        denominator = self.tp + self.fp
        return 0.0 if denominator == 0 else self.tp / denominator

    @property
    def recall(self) -> float:
        denominator = self.tp + self.fn
        return 0.0 if denominator == 0 else self.tp / denominator

    @property
    def f1(self) -> float:
        denominator = self.precision + self.recall
        return 0.0 if denominator == 0 else 2 * self.precision * self.recall / denominator

    @property
    def undefined_share(self) -> float:
        return 0.0 if self.total == 0 else self.undefined / self.total

    def to_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "undefined": self.undefined,
            "total": self.total,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "undefined_share": round(self.undefined_share, 4),
        }


def measure(pairs: list[LabeledPair], results: dict[tuple[str, str], MethodResult], threshold: float) -> Metrics:
    tp = fp = tn = fn = undefined = 0
    for pair in pairs:
        result = results[tuple(sorted((pair.submission_a, pair.submission_b)))]
        if result.score is None:
            undefined += 1
            predicted = False
        else:
            predicted = result.score >= threshold
        if predicted and pair.derivation_relation:
            tp += 1
        elif predicted and not pair.derivation_relation:
            fp += 1
        elif not predicted and pair.derivation_relation:
            fn += 1
        else:
            tn += 1
    return Metrics(tp, fp, tn, fn, undefined, len(pairs))


def choose_threshold(pairs: list[LabeledPair], results: dict[tuple[str, str], MethodResult]) -> float:
    best_threshold = 0.5
    best_key = (-1.0, -1.0)
    for step in range(5, 100, 5):
        threshold = step / 100
        metrics = measure(pairs, results, threshold)
        key = (metrics.f1, metrics.precision)
        if key > best_key:
            best_key = key
            best_threshold = threshold
    return best_threshold


def pair_results(service: ComparisonService, labels: list[LabeledPair]) -> dict[tuple[str, str], MethodResult]:
    results: dict[tuple[str, str], MethodResult] = {}
    for label in labels:
        key = tuple(sorted((label.submission_a, label.submission_b)))
        results[key] = service.compare(*key)
    return results


def profile_pipeline(records: list[SubmissionRecord], sizes: tuple[int, ...] = (100, 1000, 5000)) -> list[dict[str, Any]]:
    report: list[dict[str, Any]] = []
    for size in sizes:
        subset = [records[index % len(records)] for index in range(size)]
        wall_times: list[float] = []
        for _ in range(3):
            gc.collect()
            started = time.perf_counter()
            collected = [token_features(record) for record in subset]
            wall_times.append(time.perf_counter() - started)
            del collected
        gc.collect()
        tracemalloc.start()
        collected = [token_features(record) for record in subset]
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del collected
        report.append(
            {
                "records": size,
                "median_wall_s": round(statistics.median(wall_times), 4),
                "peak_memory_mb": round(peak / (1024 * 1024), 3),
            }
        )
    return report


class NgramIndex:
    version = "index-v1"

    def __init__(self, service: ComparisonService, max_df: int = 50) -> None:
        self.service = service
        self.max_df = max_df
        self.postings: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for submission_id in service.submissions:
            for gram in service.features(submission_id).ngrams:
                self.postings[gram].add(submission_id)

    def candidates(self, submission_id: str) -> set[str]:
        target = self.service.submissions[submission_id]
        overlap: dict[str, int] = defaultdict(int)
        for gram in self.service.features(submission_id).ngrams:
            ids = self.postings.get(gram, ())
            if not ids or len(ids) > self.max_df:
                continue
            for other_id in ids:
                if other_id != submission_id:
                    overlap[other_id] += 1
        candidates: set[str] = set()
        for other_id, shared in overlap.items():
            other = self.service.submissions[other_id]
            if other.assignment_id != target.assignment_id:
                continue
            if other.student_id == target.student_id:
                continue
            if shared >= 2:
                candidates.add(other_id)
        if not candidates:
            return set(self.service.submissions) - {submission_id}
        return candidates

    def top_k(self, submission_id: str, k: int = 5) -> list[tuple[str, float]]:
        scored: list[tuple[str, float]] = []
        for other_id in self.candidates(submission_id):
            result = self.service.compare(submission_id, other_id)
            if result.score is not None:
                scored.append((other_id, result.score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]


def benchmark_index(base_records: list[SubmissionRecord], size: int = 1200, k: int = 5) -> dict[str, Any]:
    subset: list[SubmissionRecord] = []
    for index in range(size):
        base = base_records[index % len(base_records)]
        subset.append(
            SubmissionRecord(
                submission_id=f"synthetic-{index}",
                student_id=f"synthetic-student-{index}",
                assignment_id=base.assignment_id,
                family_id=base.family_id,
                split_group=base.split_group,
                variant=base.variant,
                code=base.code,
            )
        )
    service = ComparisonService("token")
    service.load(subset)
    index = NgramIndex(service)
    query_ids = [item.submission_id for item in subset[:25]]
    full_times: list[float] = []
    index_times: list[float] = []
    hits = 0
    total_expected = 0
    for query_id in query_ids:
        started = time.perf_counter()
        full = service.top_k(query_id, k)
        full_times.append(time.perf_counter() - started)
        started = time.perf_counter()
        candidates = index.top_k(query_id, k)
        index_times.append(time.perf_counter() - started)
        full_ids = {item[0] for item in full}
        candidate_ids = {item[0] for item in candidates}
        hits += len(full_ids & candidate_ids)
        total_expected += len(full_ids)
    return {
        "corpus_size": size,
        "queries": len(query_ids),
        "index_version": index.version,
        "median_full_ms": round(statistics.median(full_times) * 1000, 3),
        "median_index_ms": round(statistics.median(index_times) * 1000, 3),
        "candidate_recall": round(hits / total_expected, 4) if total_expected else 0.0,
    }


def error_examples(
    labels: list[LabeledPair],
    results: dict[tuple[str, str], MethodResult],
    threshold: float,
    limit: int = 5,
) -> list[dict[str, Any]]:
    mismatches: list[dict[str, Any]] = []
    for label in labels:
        result = results[tuple(sorted((label.submission_a, label.submission_b)))]
        predicted = result.score is not None and result.score >= threshold
        if predicted == label.derivation_relation:
            continue
        mismatches.append(
            {
                "split": label.split,
                "pair": [label.submission_a, label.submission_b],
                "derivation_relation": label.derivation_relation,
                "template_only": label.template_only,
                "score": result.score,
                "decision": "flagged" if predicted else "not_flagged",
                "kind": "false_positive" if predicted else "false_negative",
                "reason": (
                    "общий шаблон без отношения производности"
                    if label.template_only and predicted
                    else "порог не достигнут"
                    if not predicted
                    else "структурное совпадение"
                ),
            }
        )
    ordinary = [item for item in mismatches if not item["template_only"]]
    templated = [item for item in mismatches if item["template_only"]]
    selected = ordinary[: max(0, limit - 1)]
    if templated:
        selected = selected + templated[:1]
    if len(selected) < limit:
        selected = selected + ordinary[max(0, limit - 1) :] + templated[1:]
    return selected[:limit]


def run_experiment(corpus: list[SubmissionRecord]) -> dict[str, Any]:
    labels = build_labels(corpus)
    by_student: dict[str, list[str]] = defaultdict(list)
    for record in corpus:
        by_student[record.student_id].append(record.submission_id)
    repeated = {
        student: sorted(versions)
        for student, versions in by_student.items()
        if len(versions) > 1
    }
    tuning = [item for item in labels if item.split == "tuning"]
    evaluation = [item for item in labels if item.split == "evaluation"]
    methods: dict[str, Any] = {}
    for method in ("token", "ast"):
        service = ComparisonService(method)
        service.load(corpus)
        tuning_results = pair_results(service, tuning)
        threshold = choose_threshold(tuning, tuning_results)
        evaluation_results = pair_results(service, evaluation)
        methods[method] = {
            "threshold": threshold,
            "tuning_metrics": measure(tuning, tuning_results, threshold).to_dict(),
            "evaluation_metrics": measure(evaluation, evaluation_results, threshold).to_dict(),
            "errors": error_examples(evaluation, evaluation_results, threshold, 3)
            + error_examples(tuning, tuning_results, threshold, 2),
            "fallbacks": sum(1 for item in evaluation_results.values() if item.fallback),
            "parse_errors": sorted(
                {
                    service.features(submission_id).error
                    for submission_id in service.submissions
                    if service.features(submission_id).error
                }
            ),
        }
    return {
        "corpus_size": len(corpus),
        "labeled_pairs": len(labels),
        "tuning_pairs": len(tuning),
        "evaluation_pairs": len(evaluation),
        "positives": sum(1 for item in labels if item.derivation_relation),
        "template_pairs": sum(1 for item in labels if item.template_only),
        "repeated_versions": repeated,
        "repeated_versions_excluded": True,
        "methods": methods,
    }


def run_demo() -> dict[str, Any]:
    corpus = build_corpus()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "corpus.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in corpus:
                handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        streamed = list(iter_corpus(path))
        features = list(lazy_features(path, "token"))
    experiment = run_experiment(streamed)
    token_service = ComparisonService("token")
    token_service.load(streamed)
    streamed_by_id = {record.submission_id: record for record in streamed}
    top = token_service.top_k("fam_bubble_sort-original", 5)
    profile = profile_pipeline(streamed)
    index_report = benchmark_index(streamed)
    template_result = token_service.compare("fam_bubble_sort-template", "fam_sum_even-template")
    copy_result = token_service.compare("fam_bubble_sort-original", "fam_bubble_sort-copy")
    empty_result = token_service.compare("empty-hw2-a", "empty-hw2-b")
    top_valid = all(
        other_id != "fam_bubble_sort-original"
        and streamed_by_id[other_id].assignment_id == "hw1"
        and streamed_by_id[other_id].student_id != streamed_by_id["fam_bubble_sort-original"].student_id
        for other_id, _ in top
    )
    acceptance = {
        "exact_copy_max": copy_result.score == 1.0,
        "template_explained": template_result.template_only is True,
        "empty_is_undefined": empty_result.undefined and empty_result.score is None,
        "top_k_valid": top_valid,
    }
    return {
        "acceptance": acceptance,
        "experiment": experiment,
        "features_extracted": len(features),
        "template_example": asdict(template_result),
        "top_k": top,
        "profile": profile,
        "index_optimization": index_report,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "seed": 42,
            "token_ngram": 3,
            "ast_ngram": 3,
            "profile_repeats": 3,
            "profile_sizes": [100, 1000, 5000],
            "threshold_step": 0.05,
        },
    }


def main() -> int:
    print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
