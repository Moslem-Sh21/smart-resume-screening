import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobRequirement, RequirementCategory
from resume_screening.schemas.llm_assessment_summary import (
    ConditionStatus,
    RequirementStatus,
)
from resume_screening.schemas.rag_context import RequirementRAGContext
from resume_screening.schemas.requirement_decomposition import (
    RequirementDecomposition,
)
from resume_screening.schemas.retrieval import RetrievalHit
from resume_screening.services.llm_explanation import (
    RequirementExplanationResult,
)

EvidenceRole = Literal["support", "contradiction", "related"]

EVIDENCE_ROLES: tuple[EvidenceRole, ...] = (
    "support",
    "contradiction",
    "related",
)


class BenchmarkModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GoldEvidence(BenchmarkModel):
    support: list[str] = Field(default_factory=list)
    contradiction: list[str] = Field(default_factory=list)
    related: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_roles(self) -> Self:
        ids = self.support + self.contradiction + self.related

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate annotated evidence IDs.")

        return self

    @property
    def status(self) -> ConditionStatus:
        if self.support and self.contradiction:
            return "conflicting_evidence"

        if self.contradiction:
            return "contradicted"

        if self.support:
            return "supported"

        return "insufficient_evidence"


class BenchmarkRequirement(BenchmarkModel):
    id: str
    description: str
    category: RequirementCategory
    normalized_skills: list[str]
    minimum_years: float | None
    conditions: list[str]
    alternative_groups: list[list[str]]

    @model_validator(mode="after")
    def validate_condition_groups(self) -> Self:
        condition_ids = set(self.conditions)

        if not condition_ids:
            raise ValueError("Benchmark requirement has no conditions.")

        if len(condition_ids) != len(self.conditions):
            raise ValueError("Duplicate benchmark conditions.")

        groups = [
            frozenset(group)
            for group in self.alternative_groups
        ]

        if not groups or any(not group for group in groups):
            raise ValueError("Empty benchmark alternative group.")

        if len(groups) != len(set(groups)):
            raise ValueError("Duplicate benchmark alternative groups.")

        if any(
            len(group) != len(set(group))
            for group in self.alternative_groups
        ):
            raise ValueError("Repeated condition in alternative group.")

        if set().union(*groups) != condition_ids:
            raise ValueError("Invalid benchmark condition coverage.")

        return self

    def to_requirement(self) -> JobRequirement:
        return JobRequirement(
            requirement_id=self.id,
            description=self.description,
            category=self.category,
            importance="required",
            normalized_skills=self.normalized_skills,
            minimum_years=self.minimum_years,
        )


class BenchmarkCandidate(BenchmarkModel):
    candidate_id: str
    evidence: list[CandidateEvidence]
    gold: dict[str, GoldEvidence]
    expected: dict[str, RequirementStatus]

    def to_candidate(self) -> CandidateProfile:
        return CandidateProfile(
            candidate_id=self.candidate_id,
            evidence=self.evidence,
        )


class ExplanationBenchmark(BenchmarkModel):
    version: Literal["1.0.0"]
    source: Literal["Synthetic diagnostic benchmark"]
    requirements: list[BenchmarkRequirement]
    candidates: list[BenchmarkCandidate]

    @model_validator(mode="after")
    def validate_benchmark(self) -> Self:
        requirement_ids = {
            item.id for item in self.requirements
        }

        candidate_ids = {
            item.candidate_id for item in self.candidates
        }

        if not requirement_ids or not candidate_ids:
            raise ValueError("Benchmark must not be empty.")

        if len(requirement_ids) != len(self.requirements):
            raise ValueError("Duplicate benchmark requirement IDs.")

        if len(candidate_ids) != len(self.candidates):
            raise ValueError("Duplicate benchmark candidate IDs.")

        all_conditions = {
            condition
            for requirement in self.requirements
            for condition in requirement.conditions
        }

        for candidate in self.candidates:
            evidence_ids = {
                item.evidence_id
                for item in candidate.evidence
            }

            if len(evidence_ids) != len(candidate.evidence):
                raise ValueError("Duplicate source evidence IDs.")

            if set(candidate.expected) != requirement_ids:
                raise ValueError("Incomplete requirement annotations.")

            if set(candidate.gold) != all_conditions:
                raise ValueError("Incomplete condition annotations.")

            for labels in candidate.gold.values():
                annotated_ids = set(
                    labels.support
                    + labels.contradiction
                    + labels.related
                )

                if not annotated_ids <= evidence_ids:
                    raise ValueError("Unknown annotated evidence ID.")

        return self


def load_explanation_benchmark(
    path: Path,
) -> ExplanationBenchmark:
    return ExplanationBenchmark.model_validate_json(
        path.read_text(encoding="utf-8")
    )


def build_full_context(
    candidate: CandidateProfile,
    job_id: str,
    requirement: JobRequirement,
) -> RequirementRAGContext:
    """Use every source passage without retrieval or truncation."""

    hits = [
        RetrievalHit(
            evidence=item.model_copy(deep=True),
            score=0.0,
            rank=index,
        )
        for index, item in enumerate(
            candidate.evidence,
            start=1,
        )
    ]

    return RequirementRAGContext(
        candidate_id=candidate.candidate_id,
        job_id=job_id,
        requirement=requirement.model_copy(deep=True),
        retrieval_method="full_context",
        query_text=requirement.description,
        evidence=hits,
        retrieved_count=len(hits),
        max_evidence_chars=max(
            1,
            sum(len(item.evidence.text) for item in hits),
        ),
    )


def condition_matches(
    key: str,
    description: str,
) -> bool:
    """Benchmark-specific mapping, not a production semantic verifier."""

    text = description.casefold()

    if key == "python_duration":
        return bool(
            "python" in text
            and "professional" in text
            and re.search(r"\b(?:three|3)\s*\+?\s*years?\b", text)
            and (
                "at least" in text
                or "minimum" in text
                or "3+" in text
            )
        )

    if key == "model_evaluation":
        return (
            "evaluat" in text
            and "model" in text
        )

    if key == "ecs":
        return (
            ("ecs" in text or "elastic container service" in text)
            and "deploy" in text
            and "professional" in text
        )

    if key == "kubernetes":
        return (
            "kubernetes" in text
            and "deploy" in text
            and "professional" in text
        )

    if key in {"python", "sql"}:
        return (
            key in text
            and "develop" in text
            and "professional" in text
        )

    return False


def map_benchmark_conditions(
    requirement: BenchmarkRequirement,
    decomposition: RequirementDecomposition,
) -> dict[str, str]:
    """Align generated condition IDs with benchmark annotations."""

    if decomposition.status != "proposed":
        raise ValueError("Benchmark decomposition requires review.")

    if len(decomposition.conditions) != len(requirement.conditions):
        raise ValueError("Unexpected decomposition condition count.")

    mapping: dict[str, str] = {}

    for condition in decomposition.conditions:
        matches = [
            key
            for key in requirement.conditions
            if condition_matches(
                key,
                condition.description,
            )
        ]

        if len(matches) != 1 or matches[0] in mapping:
            raise ValueError(
                "Cannot unambiguously map benchmark condition."
            )

        mapping[matches[0]] = condition.condition_id

    if set(mapping) != set(requirement.conditions):
        raise ValueError("Incomplete benchmark condition mapping.")

    expected_groups = {
        frozenset(mapping[key] for key in group)
        for group in requirement.alternative_groups
    }

    actual_groups = {
        frozenset(group)
        for group in decomposition.alternative_groups
    }

    if actual_groups != expected_groups:
        raise ValueError("Incorrect requirement logical structure.")

    return mapping


@dataclass(frozen=True)
class RelationCounts:
    true_positive: int
    false_positive: int
    false_negative: int

    @property
    def precision(self) -> float | None:
        denominator = self.true_positive + self.false_positive

        if denominator == 0:
            return None

        return self.true_positive / denominator

    @property
    def recall(self) -> float | None:
        denominator = self.true_positive + self.false_negative

        if denominator == 0:
            return None

        return self.true_positive / denominator


def compare_evidence(
    expected: set[str],
    predicted: set[str],
) -> RelationCounts:
    return RelationCounts(
        true_positive=len(expected & predicted),
        false_positive=len(predicted - expected),
        false_negative=len(expected - predicted),
    )


@dataclass(frozen=True)
class CaseMetrics:
    requirement_correct: bool
    condition_correct: int
    condition_total: int
    false_support_conditions: int
    missed_support_conditions: int
    gold_support_conditions: int
    no_gold_support_conditions: int
    relations: dict[EvidenceRole, RelationCounts]


def evaluate_explanation_case(
    candidate: BenchmarkCandidate,
    requirement: BenchmarkRequirement,
    condition_map: dict[str, str],
    result: RequirementExplanationResult,
) -> CaseMetrics:
    """Evaluate a validated explanation against full-corpus annotations."""

    if result.candidate_id != candidate.candidate_id:
        raise ValueError("Benchmark result candidate mismatch.")

    if result.requirement_id != requirement.id:
        raise ValueError("Benchmark result requirement mismatch.")

    if set(condition_map) != set(requirement.conditions):
        raise ValueError("Invalid benchmark condition mapping.")

    if len(set(condition_map.values())) != len(condition_map):
        raise ValueError("Duplicate mapped condition IDs.")

    if result.assessment is None:
        raise ValueError("No completed assessment to evaluate.")

    actual_conditions = {
        item.condition_id: item
        for item in result.assessment.conditions
    }

    actual_statuses = {
        item.condition_id: item.status
        for item in result.summary.conditions
    }

    expected_ids = set(condition_map.values())

    if (
        set(actual_conditions) != expected_ids
        or set(actual_statuses) != expected_ids
    ):
        raise ValueError("Unexpected assessment condition IDs.")

    relations: dict[EvidenceRole, RelationCounts] = {
        role: RelationCounts(0, 0, 0)
        for role in EVIDENCE_ROLES
    }

    correct = 0
    false_support = 0
    missed_support = 0
    gold_support = 0
    no_gold_support = 0

    for key, condition_id in condition_map.items():
        gold = candidate.gold[key]
        actual = actual_conditions[condition_id]

        correct += int(
            actual_statuses[condition_id] == gold.status
        )

        gold_roles: dict[EvidenceRole, set[str]] = {
            "support": set(gold.support),
            "contradiction": set(gold.contradiction),
            "related": set(gold.related),
        }

        actual_roles: dict[EvidenceRole, set[str]] = {
            "support": {
                citation.evidence_id
                for citation in actual.supporting_citations
            },
            "contradiction": {
                citation.evidence_id
                for citation in actual.contradicting_citations
            },
            "related": {
                citation.evidence_id
                for citation in actual.related_insufficient_citations
            },
        }

        if gold.support:
            gold_support += 1

            if not (
                gold_roles["support"]
                & actual_roles["support"]
            ):
                missed_support += 1

        else:
            no_gold_support += 1

            if actual_roles["support"]:
                false_support += 1

        for role in EVIDENCE_ROLES:
            counts = compare_evidence(
                gold_roles[role],
                actual_roles[role],
            )

            previous = relations[role]

            relations[role] = RelationCounts(
                true_positive=(
                    previous.true_positive + counts.true_positive
                ),
                false_positive=(
                    previous.false_positive + counts.false_positive
                ),
                false_negative=(
                    previous.false_negative + counts.false_negative
                ),
            )

    return CaseMetrics(
        requirement_correct=(
            result.summary.status
            == candidate.expected[requirement.id]
        ),
        condition_correct=correct,
        condition_total=len(condition_map),
        false_support_conditions=false_support,
        missed_support_conditions=missed_support,
        gold_support_conditions=gold_support,
        no_gold_support_conditions=no_gold_support,
        relations=relations,
    )
