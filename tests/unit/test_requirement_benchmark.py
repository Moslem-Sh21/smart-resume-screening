import csv
import json
from pathlib import Path

import pytest

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.graded_retrieval_evaluation import (
    GradedRetrievalBenchmarkCase,
)
from resume_screening.schemas.job import JobRequirement
from resume_screening.schemas.retrieval import (
    RequirementRetrievalResult,
    RetrievalHit,
)
from resume_screening.services.graded_metric_aggregation import (
    aggregate_graded_metrics,
)
from resume_screening.services.graded_retrieval_evaluation import (
    evaluate_graded_ranking,
)
from resume_screening.services.requirement_benchmark import (
    BenchmarkItem,
    load_requirement_benchmark,
    sha256_file,
)
from resume_screening.services.requirement_benchmark_runner import (
    make_strict_case,
    run_requirement_benchmark,
)


def make_items() -> list[BenchmarkItem]:
    evidence = [
        CandidateEvidence(
            evidence_id="e1",
            section="experience",
            text="Developed Python applications.",
        ),
        CandidateEvidence(
            evidence_id="e2",
            section="experience",
            text="Created Python learning projects.",
        ),
    ]

    first = BenchmarkItem(
        case=GradedRetrievalBenchmarkCase(
            candidate_id="C01",
            job_id="J01",
            requirement_id="r1",
            grades={"e1": 3, "e2": 2},
        ),
        requirement=JobRequirement(
            requirement_id="r1",
            description="Python experience",
            category="skill",
            importance="required",
        ),
        evidence=evidence,
    )

    second = BenchmarkItem(
        case=GradedRetrievalBenchmarkCase(
            candidate_id="C01",
            job_id="J01",
            requirement_id="r2",
            grades={"e1": 0, "e2": 0},
        ),
        requirement=JobRequirement(
            requirement_id="r2",
            description="SQL experience",
            category="skill",
            importance="required",
        ),
        evidence=evidence,
    )

    return [first, second]


def write_fixture(data_dir: Path) -> None:
    items = make_items()

    candidate_path = data_dir / "candidate_evidence.jsonl"

    candidate_path.write_text(
        json.dumps({
            "candidate_id": "C01",
            "split": "development",
            "evidence": [
                item.model_dump()
                for item in items[0].evidence
            ],
        }) + "\n",
        encoding="utf-8",
    )

    job_path = data_dir / "job_requirements.jsonl"

    job_path.write_text(
        json.dumps({
            "split": "development",
            "job": {
                "job_id": "J01",
                "title": "Developer",
                "requirements": [
                    item.requirement.model_dump()
                    for item in items
                ],
            },
        }) + "\n",
        encoding="utf-8",
    )

    annotation_path = (
        data_dir / "annotations_development.csv"
    )

    fields = [
        "split",
        "candidate_id",
        "job_id",
        "requirement_id",
        "evidence_id",
        "requirement_text",
        "evidence_text",
        "grade",
    ]

    with annotation_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)

        writer.writeheader()

        for item in items:
            for evidence in item.evidence:
                writer.writerow({
                    "split": "development",
                    "candidate_id": item.case.candidate_id,
                    "job_id": item.case.job_id,
                    "requirement_id": item.case.requirement_id,
                    "evidence_id": evidence.evidence_id,
                    "requirement_text": item.requirement.description,
                    "evidence_text": evidence.text,
                    "grade": item.case.grades[evidence.evidence_id],
                })

    files = [
        candidate_path,
        job_path,
        annotation_path,
    ]

    manifest = {
        "version": "1.0.0",
        "file_sha256": {
            path.name: sha256_file(path)
            for path in files
        },
        "splits": {
            "development": {
                "cases": 2,
                "judgments": 4,
            },
        },
    }

    (data_dir / "benchmark_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )


def test_load_benchmark(tmp_path: Path) -> None:
    write_fixture(tmp_path)

    items = load_requirement_benchmark(
        tmp_path,
        "development",
    )

    assert len(items) == 2
    assert items[0].case.grades == {"e1": 3, "e2": 2}
    assert items[1].case.grades == {"e1": 0, "e2": 0}


def test_modified_file_rejected(tmp_path: Path) -> None:
    write_fixture(tmp_path)

    path = tmp_path / "annotations_development.csv"

    path.write_text("modified", encoding="utf-8")

    with pytest.raises(ValueError, match="file hash mismatch"):
        load_requirement_benchmark(
            tmp_path,
            "development",
        )


def test_manifest_hash_mismatch(tmp_path: Path) -> None:
    write_fixture(tmp_path)

    with pytest.raises(ValueError, match="manifest hash mismatch"):
        load_requirement_benchmark(
            tmp_path,
            "development",
            expected_manifest_hash="incorrect",
        )


def test_invalid_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid benchmark split"):
        load_requirement_benchmark(
            tmp_path,
            "invalid",
        )


def test_supported_and_unsupported_aggregation() -> None:
    items = make_items()

    metrics = [
        evaluate_graded_ranking(
            items[0].case,
            ["e1", "e2"],
            k=2,
        ),
        evaluate_graded_ranking(
            items[1].case,
            ["e1"],
            k=2,
        ),
    ]

    summary = aggregate_graded_metrics(metrics, k=2)

    assert summary.total_cases == 2
    assert summary.cases_with_support == 1
    assert summary.cases_without_support == 1

    assert summary.mean_precision_at_k == 1.0
    assert summary.mean_recall_at_k == 1.0
    assert summary.mean_ndcg_at_k == 1.0

    assert summary.unsupported_return_rate == 1.0
    assert summary.mean_unsupported_returned_count == 1.0


def test_missed_support_rate() -> None:
    item = make_items()[0]

    metrics = evaluate_graded_ranking(
        item.case,
        [],
        k=3,
    )

    summary = aggregate_graded_metrics([metrics], k=3)

    assert summary.missed_support_rate == 1.0
    assert summary.unsupported_return_rate is None


def test_no_supported_cases() -> None:
    item = make_items()[1]

    metrics = evaluate_graded_ranking(
        item.case,
        [],
        k=3,
    )

    summary = aggregate_graded_metrics([metrics], k=3)

    assert summary.mean_precision_at_k is None
    assert summary.mean_recall_at_k is None
    assert summary.mean_ndcg_at_k is None

    assert summary.unsupported_return_rate == 0.0
    assert summary.missed_support_rate is None


def test_empty_aggregation() -> None:
    summary = aggregate_graded_metrics([], k=3)

    assert summary.total_cases == 0
    assert summary.mean_ndcg_at_k is None
    assert summary.unsupported_return_rate is None


def test_duplicate_cases_rejected() -> None:
    metrics = evaluate_graded_ranking(
        make_items()[0].case,
        ["e1"],
        k=1,
    )

    with pytest.raises(ValueError, match="Duplicate"):
        aggregate_graded_metrics(
            [metrics, metrics],
            k=1,
        )


def test_inconsistent_cutoff_rejected() -> None:
    metrics = evaluate_graded_ranking(
        make_items()[0].case,
        ["e1"],
        k=1,
    )

    with pytest.raises(ValueError, match="cutoffs"):
        aggregate_graded_metrics(
            [metrics],
            k=3,
        )


def test_strict_relevance() -> None:
    case = make_strict_case(
        make_items()[0].case
    )

    assert case.grades == {"e1": 3, "e2": 0}


def test_random_runner() -> None:
    result = run_requirement_benchmark(
        make_items(),
        cutoffs=(1, 2, 5),
    )

    assert result.summaries[1].mean_precision_at_k == 1.0

    assert (
        result.strict_summaries[1].mean_precision_at_k
        == 0.5
    )

    assert result.summaries[5].mean_recall_at_k == 1.0
    assert result.summaries[5].unsupported_return_rate == 1.0

    assert result.mean_query_latency_ms is None
    assert result.index_build_seconds is None


def test_runner_reuses_index_and_ranking() -> None:
    builds = 0
    queries = 0

    class FakeRetriever:
        def __init__(
            self,
            evidence: list[CandidateEvidence],
        ) -> None:
            nonlocal builds

            builds += 1
            self.evidence = evidence

        def retrieve(
            self,
            requirement: JobRequirement,
            top_k: int = 5,
        ) -> RequirementRetrievalResult:
            nonlocal queries

            queries += 1

            return RequirementRetrievalResult(
                requirement_id=requirement.requirement_id,
                query_text=requirement.description,
                hits=[
                    RetrievalHit(
                        evidence=item,
                        rank=index,
                        score=1.0,
                    )
                    for index, item in enumerate(
                        self.evidence[:top_k],
                        start=1,
                    )
                ],
            )

    result = run_requirement_benchmark(
        make_items(),
        retriever_factory=FakeRetriever,
    )

    assert builds == 1
    assert queries == 2

    assert set(result.summaries) == {1, 3, 5}
    assert result.summaries[1].mean_ndcg_at_k == 1.0
    assert result.mean_query_latency_ms is not None


def test_empty_runner_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        run_requirement_benchmark([])


def test_invalid_cutoffs_rejected() -> None:
    with pytest.raises(ValueError, match="cutoffs"):
        run_requirement_benchmark(
            make_items(),
            cutoffs=(0, 3),
        )
