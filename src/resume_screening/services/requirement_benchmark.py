import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.graded_retrieval_evaluation import (
    GradedRetrievalBenchmarkCase,
    RelevanceGrade,
)
from resume_screening.schemas.job import JobProfile, JobRequirement

CaseKey = tuple[str, str, str]


@dataclass
class BenchmarkItem:
    case: GradedRetrievalBenchmarkCase
    requirement: JobRequirement
    evidence: list[CandidateEvidence]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def verify_benchmark(
    data_dir: Path,
    expected_manifest_hash: str | None = None,
) -> dict:
    manifest_path = data_dir / "benchmark_manifest.json"

    if expected_manifest_hash is not None:
        if sha256_file(manifest_path) != expected_manifest_hash:
            raise ValueError("Benchmark manifest hash mismatch.")

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    for filename, expected_hash in manifest["file_sha256"].items():
        path = data_dir / filename

        if sha256_file(path) != expected_hash:
            raise ValueError(
                f"Benchmark file hash mismatch: {filename}"
            )

    return manifest


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def load_requirement_benchmark(
    data_dir: Path,
    split: str,
    expected_manifest_hash: str | None = None,
) -> list[BenchmarkItem]:
    if split not in {"development", "test"}:
        raise ValueError("Invalid benchmark split.")

    manifest = verify_benchmark(
        data_dir,
        expected_manifest_hash,
    )

    candidates: dict[str, list[CandidateEvidence]] = {}
    jobs: dict[str, JobProfile] = {}

    for record in load_jsonl(
        data_dir / "candidate_evidence.jsonl"
    ):
        if record["split"] != split:
            continue

        candidate_id = record["candidate_id"]

        if candidate_id in candidates:
            raise ValueError("Duplicate candidate ID.")

        evidence = [
            CandidateEvidence.model_validate(item)
            for item in record["evidence"]
        ]

        ids = [item.evidence_id for item in evidence]

        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Invalid candidate evidence.")

        candidates[candidate_id] = evidence

    for record in load_jsonl(
        data_dir / "job_requirements.jsonl"
    ):
        if record["split"] != split:
            continue

        job = JobProfile.model_validate(record["job"])

        if job.job_id in jobs:
            raise ValueError("Duplicate job ID.")

        jobs[job.job_id] = job

    expected: dict[
        CaseKey,
        tuple[JobRequirement, list[CandidateEvidence]],
    ] = {}

    for candidate_id, evidence in candidates.items():
        for job_id, job in jobs.items():
            for requirement in job.requirements:
                key = (
                    candidate_id,
                    job_id,
                    requirement.requirement_id,
                )

                if key in expected:
                    raise ValueError("Duplicate benchmark case.")

                expected[key] = (requirement, evidence)

    annotations: dict[
        CaseKey,
        dict[str, RelevanceGrade],
    ] = defaultdict(dict)

    grade_mapping: dict[str, RelevanceGrade] = {
        "0": 0,
        "1": 1,
        "2": 2,
        "3": 3,
    }

    annotation_path = data_dir / f"annotations_{split}.csv"

    with annotation_path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        for row in csv.DictReader(file):
            key = (
                row["candidate_id"],
                row["job_id"],
                row["requirement_id"],
            )

            if row["split"] != split or key not in expected:
                raise ValueError("Unexpected annotation case.")

            requirement, evidence = expected[key]

            evidence_by_id = {
                item.evidence_id: item.text
                for item in evidence
            }

            evidence_id = row["evidence_id"]

            if evidence_id not in evidence_by_id:
                raise ValueError("Unknown annotated evidence ID.")

            if evidence_id in annotations[key]:
                raise ValueError("Duplicate annotation.")

            if row["requirement_text"] != requirement.description:
                raise ValueError("Requirement text mismatch.")

            if row["evidence_text"] != evidence_by_id[evidence_id]:
                raise ValueError("Evidence text mismatch.")

            if row["grade"] not in grade_mapping:
                raise ValueError("Invalid or missing grade.")

            annotations[key][evidence_id] = grade_mapping[
                row["grade"]
            ]

    if set(annotations) != set(expected):
        raise ValueError("Incomplete benchmark cases.")

    items: list[BenchmarkItem] = []

    for key, (requirement, evidence) in expected.items():
        grades = annotations[key]

        evidence_ids = {
            item.evidence_id
            for item in evidence
        }

        if set(grades) != evidence_ids:
            raise ValueError("Incomplete evidence annotations.")

        case = GradedRetrievalBenchmarkCase(
            candidate_id=key[0],
            job_id=key[1],
            requirement_id=key[2],
            grades=grades,
        )

        items.append(
            BenchmarkItem(
                case=case,
                requirement=requirement,
                evidence=evidence,
            )
        )

    statistics = manifest["splits"][split]

    if len(items) != statistics["cases"]:
        raise ValueError("Unexpected number of benchmark cases.")

    judgment_count = sum(
        len(item.case.grades)
        for item in items
    )

    if judgment_count != statistics["judgments"]:
        raise ValueError("Unexpected number of judgments.")

    return items
