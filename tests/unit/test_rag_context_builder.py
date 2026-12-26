import pytest

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobProfile, JobRequirement
from resume_screening.schemas.retrieval import (
    RequirementRetrievalResult,
    RetrievalHit,
)
from resume_screening.services.rag_context_builder import (
    RAGContextBuilder,
)


class RetrieverSpy:
    """Deterministic retriever that records calls during tests."""

    def __init__(self) -> None:
        self.factory_calls = 0
        self.query_calls: list[tuple[str, int]] = []

        self.evidence: list[CandidateEvidence] = []

        self.fixed_result: RequirementRetrievalResult | None = None

    def factory(
        self,
        evidence: list[CandidateEvidence],
    ) -> "RetrieverSpy":
        self.factory_calls += 1
        self.evidence = evidence

        return self

    def retrieve(
        self,
        requirement: JobRequirement,
        top_k: int = 5,
    ) -> RequirementRetrievalResult:
        self.query_calls.append(
            (requirement.requirement_id, top_k)
        )

        if self.fixed_result is not None:
            return self.fixed_result

        return RequirementRetrievalResult(
            requirement_id=requirement.requirement_id,
            query_text=requirement.description,
            hits=[
                RetrievalHit(
                    evidence=evidence,
                    score=1.0 / rank,
                    rank=rank,
                )
                for rank, evidence in enumerate(
                    self.evidence[:top_k],
                    start=1,
                )
            ],
        )


@pytest.fixture
def candidate() -> CandidateProfile:
    return CandidateProfile(
        candidate_id="candidate-001",
        evidence=[
            CandidateEvidence(
                evidence_id="ev-001",
                section="experience",
                text="Python development",
                page=1,
            ),
            CandidateEvidence(
                evidence_id="ev-002",
                section="projects",
                text="Machine learning",
                page=2,
            ),
            CandidateEvidence(
                evidence_id="ev-003",
                section="experience",
                text="Docker deployment",
                page=3,
            ),
        ],
    )


@pytest.fixture
def requirement() -> JobRequirement:
    return JobRequirement(
        requirement_id="req-001",
        description="Python development.",
        category="skill",
        importance="required",
    )


@pytest.fixture
def spy() -> RetrieverSpy:
    return RetrieverSpy()


def make_builder(
    candidate: CandidateProfile,
    spy: RetrieverSpy,
    *,
    retrieval_depth: int = 5,
    max_evidence_chars: int = 1000,
) -> RAGContextBuilder:
    return RAGContextBuilder(
        candidate,
        retrieval_depth=retrieval_depth,
        max_evidence_chars=max_evidence_chars,
        retriever_factory=spy.factory,
        retrieval_method="fake_retriever",
    )


def make_result(
    requirement: JobRequirement,
    evidence: list[CandidateEvidence],
) -> RequirementRetrievalResult:
    return RequirementRetrievalResult(
        requirement_id=requirement.requirement_id,
        query_text=requirement.description,
        hits=[
            RetrievalHit(
                evidence=item,
                score=1.0 / rank,
                rank=rank,
            )
            for rank, item in enumerate(
                evidence,
                start=1,
            )
        ],
    )


def test_build_valid_requirement_context(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    builder = make_builder(candidate, spy)

    context = builder.build_requirement_context(
        "job-001",
        requirement,
    )

    assert context.candidate_id == candidate.candidate_id
    assert context.job_id == "job-001"
    assert context.requirement == requirement
    assert context.retrieval_method == "fake_retriever"

    assert context.status == "evidence_available"
    assert context.retrieved_count == 3

    assert [
        hit.evidence for hit in context.evidence
    ] == candidate.evidence

    assert context.used_evidence_chars == sum(
        len(item.text)
        for item in candidate.evidence
    )


def test_default_retrieval_method(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "resume_screening.services.rag_context_builder."
        "default_hybrid_factory",
        spy.factory,
    )

    builder = RAGContextBuilder(candidate)

    context = builder.build_requirement_context(
        "job-001",
        requirement,
    )

    assert context.retrieval_method == "hybrid_rrf"
    assert spy.factory_calls == 1


def test_retrieval_index_is_reused(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    builder = make_builder(candidate, spy)

    second_requirement = requirement.model_copy(
        update={
            "requirement_id": "req-002",
            "description": "Machine learning.",
        }
    )

    builder.build_requirement_context(
        "job-001",
        requirement,
    )

    builder.build_requirement_context(
        "job-001",
        second_requirement,
    )

    assert spy.factory_calls == 1

    assert spy.query_calls == [
        ("req-001", 5),
        ("req-002", 5),
    ]


def test_configurable_retrieval_depth(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    builder = make_builder(
        candidate,
        spy,
        retrieval_depth=2,
    )

    context = builder.build_requirement_context(
        "job-001",
        requirement,
    )

    assert spy.query_calls == [("req-001", 2)]
    assert context.retrieved_count == 2


def test_empty_candidate_does_not_build_index(
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-002",
        evidence=[],
    )

    builder = make_builder(candidate, spy)

    context = builder.build_requirement_context(
        "job-001",
        requirement,
    )

    assert spy.factory_calls == 0
    assert spy.query_calls == []

    assert context.evidence == []
    assert context.status == "no_retrieved_evidence"
    assert context.used_evidence_chars == 0


def test_retriever_can_return_no_hits(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    spy.fixed_result = make_result(requirement, [])

    builder = make_builder(candidate, spy)

    context = builder.build_requirement_context(
        "job-001",
        requirement,
    )

    assert spy.factory_calls == 1
    assert len(spy.query_calls) == 1
    assert context.status == "no_retrieved_evidence"


def test_context_budget_is_applied(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    budget = len(candidate.evidence[0].text)

    builder = make_builder(
        candidate,
        spy,
        max_evidence_chars=budget,
    )

    context = builder.build_requirement_context(
        "job-001",
        requirement,
    )

    assert len(context.evidence) == 1
    assert context.budget_omitted_count == 2
    assert context.used_evidence_chars == budget


def test_all_evidence_excluded_by_budget(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    builder = make_builder(
        candidate,
        spy,
        max_evidence_chars=1,
    )

    context = builder.build_requirement_context(
        "job-001",
        requirement,
    )

    assert context.retrieved_count == 3
    assert context.budget_omitted_count == 3
    assert context.evidence == []

    assert (
        context.status
        == "no_evidence_within_budget"
    )


def test_context_deduplicates_passages(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    duplicate = candidate.evidence[0].model_copy(
        update={"evidence_id": "ev-004"}
    )

    candidate.evidence.append(duplicate)

    builder = make_builder(candidate, spy)

    context = builder.build_requirement_context(
        "job-001",
        requirement,
    )

    assert context.retrieved_count == 4
    assert context.duplicate_count == 1

    assert [
        hit.evidence.evidence_id
        for hit in context.evidence
    ] == ["ev-001", "ev-002", "ev-003"]


def test_unknown_evidence_id_is_rejected(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    foreign_evidence = CandidateEvidence(
        evidence_id="foreign-001",
        section="experience",
        text="Evidence from another candidate.",
    )

    spy.fixed_result = make_result(
        requirement,
        [foreign_evidence],
    )

    builder = make_builder(candidate, spy)

    with pytest.raises(
        ValueError,
        match="Retrieved evidence does not belong to candidate",
    ):
        builder.build_requirement_context(
            "job-001",
            requirement,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("text", "Modified evidence."),
        ("section", "education"),
        ("page", 99),
    ],
)
def test_modified_source_evidence_is_rejected(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
    field: str,
    value: str | int,
) -> None:
    modified = candidate.evidence[0].model_copy(
        update={field: value}
    )

    spy.fixed_result = make_result(
        requirement,
        [modified],
    )

    builder = make_builder(candidate, spy)

    with pytest.raises(
        ValueError,
        match="Retrieved evidence differs from source evidence",
    ):
        builder.build_requirement_context(
            "job-001",
            requirement,
        )


def test_source_validation_precedes_budgeting(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    foreign_evidence = CandidateEvidence(
        evidence_id="foreign-001",
        section="experience",
        text="This passage exceeds the context budget.",
    )

    spy.fixed_result = make_result(
        requirement,
        [foreign_evidence],
    )

    builder = make_builder(
        candidate,
        spy,
        max_evidence_chars=1,
    )

    with pytest.raises(
        ValueError,
        match="Retrieved evidence does not belong to candidate",
    ):
        builder.build_requirement_context(
            "job-001",
            requirement,
        )


def test_retrieval_requirement_id_mismatch(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    result = make_result(
        requirement,
        candidate.evidence,
    )

    spy.fixed_result = result.model_copy(
        update={"requirement_id": "wrong-req"}
    )

    builder = make_builder(candidate, spy)

    with pytest.raises(
        ValueError,
        match="Retrieval requirement ID mismatch",
    ):
        builder.build_requirement_context(
            "job-001",
            requirement,
        )


def test_retrieval_query_mismatch(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    result = make_result(
        requirement,
        candidate.evidence,
    )

    spy.fixed_result = result.model_copy(
        update={"query_text": "Unrelated requirement."}
    )

    builder = make_builder(candidate, spy)

    with pytest.raises(
        ValueError,
        match="Retrieval query text mismatch",
    ):
        builder.build_requirement_context(
            "job-001",
            requirement,
        )


def test_retriever_exceeds_requested_depth(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    spy.fixed_result = make_result(
        requirement,
        candidate.evidence,
    )

    builder = make_builder(
        candidate,
        spy,
        retrieval_depth=2,
    )

    with pytest.raises(
        ValueError,
        match="Retriever exceeded requested depth",
    ):
        builder.build_requirement_context(
            "job-001",
            requirement,
        )


def test_duplicate_candidate_evidence_ids(
    candidate: CandidateProfile,
    spy: RetrieverSpy,
) -> None:
    candidate.evidence.append(
        candidate.evidence[0]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate candidate evidence IDs",
    ):
        make_builder(candidate, spy)


@pytest.mark.parametrize(
    "field",
    ["evidence_id", "text"],
)
def test_blank_candidate_evidence_fields(
    candidate: CandidateProfile,
    spy: RetrieverSpy,
    field: str,
) -> None:
    candidate.evidence[0] = (
        candidate.evidence[0].model_copy(
            update={field: "   "}
        )
    )

    with pytest.raises(
        ValueError,
        match="must not be blank",
    ):
        make_builder(candidate, spy)


@pytest.mark.parametrize(
    "depth",
    [0, -1],
)
def test_invalid_retrieval_depth(
    candidate: CandidateProfile,
    spy: RetrieverSpy,
    depth: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="Retrieval depth must be positive",
    ):
        make_builder(
            candidate,
            spy,
            retrieval_depth=depth,
        )


@pytest.mark.parametrize(
    "budget",
    [0, -1],
)
def test_invalid_context_budget(
    candidate: CandidateProfile,
    spy: RetrieverSpy,
    budget: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="Evidence context budget must be positive",
    ):
        make_builder(
            candidate,
            spy,
            max_evidence_chars=budget,
        )


@pytest.mark.parametrize(
    "method",
    [None, "", "   "],
)
def test_custom_retriever_requires_method_name(
    candidate: CandidateProfile,
    spy: RetrieverSpy,
    method: str | None,
) -> None:
    with pytest.raises(
        ValueError,
        match="Custom retriever requires a retrieval method name",
    ):
        RAGContextBuilder(
            candidate,
            retriever_factory=spy.factory,
            retrieval_method=method,
        )


def test_default_retriever_cannot_use_wrong_method(
    candidate: CandidateProfile,
) -> None:
    with pytest.raises(
        ValueError,
        match="Default retriever must be identified as hybrid_rrf",
    ):
        RAGContextBuilder(
            candidate,
            retrieval_method="verified",
        )


def test_blank_job_id(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    builder = make_builder(candidate, spy)

    with pytest.raises(
        ValueError,
        match="Job ID must not be blank",
    ):
        builder.build_requirement_context(
            "   ",
            requirement,
        )

    assert spy.query_calls == []


@pytest.mark.parametrize(
    "field",
    ["requirement_id", "description"],
)
def test_blank_requirement_fields(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
    field: str,
) -> None:
    invalid_requirement = requirement.model_copy(
        update={field: "   "}
    )

    builder = make_builder(candidate, spy)

    with pytest.raises(
        ValueError,
        match="must not be blank",
    ):
        builder.build_requirement_context(
            "job-001",
            invalid_requirement,
        )

    assert spy.query_calls == []


def test_original_candidate_is_copied(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    original_text = candidate.evidence[0].text

    builder = make_builder(candidate, spy)

    candidate.evidence[0].text = "Modified afterwards."

    context = builder.build_requirement_context(
        "job-001",
        requirement,
    )

    assert (
        context.evidence[0].evidence.text
        == original_text
    )


def test_retriever_cannot_modify_source_snapshot(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    builder = make_builder(candidate, spy)

    spy.evidence[0].text = "Modified by retriever."

    with pytest.raises(
        ValueError,
        match="Retrieved evidence differs from source evidence",
    ):
        builder.build_requirement_context(
            "job-001",
            requirement,
        )


def test_returned_context_does_not_modify_retriever(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    builder = make_builder(candidate, spy)

    first = builder.build_requirement_context(
        "job-001",
        requirement,
    )

    first.evidence[0].evidence.text = (
        "Modified output context."
    )

    second = builder.build_requirement_context(
        "job-001",
        requirement,
    )

    assert (
        second.evidence[0].evidence.text
        == candidate.evidence[0].text
    )


def test_candidate_identity_fields_are_not_included(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    candidate.identity.name = "Example Candidate"
    candidate.identity.email = "example@example.com"

    builder = make_builder(candidate, spy)

    context = builder.build_requirement_context(
        "job-001",
        requirement,
    )

    serialized = context.model_dump_json()

    assert "Example Candidate" not in serialized
    assert "example@example.com" not in serialized


def test_build_complete_job_context(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    second = requirement.model_copy(
        update={
            "requirement_id": "req-002",
            "description": "Machine learning.",
        }
    )

    job = JobProfile(
        job_id="job-001",
        title="ML Engineer",
        requirements=[requirement, second],
    )

    builder = make_builder(candidate, spy)

    context = builder.build_job_context(job)

    assert context.candidate_id == candidate.candidate_id
    assert context.job_id == job.job_id
    assert context.job_title == job.title

    assert len(context.requirement_contexts) == 2
    assert spy.factory_calls == 1
    assert len(spy.query_calls) == 2

    assert context.total_evidence_chars == sum(
        item.used_evidence_chars
        for item in context.requirement_contexts
    )


def test_job_requirement_order_is_preserved(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    second = requirement.model_copy(
        update={"requirement_id": "req-002"}
    )

    job = JobProfile(
        job_id="job-001",
        title="ML Engineer",
        requirements=[second, requirement],
    )

    builder = make_builder(candidate, spy)

    context = builder.build_job_context(job)

    assert [
        item.requirement.requirement_id
        for item in context.requirement_contexts
    ] == ["req-002", "req-001"]

    assert spy.query_calls == [
        ("req-002", 5),
        ("req-001", 5),
    ]


def test_job_context_allows_shared_evidence(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    second = requirement.model_copy(
        update={"requirement_id": "req-002"}
    )

    job = JobProfile(
        job_id="job-001",
        title="ML Engineer",
        requirements=[requirement, second],
    )

    builder = make_builder(candidate, spy)

    context = builder.build_job_context(job)

    first_context, second_context = (
        context.requirement_contexts
    )

    assert first_context.evidence == second_context.evidence

    assert len(first_context.evidence) == 3
    assert len(second_context.evidence) == 3

    assert context.total_evidence_chars == (
        2 * first_context.used_evidence_chars
    )


def test_job_context_with_no_requirements(
    candidate: CandidateProfile,
    spy: RetrieverSpy,
) -> None:
    job = JobProfile(
        job_id="job-001",
        title="ML Engineer",
        requirements=[],
    )

    builder = make_builder(candidate, spy)

    context = builder.build_job_context(job)

    assert context.requirement_contexts == []
    assert context.total_evidence_chars == 0
    assert spy.query_calls == []


def test_job_context_with_empty_candidate(
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-002",
        evidence=[],
    )

    second = requirement.model_copy(
        update={"requirement_id": "req-002"}
    )

    job = JobProfile(
        job_id="job-001",
        title="ML Engineer",
        requirements=[requirement, second],
    )

    builder = make_builder(candidate, spy)

    context = builder.build_job_context(job)

    assert len(context.requirement_contexts) == 2

    assert all(
        item.status == "no_retrieved_evidence"
        for item in context.requirement_contexts
    )

    assert context.total_evidence_chars == 0

    assert spy.factory_calls == 0
    assert spy.query_calls == []


def test_duplicate_job_requirements_rejected_before_retrieval(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    job = JobProfile(
        job_id="job-001",
        title="ML Engineer",
        requirements=[requirement, requirement],
    )

    builder = make_builder(candidate, spy)

    with pytest.raises(
        ValueError,
        match="Duplicate job requirement IDs",
    ):
        builder.build_job_context(job)

    assert spy.query_calls == []


@pytest.mark.parametrize(
    "field",
    ["job_id", "title"],
)
def test_invalid_job_fields(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
    field: str,
) -> None:
    job = JobProfile(
        job_id="job-001",
        title="ML Engineer",
        requirements=[requirement],
    )

    invalid_job = job.model_copy(
        update={field: "   "}
    )

    builder = make_builder(candidate, spy)

    with pytest.raises(
        ValueError,
        match="must not be blank",
    ):
        builder.build_job_context(invalid_job)

    assert spy.query_calls == []


@pytest.mark.parametrize(
    "field",
    ["requirement_id", "description"],
)
def test_all_requirements_validated_before_retrieval(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
    field: str,
) -> None:
    second = requirement.model_copy(
        update={"requirement_id": "req-002"}
    )

    invalid_requirement = second.model_copy(
        update={field: "   "}
    )

    job = JobProfile(
        job_id="job-001",
        title="ML Engineer",
        requirements=[
            requirement,
            invalid_requirement,
        ],
    )

    builder = make_builder(candidate, spy)

    with pytest.raises(
        ValueError,
        match="must not be blank",
    ):
        builder.build_job_context(job)

    assert spy.query_calls == []


def test_each_requirement_has_independent_budget(
    candidate: CandidateProfile,
    requirement: JobRequirement,
    spy: RetrieverSpy,
) -> None:
    second = requirement.model_copy(
        update={"requirement_id": "req-002"}
    )

    job = JobProfile(
        job_id="job-001",
        title="ML Engineer",
        requirements=[requirement, second],
    )

    budget = len(candidate.evidence[0].text)

    builder = make_builder(
        candidate,
        spy,
        max_evidence_chars=budget,
    )

    context = builder.build_job_context(job)

    for item in context.requirement_contexts:
        assert item.used_evidence_chars <= budget
        assert len(item.evidence) == 1

    assert context.total_evidence_chars == 2 * budget
