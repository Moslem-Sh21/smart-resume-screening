import pytest

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.retrieval import RetrievalHit
from resume_screening.services.rag_evidence_selection import (
    deduplicate_retrieval_hits,
    select_context_evidence,
)


def make_hit(
    evidence_id: str = "ev-001",
    text: str = "Python development",
    rank: int = 1,
    score: float = 0.5,
    page: int | None = 1,
) -> RetrievalHit:
    return RetrievalHit(
        evidence=CandidateEvidence(
            evidence_id=evidence_id,
            section="experience",
            text=text,
            page=page,
        ),
        score=score,
        rank=rank,
    )


def test_empty_retrieval() -> None:
    result = select_context_evidence([], 100)

    assert result.evidence == ()
    assert result.retrieved_count == 0
    assert result.duplicate_count == 0
    assert result.budget_omitted_count == 0
    assert result.used_evidence_chars == 0


def test_duplicate_evidence_id() -> None:
    first = make_hit(rank=1)
    second = make_hit(rank=2)

    result = deduplicate_retrieval_hits(
        [first, second]
    )

    assert result == (first,)


def test_duplicate_text_with_different_ids() -> None:
    first = make_hit("ev-001", rank=1)
    second = make_hit("ev-002", rank=2)

    result = deduplicate_retrieval_hits(
        [first, second]
    )

    assert result == (first,)


def test_surrounding_whitespace_is_ignored() -> None:
    first = make_hit(
        "ev-001",
        text="  Python development  ",
        rank=1,
    )

    second = make_hit(
        "ev-002",
        text="Python development",
        rank=2,
    )

    result = deduplicate_retrieval_hits(
        [first, second]
    )

    assert result == (first,)

    assert result[0].evidence.text == (
        "  Python development  "
    )


@pytest.mark.parametrize(
    "second_text",
    [
        "python development",
        "Python development.",
        "Python  development",
        "Python development and deployment",
    ],
)
def test_nonidentical_text_is_preserved(
    second_text: str,
) -> None:
    first = make_hit(
        "ev-001",
        text="Python development",
        rank=1,
    )

    second = make_hit(
        "ev-002",
        text=second_text,
        rank=2,
    )

    result = deduplicate_retrieval_hits(
        [first, second]
    )

    assert result == (first, second)


def test_conflicting_evidence_text() -> None:
    hits = [
        make_hit(
            "ev-001",
            text="Python development",
            rank=1,
        ),
        make_hit(
            "ev-001",
            text="Docker deployment",
            rank=2,
        ),
    ]

    with pytest.raises(
        ValueError,
        match="Conflicting evidence",
    ):
        deduplicate_retrieval_hits(hits)


def test_conflicting_evidence_metadata() -> None:
    hits = [
        make_hit("ev-001", rank=1, page=1),
        make_hit("ev-001", rank=2, page=2),
    ]

    with pytest.raises(
        ValueError,
        match="Conflicting evidence",
    ):
        deduplicate_retrieval_hits(hits)


def test_conflict_in_previously_removed_duplicate() -> None:
    hits = [
        make_hit(
            "ev-001",
            text="Python development",
            rank=1,
        ),
        make_hit(
            "ev-002",
            text="Python development",
            rank=2,
        ),
        make_hit(
            "ev-002",
            text="Docker deployment",
            rank=3,
        ),
    ]

    with pytest.raises(
        ValueError,
        match="Conflicting evidence",
    ):
        deduplicate_retrieval_hits(hits)


@pytest.mark.parametrize(
    "ranks",
    [
        (1, 3),
        (2, 1),
        (1, 1),
        (2, 3),
    ],
)
def test_invalid_input_ranks(
    ranks: tuple[int, int],
) -> None:
    hits = [
        make_hit("ev-001", rank=ranks[0]),
        make_hit("ev-002", rank=ranks[1]),
    ]

    with pytest.raises(
        ValueError,
        match="Input retrieval ranks must be contiguous",
    ):
        deduplicate_retrieval_hits(hits)


def test_non_finite_retrieval_score() -> None:
    hit = make_hit(score=float("inf"))

    with pytest.raises(
        ValueError,
        match="Retrieval score must be finite",
    ):
        deduplicate_retrieval_hits([hit])


def test_blank_evidence_id() -> None:
    hit = make_hit(evidence_id="   ")

    with pytest.raises(
        ValueError,
        match="Evidence ID must not be blank",
    ):
        deduplicate_retrieval_hits([hit])


def test_blank_evidence_text() -> None:
    hit = make_hit(text="   ")

    with pytest.raises(
        ValueError,
        match="Evidence text must not be blank",
    ):
        deduplicate_retrieval_hits([hit])


def test_evidence_metadata_is_preserved() -> None:
    hit = make_hit(
        evidence_id="ev-001",
        text="Built Python applications.",
        rank=1,
        score=0.0327,
        page=3,
    )

    result = select_context_evidence(
        [hit],
        max_evidence_chars=100,
    )

    selected = result.evidence[0]

    assert selected == hit
    assert selected.evidence.evidence_id == "ev-001"
    assert selected.evidence.section == "experience"
    assert selected.evidence.page == 3
    assert selected.score == 0.0327
    assert selected.rank == 1


def test_exact_budget_boundary() -> None:
    hit = make_hit(text="12345")

    result = select_context_evidence(
        [hit],
        max_evidence_chars=5,
    )

    assert result.evidence == (hit,)
    assert result.used_evidence_chars == 5
    assert result.budget_omitted_count == 0


def test_passage_exceeds_budget() -> None:
    hit = make_hit(text="123456")

    result = select_context_evidence(
        [hit],
        max_evidence_chars=5,
    )

    assert result.evidence == ()
    assert result.budget_omitted_count == 1
    assert result.used_evidence_chars == 0


def test_skip_oversized_passage_and_continue() -> None:
    first = make_hit(
        "ev-001",
        text="AAAA",
        rank=1,
    )

    second = make_hit(
        "ev-002",
        text="BBBBBBBBBB",
        rank=2,
    )

    third = make_hit(
        "ev-003",
        text="CCC",
        rank=3,
    )

    result = select_context_evidence(
        [first, second, third],
        max_evidence_chars=7,
    )

    assert result.evidence == (first, third)

    assert [
        hit.rank for hit in result.evidence
    ] == [1, 3]

    assert result.used_evidence_chars == 7
    assert result.budget_omitted_count == 1


def test_combined_deduplication_and_budgeting() -> None:
    hits = [
        make_hit("ev-001", "AAAA", rank=1),
        make_hit("ev-002", "AAAA", rank=2),
        make_hit("ev-003", "BBBBBBBBBB", rank=3),
        make_hit("ev-004", "CCC", rank=4),
    ]

    result = select_context_evidence(
        hits,
        max_evidence_chars=7,
    )

    assert result.retrieved_count == 4
    assert len(result.evidence) == 2
    assert result.duplicate_count == 1
    assert result.budget_omitted_count == 1
    assert result.used_evidence_chars == 7

    assert result.retrieved_count == (
        len(result.evidence)
        + result.duplicate_count
        + result.budget_omitted_count
    )


def test_deduplication_precedes_budgeting() -> None:
    hits = [
        make_hit("ev-001", "  ABC  ", rank=1),
        make_hit("ev-002", "ABC", rank=2),
    ]

    result = select_context_evidence(
        hits,
        max_evidence_chars=3,
    )

    # The highest-ranked version is the representative
    # of the duplicate group, even if it is too long.
    assert result.evidence == ()
    assert result.duplicate_count == 1
    assert result.budget_omitted_count == 1


def test_original_text_is_not_truncated() -> None:
    hit = make_hit(
        text="Developed Python applications."
    )

    result = select_context_evidence(
        [hit],
        max_evidence_chars=10,
    )

    assert result.evidence == ()

    assert hit.evidence.text == (
        "Developed Python applications."
    )


@pytest.mark.parametrize(
    "budget",
    [0, -1, -100],
)
def test_invalid_context_budget(
    budget: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="Evidence context budget must be positive",
    ):
        select_context_evidence(
            [make_hit()],
            max_evidence_chars=budget,
        )


def test_selection_is_deterministic() -> None:
    hits = [
        make_hit("ev-001", "Python", rank=1),
        make_hit("ev-002", "Python", rank=2),
        make_hit("ev-003", "Docker", rank=3),
    ]

    first = select_context_evidence(hits, 100)
    second = select_context_evidence(hits, 100)

    assert first == second


def test_input_is_not_modified() -> None:
    hits = [
        make_hit("ev-001", "Python", rank=1),
        make_hit("ev-002", "Python", rank=2),
        make_hit("ev-003", "Docker", rank=3),
    ]

    original = [
        hit.model_dump()
        for hit in hits
    ]

    select_context_evidence(hits, 100)

    assert [
        hit.model_dump()
        for hit in hits
    ] == original
