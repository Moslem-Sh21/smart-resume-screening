import numpy as np
import pytest
from numpy.typing import NDArray

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.retrieval import (
    RequirementRetrievalResult,
    RetrievalHit,
)
from resume_screening.services.evidence_verifier import (
    ScoredRetrievalResult,
    filter_verified_evidence,
    score_retrieved_evidence,
)


def make_result() -> RequirementRetrievalResult:
    passages = [
        "Managed financial records.",
        "Developed Python applications.",
        "Built Python APIs using FastAPI.",
        "Never used Python.",
    ]

    return RequirementRetrievalResult(
        requirement_id="req-001",
        query_text="Python development experience.",
        hits=[
            RetrievalHit(
                evidence=CandidateEvidence(
                    evidence_id=f"ev-{rank:03d}",
                    section="experience",
                    text=text,
                ),
                score=1.0 / rank,
                rank=rank,
            )
            for rank, text in enumerate(passages, start=1)
        ],
    )


def fake_scores(
    pairs: list[tuple[str, str]],
) -> NDArray[np.float32]:
    assert len(pairs) == 4

    return np.array(
        [
            [0.125, 0.750, 0.125],
            [0.500, 0.375, 0.125],
            [0.875, 0.125, 0.000],
            [0.000, 0.000, 1.000],
        ],
        dtype=np.float32,
    )


def make_scored_result() -> ScoredRetrievalResult:
    return score_retrieved_evidence(
        make_result(),
        "The candidate has Python development experience.",
        scorer=fake_scores,
    )


def test_score_retrieved_evidence() -> None:
    result = make_result()

    scored = score_retrieved_evidence(
        result,
        "The candidate has Python development experience.",
        scorer=fake_scores,
    )

    assert scored.requirement_id == result.requirement_id
    assert scored.query_text == result.query_text

    assert len(scored.scores) == 4

    assert scored.scores[0].entailment == 0.125
    assert scored.scores[1].entailment == 0.500
    assert scored.scores[2].entailment == 0.875
    assert scored.scores[3].contradiction == 1.0

    for item, hit in zip(
        scored.scores,
        result.hits,
        strict=True,
    ):
        assert item.hit == hit


def test_zero_threshold_preserves_results() -> None:
    result = make_result()

    filtered = filter_verified_evidence(
        make_scored_result(),
        entailment_threshold=0.0,
        top_k=4,
    )

    assert filtered == result


def test_threshold_is_inclusive() -> None:
    filtered = filter_verified_evidence(
        make_scored_result(),
        entailment_threshold=0.5,
    )

    assert [
        hit.evidence.evidence_id
        for hit in filtered.hits
    ] == ["ev-002", "ev-003"]


def test_preserve_original_order_and_scores() -> None:
    original = make_result()

    filtered = filter_verified_evidence(
        make_scored_result(),
        entailment_threshold=0.5,
    )

    assert [hit.rank for hit in filtered.hits] == [1, 2]

    assert filtered.hits[0].evidence == original.hits[1].evidence
    assert filtered.hits[1].evidence == original.hits[2].evidence

    assert filtered.hits[0].score == original.hits[1].score
    assert filtered.hits[1].score == original.hits[2].score


def test_top_k_applied_after_filtering() -> None:
    filtered = filter_verified_evidence(
        make_scored_result(),
        entailment_threshold=0.5,
        top_k=1,
    )

    assert len(filtered.hits) == 1
    assert filtered.hits[0].evidence.evidence_id == "ev-002"
    assert filtered.hits[0].rank == 1


def test_all_evidence_rejected() -> None:
    filtered = filter_verified_evidence(
        make_scored_result(),
        entailment_threshold=1.0,
    )

    assert filtered.hits == []
    assert filtered.requirement_id == "req-001"
    assert filtered.query_text == "Python development experience."


def test_exact_one_threshold() -> None:
    def perfect_scores(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        assert len(pairs) == 4

        output = fake_scores(pairs)
        output[2] = [1.0, 0.0, 0.0]

        return output

    scored = score_retrieved_evidence(
        make_result(),
        "Python development experience.",
        scorer=perfect_scores,
    )

    filtered = filter_verified_evidence(
        scored,
        entailment_threshold=1.0,
    )

    assert len(filtered.hits) == 1
    assert filtered.hits[0].evidence.evidence_id == "ev-003"


def test_reuse_scores_across_thresholds() -> None:
    calls: list[int] = []

    def scorer(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        calls.append(len(pairs))
        return fake_scores(pairs)

    scored = score_retrieved_evidence(
        make_result(),
        "Python development experience.",
        scorer=scorer,
    )

    counts = [
        len(
            filter_verified_evidence(
                scored,
                entailment_threshold=threshold,
            ).hits
        )
        for threshold in [0.0, 0.5, 0.9]
    ]

    assert counts == [4, 2, 0]
    assert calls == [4]


def test_empty_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = RequirementRetrievalResult(
        requirement_id="req-001",
        query_text="Python development experience.",
        hits=[],
    )

    def unexpected_scorer(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        pytest.fail("Scorer should not be called.")

    monkeypatch.setattr(
        "resume_screening.services.nli_service.score_nli_pairs",
        unexpected_scorer,
    )

    scored = score_retrieved_evidence(
        result,
        "Python development experience.",
        scorer=unexpected_scorer,
    )

    assert scored.scores == ()

    filtered = filter_verified_evidence(
        scored,
        entailment_threshold=0.5,
    )

    assert filtered == result


def test_premise_formatter_preserves_original_evidence() -> None:
    result = make_result()
    original = result.model_copy(deep=True)

    captured_pairs: list[tuple[str, str]] = []

    def formatter(evidence: CandidateEvidence) -> str:
        return "Resume excerpt: " + evidence.text

    def scorer(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        captured_pairs.extend(pairs)
        return fake_scores(pairs)

    hypothesis = "The candidate has Python development experience."

    scored = score_retrieved_evidence(
        result,
        hypothesis,
        scorer=scorer,
        premise_formatter=formatter,
    )

    assert captured_pairs == [
        ("Resume excerpt: " + hit.evidence.text, hypothesis)
        for hit in original.hits
    ]

    filtered = filter_verified_evidence(
        scored,
        entailment_threshold=0.5,
    )

    assert filtered.hits[0].evidence == original.hits[1].evidence
    assert filtered.hits[1].evidence == original.hits[2].evidence

    assert result == original


@pytest.mark.parametrize("hypothesis", ["", "   "])
def test_blank_hypothesis(hypothesis: str) -> None:
    with pytest.raises(ValueError, match="Hypothesis must not be empty"):
        score_retrieved_evidence(
            make_result(),
            hypothesis,
            scorer=fake_scores,
        )


def test_blank_formatted_premise() -> None:
    with pytest.raises(ValueError, match="Premise must not be empty"):
        score_retrieved_evidence(
            make_result(),
            "Python experience",
            scorer=fake_scores,
            premise_formatter=lambda evidence: " ",
        )


def test_duplicate_evidence_ids() -> None:
    result = make_result()

    result.hits[1] = result.hits[0].model_copy(
        update={"rank": 2}
    )

    with pytest.raises(ValueError, match="Duplicate evidence IDs"):
        score_retrieved_evidence(
            result,
            "Python experience",
            scorer=fake_scores,
        )


def test_invalid_retrieval_ranks() -> None:
    result = make_result()

    result.hits[0] = result.hits[0].model_copy(
        update={"rank": 3}
    )

    with pytest.raises(ValueError, match="Invalid retrieval ranks"):
        score_retrieved_evidence(
            result,
            "Python experience",
            scorer=fake_scores,
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, np.nan, np.inf, -np.inf],
)
def test_invalid_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="between zero and one"):
        filter_verified_evidence(
            make_scored_result(),
            entailment_threshold=threshold,
        )


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k must be at least 1"):
        filter_verified_evidence(
            make_scored_result(),
            entailment_threshold=0.5,
            top_k=top_k,
        )


def test_invalid_score_shape() -> None:
    def scorer(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        return np.zeros((len(pairs), 2), dtype=np.float32)

    with pytest.raises(ValueError, match="Invalid NLI output shape"):
        score_retrieved_evidence(
            make_result(),
            "Python experience",
            scorer=scorer,
        )


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ([np.nan, 0.5, 0.5], "non-finite"),
        ([np.inf, 0.5, 0.5], "non-finite"),
        ([-0.1, 0.5, 0.6], "between zero and one"),
        ([1.1, 0.0, 0.0], "between zero and one"),
        ([0.2, 0.2, 0.2], "sum to one"),
    ],
)
def test_invalid_scores(
    row: list[float],
    message: str,
) -> None:
    def scorer(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        outputs = fake_scores(pairs)
        outputs[0] = row

        return outputs

    with pytest.raises(ValueError, match=message):
        score_retrieved_evidence(
            make_result(),
            "Python experience",
            scorer=scorer,
        )
