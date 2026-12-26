from dataclasses import dataclass
from math import isfinite

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.retrieval import RetrievalHit


@dataclass(frozen=True)
class EvidenceSelection:
    """Selected evidence and context-construction statistics."""

    evidence: tuple[RetrievalHit, ...]

    retrieved_count: int
    duplicate_count: int
    budget_omitted_count: int

    max_evidence_chars: int

    @property
    def used_evidence_chars(self) -> int:
        return sum(
            len(hit.evidence.text)
            for hit in self.evidence
        )


def deduplicate_retrieval_hits(
    hits: list[RetrievalHit],
) -> tuple[RetrievalHit, ...]:
    """Remove duplicate passages without changing retrieval order."""

    evidence_by_id: dict[str, CandidateEvidence] = {}
    seen_texts: set[str] = set()

    unique_hits: list[RetrievalHit] = []

    for expected_rank, hit in enumerate(hits, start=1):
        if hit.rank != expected_rank:
            raise ValueError(
                "Input retrieval ranks must be contiguous and ordered."
            )

        if not isfinite(hit.score):
            raise ValueError(
                "Retrieval score must be finite."
            )

        evidence = hit.evidence

        if not evidence.evidence_id.strip():
            raise ValueError(
                "Evidence ID must not be blank."
            )

        # Only used for duplicate detection.
        # The original evidence text is preserved.
        normalized_text = evidence.text.strip()

        if not normalized_text:
            raise ValueError(
                "Evidence text must not be blank."
            )

        previous = evidence_by_id.get(
            evidence.evidence_id
        )

        if previous is not None:
            if previous != evidence:
                raise ValueError(
                    "Conflicting evidence for the same evidence ID."
                )

            continue

        evidence_by_id[evidence.evidence_id] = evidence

        if normalized_text in seen_texts:
            continue

        seen_texts.add(normalized_text)
        unique_hits.append(hit)

    return tuple(unique_hits)


def select_context_evidence(
    hits: list[RetrievalHit],
    max_evidence_chars: int,
) -> EvidenceSelection:
    """Select unique whole passages within a character budget."""

    if max_evidence_chars < 1:
        raise ValueError(
            "Evidence context budget must be positive."
        )

    unique_hits = deduplicate_retrieval_hits(hits)

    duplicate_count = (
        len(hits) - len(unique_hits)
    )

    selected: list[RetrievalHit] = []

    used_chars = 0
    budget_omitted_count = 0

    for hit in unique_hits:
        passage_length = len(
            hit.evidence.text
        )

        if (
            used_chars + passage_length
            > max_evidence_chars
        ):
            budget_omitted_count += 1
            continue

        selected.append(hit)
        used_chars += passage_length

    return EvidenceSelection(
        evidence=tuple(selected),
        retrieved_count=len(hits),
        duplicate_count=duplicate_count,
        budget_omitted_count=budget_omitted_count,
        max_evidence_chars=max_evidence_chars,
    )
