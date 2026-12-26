import json

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.rag_context import RequirementRAGContext


def format_requirement_context(
    context: RequirementRAGContext,
) -> str:
    """Serialize requirement evidence into model-facing JSON."""

    payload = {
        "requirement": context.requirement.model_dump(
            mode="json"
        ),
        "evidence_status": context.status,
        "evidence": [
            hit.evidence.model_dump(mode="json")
            for hit in context.evidence
        ],
    }

    return json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )


def resolve_context_citations(
    context: RequirementRAGContext,
    evidence_ids: list[str],
) -> list[CandidateEvidence]:
    """Resolve citations against the selected requirement context."""

    evidence_by_id = {
        hit.evidence.evidence_id: hit.evidence
        for hit in context.evidence
    }

    if len(evidence_by_id) != len(context.evidence):
        raise ValueError(
            "Duplicate evidence IDs in requirement context."
        )

    resolved: list[CandidateEvidence] = []

    seen_ids: set[str] = set()

    for evidence_id in evidence_ids:
        if not evidence_id.strip():
            raise ValueError(
                "Citation evidence ID must not be blank."
            )

        if evidence_id in seen_ids:
            raise ValueError(
                "Duplicate citation evidence ID."
            )

        source = evidence_by_id.get(evidence_id)

        if source is None:
            raise ValueError(
                f"Citation not found in requirement context: "
                f"{evidence_id}"
            )

        seen_ids.add(evidence_id)

        resolved.append(
            source.model_copy(deep=True)
        )

    return resolved
