from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobRequirement


def raw_requirement_hypothesis(
    requirement: JobRequirement,
) -> str:
    """Preserve the original requirement description."""
    description = requirement.description.strip()

    if not description:
        raise ValueError("Requirement description must not be empty.")

    return description


def contextualized_requirement_hypothesis(
    requirement: JobRequirement,
) -> str:
    """Add candidate context without rewriting the requirement."""
    description = raw_requirement_hypothesis(requirement)

    return f"The candidate meets this requirement: {description}"


def contextualized_evidence_premise(
    evidence: CandidateEvidence,
) -> str:
    """Add resume context without modifying the evidence."""
    if not evidence.text.strip():
        raise ValueError("Evidence text must not be empty.")

    return f"Resume excerpt for the candidate:\n{evidence.text}"
