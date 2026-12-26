import hashlib
import re

from resume_screening.schemas.evidence import CandidateEvidence

PARAGRAPH_PATTERN = re.compile(r"\n\s*\n")

SENTENCE_BOUNDARY_PATTERN = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9])"
)


def split_into_paragraphs(text: str) -> list[str]:
    normalized = text.replace(
        "\r\n", "\n"
    ).replace("\r", "\n")

    paragraphs = PARAGRAPH_PATTERN.split(
        normalized.strip()
    )

    return [
        " ".join(paragraph.split())
        for paragraph in paragraphs
        if paragraph.strip()
    ]


def split_long_paragraph(
    paragraph: str,
    max_words: int,
) -> list[str]:
    if max_words < 1:
        raise ValueError(
            "max_words must be at least 1."
        )

    if len(paragraph.split()) <= max_words:
        return [paragraph] if paragraph.strip() else []

    sentences = SENTENCE_BOUNDARY_PATTERN.split(
        paragraph
    )

    passages: list[str] = []
    current_sentences: list[str] = []
    current_word_count = 0

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        sentence_word_count = len(
            sentence.split()
        )

        if (
            current_sentences
            and current_word_count + sentence_word_count
            > max_words
        ):
            passages.append(
                " ".join(current_sentences)
            )

            current_sentences = []
            current_word_count = 0

        current_sentences.append(sentence)
        current_word_count += sentence_word_count

    if current_sentences:
        passages.append(
            " ".join(current_sentences)
        )

    return passages


def build_evidence_id(
    candidate_id: str,
    index: int,
    text: str,
) -> str:
    identity = (
        f"{candidate_id}\0{index}\0{text}"
    )

    digest = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()[:12]

    return (
        f"{candidate_id}-ev-{index:03d}-{digest}"
    )


def chunk_candidate_evidence(
    candidate_id: str,
    text: str,
    max_words: int = 60,
    *,
    section: str = "unstructured",
    start_index: int = 1,
) -> list[CandidateEvidence]:
    if not candidate_id.strip():
        raise ValueError(
            "candidate_id must not be empty."
        )

    if max_words < 1:
        raise ValueError(
            "max_words must be at least 1."
        )

    if not section.strip():
        raise ValueError("section must not be empty.")

    if start_index < 1:
        raise ValueError("start_index must be positive.")

    paragraphs = split_into_paragraphs(text)

    passages: list[str] = []

    for paragraph in paragraphs:
        passages.extend(
            split_long_paragraph(
                paragraph,
                max_words=max_words,
            )
        )

    return [
        CandidateEvidence(
            evidence_id=build_evidence_id(
                candidate_id,
                index,
                passage,
            ),
            section=section,
            text=passage,
        )
        for index, passage in enumerate(
            passages,
            start=start_index,
        )
    ]
