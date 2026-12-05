import bm25s

from resume_screening.benchmarks.vanetik_kogan import (
    BenchmarkVacancy,
)
from resume_screening.services.retrieval_text import (
    tokenize_retrieval_text,
)


class BM25VacancyRanker:
    def __init__(
        self,
        vacancies: list[BenchmarkVacancy],
    ) -> None:
        if not vacancies:
            raise ValueError(
                "At least one vacancy is required."
            )

        self._vacancies = list(vacancies)

        corpus_tokens = [
            tokenize_retrieval_text(vacancy.description)
            for vacancy in self._vacancies
        ]

        if not all(corpus_tokens):
            raise ValueError(
                "Vacancy descriptions must contain tokens."
            )

        self._retriever = bm25s.BM25(method="lucene")

        self._retriever.index(
            corpus_tokens,
            show_progress=False,
        )

    def rank(
        self,
        cv_text: str,
    ) -> list[tuple[int, float]]:
        query_tokens = tokenize_retrieval_text(cv_text)

        if not query_tokens:
            raise ValueError(
                "CV text must contain tokens."
            )

        document_ids, scores = self._retriever.retrieve(
            [query_tokens],
            k=len(self._vacancies),
            show_progress=False,
        )

        results = [
            (
                self._vacancies[int(document_id)].vacancy_number,
                float(score),
            )
            for document_id, score in zip(
                document_ids[0],
                scores[0],
                strict=True,
            )
        ]

        return sorted(
            results,
            key=lambda item: (-item[1], item[0]),
        )
