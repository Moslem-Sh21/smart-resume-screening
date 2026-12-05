import numpy as np

from resume_screening.benchmarks.vanetik_kogan import BenchmarkVacancy
from resume_screening.services.dense_retriever import EmbeddingFunction
from resume_screening.services.embedding_service import embed_texts


class DenseVacancyRanker:
    def __init__(
        self,
        vacancies: list[BenchmarkVacancy],
        embedder: EmbeddingFunction = embed_texts,
    ) -> None:
        if not vacancies:
            raise ValueError(
                "At least one vacancy is required."
            )

        self._vacancies = list(vacancies)
        self._embedder = embedder

        self._embeddings = self._embedder(
            [
                vacancy.description
                for vacancy in self._vacancies
            ]
        )

    def rank(
        self,
        cv_text: str,
    ) -> list[tuple[int, float]]:
        if not cv_text.strip():
            raise ValueError(
                "CV text must not be empty."
            )

        query_embedding = self._embedder(
            [cv_text]
        )[0]

        similarities = np.clip(
            self._embeddings @ query_embedding,
            -1.0,
            1.0,
        )

        results = [
            (
                vacancy.vacancy_number,
                float(score),
            )
            for vacancy, score in zip(
                self._vacancies,
                similarities,
                strict=True,
            )
        ]

        return sorted(
            results,
            key=lambda item: (-item[1], item[0]),
        )
