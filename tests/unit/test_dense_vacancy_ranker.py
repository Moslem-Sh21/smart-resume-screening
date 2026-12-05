import numpy as np
import pytest
from numpy.typing import NDArray

from resume_screening.benchmarks.dense_vacancy_ranker import (
    DenseVacancyRanker,
)
from resume_screening.benchmarks.vanetik_kogan import (
    BenchmarkVacancy,
)


def fake_embedder(
    texts: list[str],
) -> NDArray[np.float32]:
    vectors = {
        "Machine learning": [1.0, 0.0],
        "Predictive modeling": [0.8, 0.6],
        "Accounting": [-1.0, 0.0],
        "ML experience": [1.0, 0.0],
    }

    return np.asarray(
        [vectors[text] for text in texts],
        dtype=np.float32,
    )


@pytest.fixture
def vacancies() -> list[BenchmarkVacancy]:
    return [
        BenchmarkVacancy(
            vacancy_number=1,
            source_id=101,
            title="Accountant",
            description="Accounting",
            uid="job-1",
        ),
        BenchmarkVacancy(
            vacancy_number=2,
            source_id=102,
            title="Data Scientist",
            description="Predictive modeling",
            uid="job-2",
        ),
        BenchmarkVacancy(
            vacancy_number=3,
            source_id=103,
            title="ML Engineer",
            description="Machine learning",
            uid="job-3",
        ),
    ]


def test_vacancy_ranking(
    vacancies: list[BenchmarkVacancy],
) -> None:
    ranker = DenseVacancyRanker(
        vacancies,
        embedder=fake_embedder,
    )

    results = ranker.rank("ML experience")

    assert [
        vacancy_id for vacancy_id, _ in results
    ] == [3, 2, 1]


def test_raw_cosine_scores(
    vacancies: list[BenchmarkVacancy],
) -> None:
    ranker = DenseVacancyRanker(
        vacancies,
        embedder=fake_embedder,
    )

    results = ranker.rank("ML experience")

    assert [
        score for _, score in results
    ] == pytest.approx([1.0, 0.8, -1.0])


def test_empty_vacancies() -> None:
    with pytest.raises(ValueError):
        DenseVacancyRanker(
            [],
            embedder=fake_embedder,
        )


def test_empty_cv(
    vacancies: list[BenchmarkVacancy],
) -> None:
    ranker = DenseVacancyRanker(
        vacancies,
        embedder=fake_embedder,
    )

    with pytest.raises(ValueError):
        ranker.rank("")
