import pytest

from resume_screening.benchmarks.bm25_vacancy_ranker import (
    BM25VacancyRanker,
)
from resume_screening.benchmarks.vanetik_kogan import (
    BenchmarkVacancy,
)


@pytest.fixture
def vacancies() -> list[BenchmarkVacancy]:
    return [
        BenchmarkVacancy(
            vacancy_number=1,
            source_id=101,
            title="ML Engineer",
            description="Python machine learning PyTorch",
            uid="job-1",
        ),
        BenchmarkVacancy(
            vacancy_number=2,
            source_id=102,
            title="Accountant",
            description="Accounting taxation financial reporting",
            uid="job-2",
        ),
        BenchmarkVacancy(
            vacancy_number=3,
            source_id=103,
            title="Designer",
            description="Graphic design Photoshop illustration",
            uid="job-3",
        ),
    ]


def test_relevant_vacancy_ranked_first(
    vacancies: list[BenchmarkVacancy],
) -> None:
    ranker = BM25VacancyRanker(vacancies)

    results = ranker.rank(
        "Python PyTorch machine learning"
    )

    assert results[0][0] == 1
    assert results[0][1] > 0


def test_all_vacancies_are_returned(
    vacancies: list[BenchmarkVacancy],
) -> None:
    ranker = BM25VacancyRanker(vacancies)

    results = ranker.rank("Python")

    assert len(results) == len(vacancies)
    assert {item[0] for item in results} == {1, 2, 3}


def test_scores_are_descending(
    vacancies: list[BenchmarkVacancy],
) -> None:
    ranker = BM25VacancyRanker(vacancies)

    results = ranker.rank("Python machine learning")

    scores = [score for _, score in results]

    assert scores == sorted(scores, reverse=True)


def test_deterministic_tie_breaking(
    vacancies: list[BenchmarkVacancy],
) -> None:
    ranker = BM25VacancyRanker(vacancies)

    results = ranker.rank("astronomy")

    assert [item[0] for item in results] == [1, 2, 3]
    assert all(score == 0 for _, score in results)


def test_empty_vacancies() -> None:
    with pytest.raises(ValueError):
        BM25VacancyRanker([])


def test_empty_cv(
    vacancies: list[BenchmarkVacancy],
) -> None:
    ranker = BM25VacancyRanker(vacancies)

    with pytest.raises(ValueError):
        ranker.rank("")
