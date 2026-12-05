from resume_screening.benchmarks.bm25_vacancy_ranker import (
    BM25VacancyRanker,
)
from resume_screening.benchmarks.ranking_benchmark import (
    run_benchmark,
)


def main() -> None:
    run_benchmark(
        ranker_factory=BM25VacancyRanker,
        model_name="BM25",
    )


if __name__ == "__main__":
    main()
