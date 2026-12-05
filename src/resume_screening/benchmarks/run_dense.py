from resume_screening.benchmarks.dense_vacancy_ranker import (
    DenseVacancyRanker,
)
from resume_screening.benchmarks.ranking_benchmark import (
    run_benchmark,
)


def main() -> None:
    run_benchmark(
        ranker_factory=DenseVacancyRanker,
        model_name="BGE-M3",
    )


if __name__ == "__main__":
    main()
