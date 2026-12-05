from collections import Counter
from collections.abc import Callable
from pathlib import Path
from statistics import mean
from typing import Protocol

from resume_screening.benchmarks.vanetik_kogan import (
    BenchmarkVacancy,
    HumanRanking,
    load_vanetik_kogan_benchmark,
)
from resume_screening.services.ranking_evaluation import (
    spearman_rank_correlation,
)
from resume_screening.services.resume_parser import (
    parse_resume_to_markdown,
)


class VacancyRanker(Protocol):
    def rank(
        self,
        cv_text: str,
    ) -> list[tuple[int, float]]: ...


def report_correlations(
    name: str,
    predictions: dict[int, list[int]],
    rankings: list[HumanRanking],
) -> None:
    correlations: dict[int, list[float]] = {
        1: [],
        2: [],
    }

    for human in rankings:
        correlation = spearman_rank_correlation(
            predictions[human.cv_number],
            human.ranking,
        )

        correlations[human.annotator].append(
            correlation
        )

    print(f"\n{name}")

    for annotator, values in correlations.items():
        print(
            f"Annotator {annotator}: "
            f"{mean(values):+.4f}, "
            f"n={len(values)}"
        )

    overall = mean(
        correlations[1] + correlations[2]
    )

    print(f"Overall: {overall:+.4f}")


def run_benchmark(
    ranker_factory: Callable[
        [list[BenchmarkVacancy]],
        VacancyRanker,
    ],
    model_name: str,
) -> None:
    dataset_dir = Path(
        "data/external/vanetik-kogan-2023"
    )

    benchmark = load_vanetik_kogan_benchmark(
        dataset_dir
    )

    valid_rankings = benchmark.valid_rankings

    human_1 = {
        human.cv_number: human.ranking
        for human in valid_rankings
        if human.annotator == 1
    }

    human_2 = {
        human.cv_number: human.ranking
        for human in valid_rankings
        if human.annotator == 2
    }

    all_cvs = sorted(
        human_1.keys() | human_2.keys()
    )

    common_cvs = sorted(
        human_1.keys() & human_2.keys()
    )

    common_rankings = [
        human
        for human in valid_rankings
        if human.cv_number in common_cvs
    ]

    ranker = ranker_factory(
        benchmark.vacancies
    )

    predictions: dict[int, list[int]] = {}
    tied_cvs: set[int] = set()

    for cv_number in all_cvs:
        cv_path = (
            dataset_dir / "CV" / f"{cv_number}.docx"
        )

        cv_text = parse_resume_to_markdown(
            filename=cv_path.name,
            content=cv_path.read_bytes(),
        )

        results = ranker.rank(cv_text)

        scores = [
            score for _, score in results
        ]

        if len(set(scores)) < len(scores):
            tied_cvs.add(cv_number)

        predictions[cv_number] = [
            vacancy_number
            for vacancy_number, _ in results
        ]

        print(
            f"CV {cv_number:02d}: "
            f"{predictions[cv_number]}"
        )

    fixed_ranking = sorted(
        vacancy.vacancy_number
        for vacancy in benchmark.vacancies
    )

    ranking_counts = Counter(
        tuple(predictions[cv_number])
        for cv_number in common_cvs
    )

    most_frequent = list(
        min(
            ranking_counts,
            key=lambda ranking: (
                -ranking_counts[ranking],
                ranking,
            ),
        )
    )

    fixed_predictions = {
        cv_number: fixed_ranking
        for cv_number in all_cvs
    }

    frequent_predictions = {
        cv_number: most_frequent
        for cv_number in all_cvs
    }

    human_agreement = mean(
        spearman_rank_correlation(
            human_1[cv_number],
            human_2[cv_number],
        )
        for cv_number in common_cvs
    )

    print("\n--- Dataset summary ---")
    print(f"Annotated CVs: {len(all_cvs)}")
    print(f"Common CVs: {len(common_cvs)}")
    print(f"Valid annotations: {len(valid_rankings)}")
    print(
        "Invalid annotations: "
        f"{len(benchmark.invalid_rankings)}"
    )
    print(
        "Excluded from primary evaluation: "
        f"{sorted(set(all_cvs) - set(common_cvs))}"
    )
    print(f"CVs with tied scores: {len(tied_cvs)}")
    print(f"Fixed ranking: {fixed_ranking}")
    print(f"Most frequent ranking: {most_frequent}")
    print(f"Human agreement: {human_agreement:+.4f}")

    print("\n--- Primary evaluation ---")
    print(f"Comparisons: {len(common_rankings)}")

    report_correlations(
        model_name,
        predictions,
        common_rankings,
    )

    report_correlations(
        "Fixed ranking",
        fixed_predictions,
        common_rankings,
    )

    report_correlations(
        f"Most frequent {model_name} ranking",
        frequent_predictions,
        common_rankings,
    )

    print("\n--- Supplementary evaluation ---")
    print(f"Comparisons: {len(valid_rankings)}")

    report_correlations(
        model_name,
        predictions,
        valid_rankings,
    )

    report_correlations(
        "Fixed ranking",
        fixed_predictions,
        valid_rankings,
    )

    report_correlations(
        f"Most frequent {model_name} ranking",
        frequent_predictions,
        valid_rankings,
    )
