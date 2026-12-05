from pathlib import Path

from resume_screening.benchmarks.vanetik_kogan import (
    load_rankings,
    load_vacancies,
)


def test_load_vacancies(
    tmp_path: Path,
) -> None:
    csv_path = (
        tmp_path / "5_vacancies.csv"
    )

    csv_path.write_text(
        "id,job_description,job_title,uid\n"
        "8,Python role,Developer,u1\n"
        "37,Linux role,Engineer,u2\n"
        "90,Finance role,Junior Developer,u3\n"
        "207,AWS role,Backend Developer,u4\n"
        "499,Java role,Software Developer,u5\n",
        encoding="utf-8",
    )

    vacancies = load_vacancies(
        tmp_path
    )

    assert len(vacancies) == 5

    assert (
        vacancies[0].vacancy_number
        == 1
    )

    assert vacancies[0].source_id == 8

    assert (
        vacancies[1].vacancy_number
        == 2
    )

    assert vacancies[1].source_id == 37


def test_load_rankings_detects_invalid_permutation(
    tmp_path: Path,
) -> None:
    annotation_path = (
        tmp_path
        / "annotations-for-the-first-30-vacancies.txt"
    )

    valid_rows = ",\n".join(
        "[1,2,3,4,5]"
        for _ in range(30)
    )

    invalid_rows = [
        "[1,2,3,4,5]"
        for _ in range(30)
    ]

    invalid_rows[8] = (
        "[1,5,2,1,4]"
    )

    annotator_1 = ",\n".join(
        invalid_rows
    )

    annotation_path.write_text(
        "ANNOTATOR_1_RANKINGS=[\n"
        f"{annotator_1}\n"
        "]\n\n"
        "ANNOTATOR_2_RANKINGS=[\n"
        f"{valid_rows}\n"
        "]\n",
        encoding="utf-8",
    )

    rankings = load_rankings(
        tmp_path
    )

    assert len(rankings) == 60

    invalid = [
        ranking
        for ranking in rankings
        if not ranking.is_valid_permutation
    ]

    assert len(invalid) == 1

    assert invalid[0].annotator == 1
    assert invalid[0].cv_number == 9

    assert invalid[0].ranking == [
        1,
        5,
        2,
        1,
        4,
    ]


def test_valid_ranking_is_permutation() -> None:
    from resume_screening.benchmarks.vanetik_kogan import (
        HumanRanking,
    )

    ranking = HumanRanking(
        cv_number=1,
        annotator=1,
        ranking=[
            2,
            1,
            4,
            3,
            5,
        ],
    )

    assert ranking.is_valid_permutation
