import ast
import csv
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

EXPECTED_VACANCY_COUNT = 5
EXPECTED_CV_COUNT = 30
VALID_VACANCY_RANKS = [1, 2, 3, 4, 5]


class BenchmarkVacancy(BaseModel):
    vacancy_number: int = Field(
        ge=1,
        le=EXPECTED_VACANCY_COUNT,
    )

    source_id: int

    title: str = Field(
        min_length=1,
    )

    description: str = Field(
        min_length=1,
    )

    uid: str = Field(
        min_length=1,
    )


class HumanRanking(BaseModel):
    cv_number: int = Field(
        ge=1,
        le=EXPECTED_CV_COUNT,
    )

    annotator: Literal[1, 2]

    ranking: list[int] = Field(
        min_length=EXPECTED_VACANCY_COUNT,
        max_length=EXPECTED_VACANCY_COUNT,
    )

    @property
    def is_valid_permutation(self) -> bool:
        return sorted(self.ranking) == (
            VALID_VACANCY_RANKS
        )


class VanetikKoganBenchmark(BaseModel):
    vacancies: list[BenchmarkVacancy]

    rankings: list[HumanRanking]

    @property
    def invalid_rankings(
        self,
    ) -> list[HumanRanking]:
        return [
            ranking
            for ranking in self.rankings
            if not ranking.is_valid_permutation
        ]

    @property
    def valid_rankings(
        self,
    ) -> list[HumanRanking]:
        return [
            ranking
            for ranking in self.rankings
            if ranking.is_valid_permutation
        ]


def load_vacancies(
    dataset_dir: Path,
) -> list[BenchmarkVacancy]:
    path = dataset_dir / "5_vacancies.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Vacancy file not found: {path}"
        )

    vacancies: list[BenchmarkVacancy] = []

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        expected_columns = {
            "id",
            "job_description",
            "job_title",
            "uid",
        }

        actual_columns = set(
            reader.fieldnames or []
        )

        missing_columns = (
            expected_columns
            - actual_columns
        )

        if missing_columns:
            raise ValueError(
                "Vacancy CSV is missing columns: "
                f"{sorted(missing_columns)}"
            )

        for vacancy_number, row in enumerate(
            reader,
            start=1,
        ):
            vacancies.append(
                BenchmarkVacancy(
                    vacancy_number=vacancy_number,
                    source_id=int(row["id"]),
                    title=row["job_title"].strip(),
                    description=(
                        row["job_description"].strip()
                    ),
                    uid=row["uid"].strip(),
                )
            )

    if len(vacancies) != EXPECTED_VACANCY_COUNT:
        raise ValueError(
            "Expected exactly "
            f"{EXPECTED_VACANCY_COUNT} vacancies, "
            f"found {len(vacancies)}."
        )

    return vacancies


def _find_annotation_file(
    dataset_dir: Path,
) -> Path:
    candidate_names = [
        (
            "annotations-for-the-first-30-"
            "vacancies.txt"
        ),
        (
            "annotations-for-the-first-30-"
            "cvs.txt"
        ),
    ]

    for name in candidate_names:
        path = dataset_dir / name

        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not find the benchmark "
        "annotation file."
    )


def _extract_assignment_list(
    text: str,
    variable_name: str,
) -> str:
    marker = f"{variable_name}="

    marker_position = text.find(marker)

    if marker_position < 0:
        raise ValueError(
            f"Could not find {variable_name}."
        )

    start = text.find(
        "[",
        marker_position + len(marker),
    )

    if start < 0:
        raise ValueError(
            f"Could not find list for "
            f"{variable_name}."
        )

    depth = 0

    for position in range(
        start,
        len(text),
    ):
        character = text[position]

        if character == "[":
            depth += 1

        elif character == "]":
            depth -= 1

            if depth == 0:
                return text[
                    start : position + 1
                ]

    raise ValueError(
        f"Unclosed list for {variable_name}."
    )


def _parse_ranking_matrix(
    text: str,
    variable_name: str,
) -> list[list[int]]:
    block = _extract_assignment_list(
        text,
        variable_name,
    )

    raw_matrix = ast.literal_eval(
        block
    )

    if not isinstance(
        raw_matrix,
        list,
    ):
        raise ValueError(
            f"{variable_name} must be a list."
        )

    matrix: list[list[int]] = []

    for row in raw_matrix:
        if not isinstance(
            row,
            list,
        ):
            raise ValueError(
                f"{variable_name} contains "
                "a non-list row."
            )

        parsed_row: list[int] = []

        for value in row:
            if not isinstance(
                value,
                int,
            ):
                raise ValueError(
                    f"{variable_name} contains "
                    "a non-integer rank."
                )

            parsed_row.append(
                value
            )

        matrix.append(
            parsed_row
        )

    if len(matrix) != EXPECTED_CV_COUNT:
        raise ValueError(
            f"{variable_name} must contain "
            f"{EXPECTED_CV_COUNT} rankings, "
            f"found {len(matrix)}."
        )

    return matrix


def load_rankings(
    dataset_dir: Path,
) -> list[HumanRanking]:
    path = _find_annotation_file(
        dataset_dir
    )

    text = path.read_text(
        encoding="utf-8",
    )

    annotator_1 = _parse_ranking_matrix(
        text,
        "ANNOTATOR_1_RANKINGS",
    )

    annotator_2 = _parse_ranking_matrix(
        text,
        "ANNOTATOR_2_RANKINGS",
    )

    rankings: list[HumanRanking] = []

    for cv_number, ranking in enumerate(
        annotator_1,
        start=1,
    ):
        rankings.append(
            HumanRanking(
                cv_number=cv_number,
                annotator=1,
                ranking=ranking,
            )
        )

    for cv_number, ranking in enumerate(
        annotator_2,
        start=1,
    ):
        rankings.append(
            HumanRanking(
                cv_number=cv_number,
                annotator=2,
                ranking=ranking,
            )
        )

    return rankings


def load_vanetik_kogan_benchmark(
    dataset_dir: Path,
) -> VanetikKoganBenchmark:
    return VanetikKoganBenchmark(
        vacancies=load_vacancies(
            dataset_dir
        ),
        rankings=load_rankings(
            dataset_dir
        ),
    )
