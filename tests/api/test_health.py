import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from apps.api.main import app
from apps.api.routers import health

client = TestClient(app)


def test_liveness_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_database_check() -> bool:
        raise AssertionError("Liveness must not depend on PostgreSQL.")

    monkeypatch.setattr(
        health,
        "check_database_connection",
        unexpected_database_check,
    )

    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readiness_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        health,
        "check_database_connection",
        lambda: True,
    )

    response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_readiness_failed_database_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        health,
        "check_database_connection",
        lambda: False,
    )

    response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready"}


def test_readiness_database_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable_database() -> bool:
        raise OperationalError(
            "SELECT 1",
            None,
            ConnectionRefusedError("Database unavailable"),
        )

    monkeypatch.setattr(
        health,
        "check_database_connection",
        unavailable_database,
    )

    response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready"}


def test_readiness_recovers_after_database_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_states = iter([False, True])

    monkeypatch.setattr(
        health,
        "check_database_connection",
        lambda: next(database_states),
    )

    unavailable = client.get("/health/ready")
    recovered = client.get("/health/ready")

    assert unavailable.status_code == 503
    assert recovered.status_code == 200
    assert recovered.json() == {"status": "ready"}
