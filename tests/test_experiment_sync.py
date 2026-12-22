"""Idempotency tests for experiment benchmark tracking persistence."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.app.db.base import Base
from backend.app.db.repositories import ExperimentRunRepository
from backend.app.services.analytics_service import sync_experiment_runs_from_benchmarks


def test_sync_experiment_runs_is_idempotent() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(bind=engine)

    with Session(engine) as session:
        first = sync_experiment_runs_from_benchmarks(session)
        second = sync_experiment_runs_from_benchmarks(session)
        rows = ExperimentRunRepository(session).list_all()
        assert len(first) == len(second) == len(rows)
        assert len(rows) > 0
        assert [r.id for r in rows] == [x["id"] for x in second]
