"""Unit tests for PredictionRepository and ExperimentRunRepository."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.db.base import Base
from backend.app.db.repositories import ExperimentRunRepository, PredictionRepository


def test_prediction_repository_crud_and_filters(tmp_path: Path) -> None:
    eng = create_engine(f"sqlite:///{tmp_path / 'repo.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)

    with Session() as db:
        repo = PredictionRepository(db)
        r1 = repo.create(
            {"modality": "text", "emotion": "happy", "confidence": 0.91, "probabilities": {"happy": 0.91}},
            source_type="unit_test",
            input_summary="thrilled",
        )
        r2 = repo.create(
            {"modality": "facial", "emotion": "sad", "confidence": 0.82, "probabilities": {"sad": 0.82}},
            source_type="unit_test",
            input_summary="face.png",
        )
        total_all, items_all = repo.list_filtered()
        assert total_all == 2
        assert len(items_all) == 2

        total_text, items_text = repo.list_filtered(modality="text", emotion="happy")
        assert total_text == 1
        assert items_text[0].id == r1.id

        assert repo.delete_by_id(r2.id) is True
        assert repo.delete_by_id(99999) is False

        exp_repo = ExperimentRunRepository(db)
        assert exp_repo.list_all() == []
    eng.dispose()
