"""In-memory SQLite ORM persistence tests for backend database models."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.app.db.base import Base
from backend.app.db.models import ExperimentRunRecord, PredictionRecord


def test_orm_roundtrip_prediction_and_experiment_records() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(bind=engine)

    with Session(engine) as session:
        pred = PredictionRecord(
            modality="multimodal",
            fusion_strategy="attention",
            predicted_emotion="happy",
            confidence=0.88,
            probabilities_json={"happy": 0.88, "neutral": 0.12},
            active_modalities_json=["facial", "text"],
            modality_weights_json={"facial": 0.45, "text": 0.55},
            latency_ms=19.4,
        )
        run = ExperimentRunRecord(
            run_name="eval_seed_42",
            dataset_name="meld",
            model_name="GatedAttentionFusionNet",
            accuracy=0.81,
            macro_f1=0.79,
            roc_auc=0.92,
            ece=0.04,
            metrics_json={"support": 120},
        )
        session.add_all([pred, run])
        session.commit()

        loaded_pred = session.query(PredictionRecord).one()
        loaded_run = session.query(ExperimentRunRecord).one()
        assert loaded_pred.modality_weights_json == {"facial": 0.45, "text": 0.55}
        assert loaded_run.roc_auc == 0.92
