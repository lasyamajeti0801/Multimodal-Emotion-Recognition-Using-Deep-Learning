"""Initial schema for prediction_records and experiment_runs.

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-22
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "prediction_records",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("modality", sa.String(length=32), nullable=False),
        sa.Column("fusion_strategy", sa.String(length=48), nullable=True),
        sa.Column("predicted_emotion", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("uncertainty_entropy", sa.Float(), nullable=True),
        sa.Column("confidence_tier", sa.String(length=24), nullable=True),
        sa.Column("probabilities_json", sa.JSON(), nullable=False),
        sa.Column("active_modalities_json", sa.JSON(), nullable=False),
        sa.Column("modality_weights_json", sa.JSON(), nullable=True),
        sa.Column("xai_summary", sa.Text(), nullable=True),
        sa.Column("input_summary", sa.String(length=255), nullable=True),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_prediction_records_created_at", "prediction_records", ["created_at"])
    op.create_index("ix_prediction_records_modality", "prediction_records", ["modality"])
    op.create_index("ix_prediction_records_predicted_emotion", "prediction_records", ["predicted_emotion"])

    op.create_table(
        "experiment_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("run_name", sa.String(length=120), nullable=False),
        sa.Column("dataset_name", sa.String(length=120), nullable=False),
        sa.Column("model_name", sa.String(length=120), nullable=False),
        sa.Column("accuracy", sa.Float(), nullable=False),
        sa.Column("macro_f1", sa.Float(), nullable=False),
        sa.Column("roc_auc", sa.Float(), nullable=True),
        sa.Column("ece", sa.Float(), nullable=True),
        sa.Column("metrics_json", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_experiment_runs_run_name", "experiment_runs", ["run_name"])


def downgrade() -> None:
    op.drop_index("ix_experiment_runs_run_name", table_name="experiment_runs")
    op.drop_table("experiment_runs")
    op.drop_index("ix_prediction_records_predicted_emotion", table_name="prediction_records")
    op.drop_index("ix_prediction_records_modality", table_name="prediction_records")
    op.drop_index("ix_prediction_records_created_at", table_name="prediction_records")
    op.drop_table("prediction_records")
