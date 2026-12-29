"""Autolysis v3 Phase 1: parquet object key columns (HIGH-06) and persistent schedule deliveries.

Revision ID: 0003_v3_phase1_storage
Revises: 0002_phase5_connectors
Create Date: 2026-12-29
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "0003_v3_phase1_storage"
down_revision: Union[str, Sequence[str], None] = "0002_phase5_connectors"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # autolysis_reports is created at runtime by models/db.py when absent, so guard with IF EXISTS.
    op.execute(
        "ALTER TABLE IF EXISTS autolysis_reports "
        "ADD COLUMN IF NOT EXISTS parquet_object_key TEXT, "
        "ADD COLUMN IF NOT EXISTS parquet_bytes INTEGER"
    )

    op.create_table(
        "autolysis_schedule_deliveries",
        sa.Column("schedule_id", sa.Text(), nullable=False),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default="in_flight"),
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("schedule_id", "idempotency_key"),
    )
    op.create_index(
        "autolysis_schedule_deliveries_exp_idx",
        "autolysis_schedule_deliveries",
        ["expires_at"],
    )


def downgrade() -> None:
    op.drop_index("autolysis_schedule_deliveries_exp_idx", table_name="autolysis_schedule_deliveries")
    op.drop_table("autolysis_schedule_deliveries")
    op.execute(
        "ALTER TABLE IF EXISTS autolysis_reports "
        "DROP COLUMN IF EXISTS parquet_bytes, "
        "DROP COLUMN IF EXISTS parquet_object_key"
    )
