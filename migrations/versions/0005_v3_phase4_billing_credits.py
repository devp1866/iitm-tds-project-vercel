"""Autolysis v3 Phase 4: Subscriptions, Report Pack Credits Ledger, and Payment Events.

Revision ID: 0005_v3_phase4_billing
Revises: 0004_v3_phase3_metrics
Create Date: 2026-12-29
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "0005_v3_phase4_billing"
down_revision: Union[str, Sequence[str], None] = "0004_v3_phase3_metrics"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "autolysis_subscriptions",
        sa.Column("owner_id", sa.Text(), primary_key=True),
        sa.Column("plan_tier", sa.Text(), nullable=False, server_default="free"),
        sa.Column("provider", sa.Text(), nullable=True),
        sa.Column("provider_customer_id", sa.Text(), nullable=True),
        sa.Column("provider_sub_id", sa.Text(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False, server_default="active"),
        sa.Column("current_period_end", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "autolysis_report_credits_ledger",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("delta", sa.Integer(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("job_id", sa.Text(), nullable=True),
        sa.Column("payment_ref", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index(
        "autolysis_credits_owner_idx",
        "autolysis_report_credits_ledger",
        ["owner_id", "created_at"],
    )

    op.create_table(
        "autolysis_payment_events",
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("event_id", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default="processed"),
        sa.Column("payload_hash", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("provider", "event_id"),
    )


def downgrade() -> None:
    op.drop_table("autolysis_payment_events")
    op.drop_index("autolysis_credits_owner_idx", table_name="autolysis_report_credits_ledger")
    op.drop_table("autolysis_report_credits_ledger")
    op.drop_table("autolysis_subscriptions")
