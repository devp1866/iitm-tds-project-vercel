"""Phase 5 connectors and external scheduled digests schema.

Revision ID: 0002_phase5_connectors
Revises: 0001_phase3_saas
Create Date: 2026-12-28
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0002_phase5_connectors"
down_revision: Union[str, Sequence[str], None] = "0001_phase3_saas"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "autolysis_connectors",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("workspace_id", sa.Text(), sa.ForeignKey("autolysis_workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),  # postgres_ro | google_sheets | stripe_ro
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("config_meta", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default="{}"),
        sa.Column("encrypted_secret", sa.Text(), nullable=True),
        sa.Column("active", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("autolysis_connectors_ws_idx", "autolysis_connectors", ["workspace_id"])

    op.create_table(
        "autolysis_schedules",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("workspace_id", sa.Text(), sa.ForeignKey("autolysis_workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("connector_id", sa.Text(), sa.ForeignKey("autolysis_connectors.id", ondelete="SET NULL"), nullable=True),
        sa.Column("recipient_email", sa.Text(), nullable=False),
        sa.Column("cron_expr", sa.Text(), nullable=False, server_default="0 9 * * 1"),
        sa.Column("last_idempotency_key", sa.Text(), nullable=True),
        sa.Column("last_triggered_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("active", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("autolysis_schedules_ws_idx", "autolysis_schedules", ["workspace_id"])


def downgrade() -> None:
    op.drop_index("autolysis_schedules_ws_idx", table_name="autolysis_schedules")
    op.drop_table("autolysis_schedules")
    op.drop_index("autolysis_connectors_ws_idx", table_name="autolysis_connectors")
    op.drop_table("autolysis_connectors")
