"""Autolysis v3 Phase 3: Workspace Semantic Metric Dictionary.

Revision ID: 0004_v3_phase3_metrics
Revises: 0003_v3_phase1_storage
Create Date: 2026-12-29
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "0004_v3_phase3_metrics"
down_revision: Union[str, Sequence[str], None] = "0003_v3_phase1_storage"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "autolysis_metric_definitions",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column(
            "workspace_id",
            sa.Text(),
            sa.ForeignKey("autolysis_workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("slug", sa.Text(), nullable=False),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("formula_sql", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        sa.Column("unit", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_by", sa.Text(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("workspace_id", "slug", name="uq_metric_ws_slug"),
    )
    op.create_index(
        "autolysis_metrics_ws_idx",
        "autolysis_metric_definitions",
        ["workspace_id"],
    )


def downgrade() -> None:
    op.drop_index("autolysis_metrics_ws_idx", table_name="autolysis_metric_definitions")
    op.drop_table("autolysis_metric_definitions")
