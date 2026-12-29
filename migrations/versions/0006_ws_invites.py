"""Phase 2: Workspace Email Invitations & Audit Workspace Index.

Revision ID: 0006_ws_invites
Revises: 0005_v3_phase4_billing
Create Date: 2026-12-29
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "0006_ws_invites"
down_revision: Union[str, Sequence[str], None] = "0005_v3_phase4_billing"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "autolysis_workspace_invites",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column(
            "workspace_id",
            sa.Text(),
            sa.ForeignKey("autolysis_workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("email_normalized", sa.Text(), nullable=False),
        sa.Column("email_hash", sa.Text(), nullable=False),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column("token_hash", sa.Text(), nullable=False, unique=True),
        sa.Column("invited_by", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default="pending"),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("accepted_by", sa.Text(), nullable=True),
        sa.Column("accepted_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("role IN ('admin','editor','viewer')", name="ck_ws_invites_role"),
        sa.CheckConstraint("status IN ('pending','accepted','revoked')", name="ck_ws_invites_status"),
    )
    op.execute(
        "CREATE UNIQUE INDEX uq_ws_invites_pending_email "
        "ON autolysis_workspace_invites (workspace_id, email_normalized) "
        "WHERE status = 'pending'"
    )
    op.create_index(
        "autolysis_ws_invites_email_status_idx",
        "autolysis_workspace_invites",
        ["email_hash", "status", "expires_at"],
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS autolysis_audit_ws_created_idx "
        "ON autolysis_audit_events (workspace_id, created_at DESC) "
        "WHERE workspace_id IS NOT NULL"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS autolysis_audit_ws_created_idx")
    op.drop_index("autolysis_ws_invites_email_status_idx", table_name="autolysis_workspace_invites")
    op.execute("DROP INDEX IF EXISTS uq_ws_invites_pending_email")
    op.drop_table("autolysis_workspace_invites")
