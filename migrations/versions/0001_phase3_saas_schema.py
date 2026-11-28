"""Phase 3 SaaS persistent schema for Neon Lakebase Postgres.

Revision ID: 0001_phase3_saas
Revises:
Create Date: 2026-11-28
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001_phase3_saas"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "autolysis_workspaces",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("plan_tier", sa.Text(), nullable=False, server_default="free"),
        sa.Column("retention_days", sa.Integer(), nullable=False, server_default="30"),
        sa.Column("region", sa.Text(), nullable=False, server_default="ap-southeast-1"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("autolysis_workspaces_owner_idx", "autolysis_workspaces", ["owner_id"])

    op.create_table(
        "autolysis_workspace_members",
        sa.Column("workspace_id", sa.Text(), sa.ForeignKey("autolysis_workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("role", sa.Text(), nullable=False, server_default="viewer"),
        sa.Column("invited_by", sa.Text(), nullable=True),
        sa.Column("joined_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("workspace_id", "user_id"),
    )
    op.create_index("autolysis_ws_members_user_idx", "autolysis_workspace_members", ["user_id"])

    op.create_table(
        "autolysis_api_keys",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("workspace_id", sa.Text(), sa.ForeignKey("autolysis_workspaces.id", ondelete="CASCADE"), nullable=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("key_prefix", sa.Text(), nullable=False),
        sa.Column("key_hash", sa.Text(), nullable=False, unique=True),
        sa.Column("scopes", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default="[]"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("autolysis_api_keys_owner_idx", "autolysis_api_keys", ["owner_id"])

    op.create_table(
        "autolysis_audit_events",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("actor_id", sa.Text(), nullable=False),
        sa.Column("workspace_id", sa.Text(), nullable=True),
        sa.Column("action", sa.Text(), nullable=False),
        sa.Column("resource_type", sa.Text(), nullable=False),
        sa.Column("resource_id", sa.Text(), nullable=False),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("autolysis_audit_actor_idx", "autolysis_audit_events", ["actor_id", "created_at"])

    op.create_table(
        "autolysis_usage_records",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("workspace_id", sa.Text(), nullable=True),
        sa.Column("period_ym", sa.Text(), nullable=False),
        sa.Column("jobs_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("llm_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("storage_bytes", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("autolysis_usage_owner_period_idx", "autolysis_usage_records", ["owner_id", "period_ym"], unique=True)

    op.create_table(
        "autolysis_webhooks",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("workspace_id", sa.Text(), sa.ForeignKey("autolysis_workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("secret_hash", sa.Text(), nullable=False),
        sa.Column("events", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default="[]"),
        sa.Column("active", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )


def downgrade() -> None:
    op.drop_table("autolysis_webhooks")
    op.drop_index("autolysis_usage_owner_period_idx", table_name="autolysis_usage_records")
    op.drop_table("autolysis_usage_records")
    op.drop_index("autolysis_audit_actor_idx", table_name="autolysis_audit_events")
    op.drop_table("autolysis_audit_events")
    op.drop_index("autolysis_api_keys_owner_idx", table_name="autolysis_api_keys")
    op.drop_table("autolysis_api_keys")
    op.drop_index("autolysis_ws_members_user_idx", table_name="autolysis_workspace_members")
    op.drop_table("autolysis_workspace_members")
    op.drop_index("autolysis_workspaces_owner_idx", table_name="autolysis_workspaces")
    op.drop_table("autolysis_workspaces")
