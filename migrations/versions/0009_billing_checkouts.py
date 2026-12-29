"""Phase 5: Server-bound billing checkouts for verified Razorpay Orders & Subscriptions.

Revision ID: 0009_billing_checkouts
Revises: 0008_connector_test_status
Create Date: 2026-12-29
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "0009_billing_checkouts"
down_revision: Union[str, Sequence[str], None] = "0008_connector_test_status"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "autolysis_billing_checkouts",
        sa.Column("id", sa.Text(), primary_key=True),  # Razorpay order_... or sub_...
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=False, server_default="razorpay"),
        sa.Column("kind", sa.Text(), nullable=False),  # 'order' | 'subscription'
        sa.Column("sku", sa.Text(), nullable=False),
        sa.Column("currency", sa.Text(), nullable=False),
        sa.Column("amount", sa.Integer(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default="created"),
        sa.Column("payment_id", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("kind IN ('order', 'subscription')", name="chk_billing_checkouts_kind"),
        sa.CheckConstraint("status IN ('created', 'verified', 'failed')", name="chk_billing_checkouts_status"),
    )
    op.create_index(
        "autolysis_billing_checkouts_owner_idx",
        "autolysis_billing_checkouts",
        ["owner_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("autolysis_billing_checkouts_owner_idx", table_name="autolysis_billing_checkouts")
    op.drop_table("autolysis_billing_checkouts")
