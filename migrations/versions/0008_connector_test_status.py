"""Phase 4: Read-only connector test status & sanitized error tracking.

Revision ID: 0008_connector_test_status
Revises: 0007_ws_reports
Create Date: 2026-12-29
"""

from typing import Sequence, Union
from alembic import op

revision: str = "0008_connector_test_status"
down_revision: Union[str, Sequence[str], None] = "0007_ws_reports"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE IF EXISTS autolysis_connectors "
        "ADD COLUMN IF NOT EXISTS last_tested_at TIMESTAMPTZ NULL, "
        "ADD COLUMN IF NOT EXISTS last_test_status TEXT NULL, "
        "ADD COLUMN IF NOT EXISTS last_test_error TEXT NULL"
    )
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM information_schema.tables
                WHERE table_name = 'autolysis_connectors'
            ) THEN
                ALTER TABLE autolysis_connectors
                ADD CONSTRAINT chk_autolysis_connectors_test_status
                CHECK (last_test_status IS NULL OR last_test_status IN ('ok', 'error'));
            END IF;
        EXCEPTION
            WHEN duplicate_object THEN NULL;
        END $$;
        """
    )


def downgrade() -> None:
    op.execute(
        "ALTER TABLE IF EXISTS autolysis_connectors "
        "DROP CONSTRAINT IF EXISTS chk_autolysis_connectors_test_status"
    )
    op.execute(
        "ALTER TABLE IF EXISTS autolysis_connectors "
        "DROP COLUMN IF EXISTS last_test_error, "
        "DROP COLUMN IF EXISTS last_test_status, "
        "DROP COLUMN IF EXISTS last_tested_at"
    )
