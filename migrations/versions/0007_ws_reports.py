"""Phase 3: Opt-In Persistent Workspace Reports & Lazy Purge Indexes.

Revision ID: 0007_ws_reports
Revises: 0006_ws_invites
Create Date: 2026-12-29
"""

from typing import Sequence, Union
from alembic import op

revision: str = "0007_ws_reports"
down_revision: Union[str, Sequence[str], None] = "0006_ws_invites"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE IF EXISTS autolysis_jobs "
        "ADD COLUMN IF NOT EXISTS workspace_id TEXT NULL REFERENCES autolysis_workspaces(id) ON DELETE SET NULL, "
        "ADD COLUMN IF NOT EXISTS created_by TEXT NULL"
    )
    op.execute(
        "ALTER TABLE IF EXISTS autolysis_reports "
        "ADD COLUMN IF NOT EXISTS workspace_id TEXT NULL REFERENCES autolysis_workspaces(id) ON DELETE SET NULL, "
        "ADD COLUMN IF NOT EXISTS created_by TEXT NULL"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS autolysis_jobs_ws_idx "
        "ON autolysis_jobs (workspace_id) WHERE workspace_id IS NOT NULL"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS autolysis_reports_ws_created_idx "
        "ON autolysis_reports (workspace_id, created_at DESC, job_id DESC) "
        "WHERE workspace_id IS NOT NULL"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS autolysis_reports_expiry_idx "
        "ON autolysis_reports (expires_at)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS autolysis_reports_ws_created_idx")
    op.execute("DROP INDEX IF EXISTS autolysis_jobs_ws_idx")
    op.execute(
        "ALTER TABLE IF EXISTS autolysis_reports "
        "DROP COLUMN IF EXISTS created_by, "
        "DROP COLUMN IF EXISTS workspace_id"
    )
    op.execute(
        "ALTER TABLE IF EXISTS autolysis_jobs "
        "DROP COLUMN IF EXISTS created_by, "
        "DROP COLUMN IF EXISTS workspace_id"
    )
