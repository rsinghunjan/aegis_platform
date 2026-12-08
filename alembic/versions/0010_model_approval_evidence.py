"""record whether model approval evidence was verified

Revision ID: 0010_model_approval_evidence
Revises: 0009_model_approvals
"""
from alembic import op
import sqlalchemy as sa

revision = "0010_model_approval_evidence"
down_revision = "0009_model_approvals"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "model_approvals",
        sa.Column("evaluation_verified", sa.Boolean(), nullable=False, server_default=sa.false()),
    )


def downgrade() -> None:
    op.drop_column("model_approvals", "evaluation_verified")
