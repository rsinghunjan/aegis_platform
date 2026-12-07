"""add model approval decision records

Revision ID: 0009_model_approvals
Revises: 0008_agent_memory_schema
"""
from alembic import op
import sqlalchemy as sa

revision = "0009_model_approvals"
down_revision = "0008_agent_memory_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "model_approvals",
        sa.Column("approval_id", sa.String(36), primary_key=True),
        sa.Column("tenant_id", sa.String(128), nullable=False),
        sa.Column("model_name", sa.String(128), nullable=False),
        sa.Column("artifact_sha256", sa.String(64), nullable=False),
        sa.Column("evaluation_sha256", sa.String(64), nullable=False),
        sa.Column("requested_by", sa.String(255), nullable=False),
        sa.Column("review_sha256", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("decided_by", sa.String(255)),
        sa.Column("reason", sa.Text()),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("decided_at", sa.DateTime()),
    )
    op.create_index("ix_model_approvals_tenant_id", "model_approvals", ["tenant_id"])


def downgrade() -> None:
    op.drop_index("ix_model_approvals_tenant_id", table_name="model_approvals")
    op.drop_table("model_approvals")
