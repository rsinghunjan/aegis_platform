"""retain verified model evidence for human review

Revision ID: 0011_model_approval_details
Revises: 0010_model_approval_evidence
"""
from alembic import op
import sqlalchemy as sa

revision = "0011_model_approval_details"
down_revision = "0010_model_approval_evidence"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("model_approvals", sa.Column("artifact_s3_bucket", sa.String(255)))
    op.add_column("model_approvals", sa.Column("artifact_s3_key", sa.Text()))
    op.add_column("model_approvals", sa.Column("artifact_s3_version_id", sa.String(1024)))
    op.add_column("model_approvals", sa.Column("evaluation_envelope_json", sa.Text()))
    op.add_column("model_approvals", sa.Column("evaluation_report", sa.Text()))


def downgrade() -> None:
    op.drop_column("model_approvals", "evaluation_report")
    op.drop_column("model_approvals", "evaluation_envelope_json")
    op.drop_column("model_approvals", "artifact_s3_version_id")
    op.drop_column("model_approvals", "artifact_s3_key")
    op.drop_column("model_approvals", "artifact_s3_bucket")
