# Private EKS foundation

This reviewable Terraform stack prepares a dedicated three-AZ VPC and a private
EKS control plane in `us-east-1`. It does not apply or deploy the application.
It creates three NAT gateways and at least three on-demand nodes, which incur
ongoing charges. The design includes private worker subnets, encrypted node
volumes, EKS secrets encryption, control-plane and VPC flow logs, a cluster
administrator access entry, and an OIDC provider for workload identities.

## Prerequisites

- Choose a supported EKS Kubernetes version, three available zones, and a VPC
  `/16` that does not overlap any existing or planned connected network.
- Create an IAM administrator role and approve its cluster-wide EKS access.
- Arrange VPN or Direct Connect, routing, and private DNS resolution separately.
  Supply only the routed operator CIDRs that need Kubernetes API access. The
  Terraform runner and deployment runner need private endpoint connectivity.
- Create an encrypted, versioned S3 state bucket and configure restricted IAM
  access. Enable recovery and audit logging according to your organization.
  State and plans can contain sensitive infrastructure data.
- Review quotas, instance type, Kubernetes and add-on versions, node sizing,
  costs, and the Terraform plan before any apply.

Initialize with a separately managed state bucket and key:

```bash
terraform init \
  -backend-config="bucket=YOUR_STATE_BUCKET" \
  -backend-config="key=aegis/eks-foundation.tfstate" \
  -backend-config="region=us-east-1"
terraform plan -var-file=YOUR_ENVIRONMENT.tfvars
```

Provide `cluster_name`, `kubernetes_version`, `vpc_cidr`,
`availability_zones`, `operator_cidrs`, and `cluster_admin_role_arn` in the
environment's tfvars. Do not commit credentials or state. The S3 backend uses
encryption and lockfiles; the bucket must already exist and the runner needs
permissions to read and write both the state and lock objects.

## Release boundaries

This is not a production deployment or release approval. It does not configure
VPN/Direct Connect, DNS forwarding, Kubernetes network policies, ingress, the
API and worker workloads, a secret manager, PostgreSQL, Redis, backup/restore,
monitoring/alerting, image signing, or deployment approvals. The node role
currently carries the VPC CNI policy; move that permission to a dedicated
workload identity before production. Restrict workload egress and verify tenant
isolation. Provision and exercise the missing services and release gates before
deploying. The existing Helm chart is not wired to this stack.

Offline configuration checks, after downloading providers and modules:

```bash
terraform init -backend=false
terraform fmt -check -recursive
terraform validate
terraform test
```

Mock tests do not contact AWS or verify quotas, IAM, routing, deployed add-ons,
or real workload behavior. Run a reviewed plan and environment-specific
acceptance checks from a suitably authorized private runner before release.
