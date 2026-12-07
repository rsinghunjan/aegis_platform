mock_provider "aws" {
  mock_data "aws_caller_identity" {
    defaults = {
      account_id = "123456789012"
      arn        = "arn:aws:iam::123456789012:role/terraform"
    }
  }

  mock_data "aws_iam_session_context" {
    defaults = {
      issuer_arn = "arn:aws:iam::123456789012:role/terraform"
    }
  }

  mock_data "aws_iam_policy_document" {
    defaults = {
      json = "{\"Version\":\"2012-10-17\",\"Statement\":[]}"
    }
  }

  mock_data "aws_partition" {
    defaults = {
      partition = "aws"
    }
  }
}
mock_provider "tls" {}
mock_provider "time" {}
mock_provider "null" {}
mock_provider "cloudinit" {}

run "private_cluster_foundation" {
  command = plan

  variables {
    cluster_name           = "aegis-test"
    kubernetes_version     = "1.36"
    vpc_cidr               = "10.77.0.0/16"
    availability_zones     = ["us-east-1a", "us-east-1b", "us-east-1c"]
    operator_cidrs         = ["10.10.0.0/16"]
    cluster_admin_role_arn = "arn:aws:iam::123456789012:role/aegis-admin"
  }

  assert {
    condition     = module.vpc.private_subnets_cidr_blocks == tolist(["10.77.0.0/20", "10.77.16.0/20", "10.77.32.0/20"])
    error_message = "Private subnets must span three distinct CIDR ranges."
  }

  assert {
    condition     = aws_vpc_security_group_ingress_rule.operator_api["10.10.0.0/16"].from_port == 443
    error_message = "Operator access must be limited to the Kubernetes API port."
  }

  assert {
    condition     = length(module.eks.eks_managed_node_groups) == 3
    error_message = "An EKS managed node group is required in each zone."
  }
}

run "reject_unrestricted_operator_network" {
  command = plan

  variables {
    cluster_name           = "aegis-test"
    kubernetes_version     = "1.36"
    vpc_cidr               = "10.77.0.0/16"
    availability_zones     = ["us-east-1a", "us-east-1b", "us-east-1c"]
    operator_cidrs         = ["0.0.0.0/0"]
    cluster_admin_role_arn = "arn:aws:iam::123456789012:role/aegis-admin"
  }

  expect_failures = [var.operator_cidrs]
}
