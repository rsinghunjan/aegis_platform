locals {
  tags = {
    Application = "aegis"
    ManagedBy   = "terraform"
  }
}

module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "5.19.0"

  name = var.cluster_name
  cidr = var.vpc_cidr

  azs                                    = var.availability_zones
  private_subnets                        = [for i in range(3) : cidrsubnet(var.vpc_cidr, 4, i)]
  public_subnets                         = [for i in range(3) : cidrsubnet(var.vpc_cidr, 4, i + 3)]
  database_subnets                       = [for i in range(3) : cidrsubnet(var.vpc_cidr, 4, i + 6)]
  create_database_subnet_route_table     = true
  create_database_internet_gateway_route = false
  create_database_nat_gateway_route      = false

  enable_dns_hostnames   = true
  enable_dns_support     = true
  enable_nat_gateway     = true
  single_nat_gateway     = false
  one_nat_gateway_per_az = true

  enable_flow_log                                 = true
  create_flow_log_cloudwatch_log_group            = true
  create_flow_log_cloudwatch_iam_role             = true
  flow_log_cloudwatch_log_group_retention_in_days = 90

  private_subnet_tags = {
    "kubernetes.io/role/internal-elb" = "1"
  }

  tags = local.tags
}

resource "aws_security_group" "operator_access" {
  name_prefix = "${var.cluster_name}-operator-"
  description = "Private Kubernetes API access from approved routed networks"
  vpc_id      = module.vpc.vpc_id
  tags        = local.tags
}

resource "aws_vpc_security_group_ingress_rule" "operator_api" {
  for_each = var.operator_cidrs

  security_group_id = aws_security_group.operator_access.id
  cidr_ipv4         = each.value
  from_port         = 443
  to_port           = 443
  ip_protocol       = "tcp"
  description       = "Private Kubernetes API from operator network"
}

module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "20.37.2"

  cluster_name                             = var.cluster_name
  cluster_version                          = var.kubernetes_version
  cluster_endpoint_private_access          = true
  cluster_endpoint_public_access           = false
  authentication_mode                      = "API"
  enable_cluster_creator_admin_permissions = false
  cluster_additional_security_group_ids    = [aws_security_group.operator_access.id]

  vpc_id     = module.vpc.vpc_id
  subnet_ids = module.vpc.private_subnets

  cluster_enabled_log_types              = ["api", "audit", "authenticator", "controllerManager", "scheduler"]
  cloudwatch_log_group_retention_in_days = 90
  enable_kms_key_rotation                = true
  enable_irsa                            = true

  access_entries = {
    operators = {
      principal_arn = var.cluster_admin_role_arn
      policy_associations = {
        admin = {
          policy_arn = "arn:aws:eks::aws:cluster-access-policy/AmazonEKSClusterAdminPolicy"
          access_scope = {
            type = "cluster"
          }
        }
      }
    }
  }

  cluster_addons = {
    coredns                = {}
    kube-proxy             = {}
    vpc-cni                = { before_compute = true }
    eks-pod-identity-agent = {}
  }

  eks_managed_node_groups = {
    for i, az in var.availability_zones : "system-${az}" => {
      subnet_ids     = [module.vpc.private_subnets[i]]
      instance_types = [var.node_instance_type]
      ami_type       = "AL2023_x86_64_STANDARD"
      capacity_type  = "ON_DEMAND"
      min_size       = 1
      desired_size   = 1
      max_size       = 3
      metadata_options = {
        http_endpoint               = "enabled"
        http_tokens                 = "required"
        http_put_response_hop_limit = 1
      }
      block_device_mappings = {
        root = {
          device_name = "/dev/xvda"
          ebs = {
            encrypted             = true
            volume_size           = 50
            volume_type           = "gp3"
            delete_on_termination = true
          }
        }
      }
    }
  }

  tags = local.tags
}
