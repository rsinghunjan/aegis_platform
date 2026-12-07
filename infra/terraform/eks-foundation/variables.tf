variable "region" {
  description = "AWS region."
  type        = string
  default     = "us-east-1"
}

variable "cluster_name" {
  description = "Unique EKS cluster name."
  type        = string

  validation {
    condition     = can(regex("^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$", var.cluster_name))
    error_message = "cluster_name must be a valid EKS cluster name."
  }
}

variable "kubernetes_version" {
  description = "EKS Kubernetes minor version, verified as supported in the target region."
  type        = string

  validation {
    condition     = can(regex("^1\\.[0-9]+$", var.kubernetes_version))
    error_message = "kubernetes_version must be an EKS minor version such as 1.36."
  }
}

variable "vpc_cidr" {
  description = "Non-overlapping IPv4 /16 CIDR for the dedicated VPC."
  type        = string

  validation {
    condition     = can(cidrnetmask(var.vpc_cidr)) && try(cidrnetmask(var.vpc_cidr) == "255.255.0.0", false)
    error_message = "vpc_cidr must be an IPv4 /16 network."
  }
}

variable "availability_zones" {
  description = "Three distinct availability zones in the selected region."
  type        = list(string)

  validation {
    condition     = length(var.availability_zones) == 3 && length(toset(var.availability_zones)) == 3
    error_message = "availability_zones must contain three distinct zones."
  }
}

variable "operator_cidrs" {
  description = "Routed IPv4 CIDRs permitted to reach the private Kubernetes API."
  type        = set(string)

  validation {
    condition     = length(var.operator_cidrs) > 0 && alltrue([for cidr in var.operator_cidrs : try(cidrnetmask(cidr) != "0.0.0.0", false)])
    error_message = "operator_cidrs must contain specific IPv4 CIDRs, not a default route."
  }
}

variable "cluster_admin_role_arn" {
  description = "Existing IAM role granted cluster administrator access."
  type        = string

  validation {
    condition     = can(regex("^arn:[^:]+:iam::[0-9]{12}:role/.+$", var.cluster_admin_role_arn))
    error_message = "cluster_admin_role_arn must be an IAM role ARN."
  }
}

variable "node_instance_type" {
  description = "On-demand x86 instance type used by each managed node group."
  type        = string
  default     = "m6i.large"
}

variable "database_identifier" {
  description = "Unique lowercase RDS instance identifier."
  type        = string

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{0,61}[a-z0-9]$", var.database_identifier)) && !strcontains(var.database_identifier, "--")
    error_message = "database_identifier must be a valid lowercase RDS identifier."
  }
}

variable "database_engine_version" {
  description = "RDS PostgreSQL version supporting pgvector, verified in the target region."
  type        = string

  validation {
    condition     = can(regex("^[0-9]+\\.[0-9]+(\\.[0-9]+)?$", var.database_engine_version))
    error_message = "database_engine_version must include a PostgreSQL major and minor version."
  }
}

variable "database_instance_class" {
  description = "RDS instance class sized for the expected workload."
  type        = string

  validation {
    condition     = can(regex("^db\\.[a-z0-9]+\\.[a-z0-9]+$", var.database_instance_class))
    error_message = "database_instance_class must be an RDS instance class."
  }
}

variable "database_final_snapshot_identifier" {
  description = "Unused RDS snapshot identifier to use if the instance is intentionally deleted."
  type        = string

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{0,253}[a-z0-9]$", var.database_final_snapshot_identifier)) && !strcontains(var.database_final_snapshot_identifier, "--")
    error_message = "database_final_snapshot_identifier must be a valid lowercase snapshot identifier."
  }
}

variable "database_alarm_topic_arn" {
  description = "Existing SNS topic ARN for database operational alarms."
  type        = string

  validation {
    condition     = can(regex("^arn:[^:]+:sns:[^:]+:[0-9]{12}:[A-Za-z0-9_-]+$", var.database_alarm_topic_arn))
    error_message = "database_alarm_topic_arn must be an SNS topic ARN."
  }

  validation {
    condition     = try(split(":", var.database_alarm_topic_arn)[3] == var.region, false)
    error_message = "database_alarm_topic_arn must be in the RDS region."
  }
}
