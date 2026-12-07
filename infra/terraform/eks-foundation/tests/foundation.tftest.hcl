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
    cluster_name                       = "aegis-test"
    kubernetes_version                 = "1.36"
    vpc_cidr                           = "10.77.0.0/16"
    availability_zones                 = ["us-east-1a", "us-east-1b", "us-east-1c"]
    operator_cidrs                     = ["10.10.0.0/16"]
    cluster_admin_role_arn             = "arn:aws:iam::123456789012:role/aegis-admin"
    database_identifier                = "aegis-test-db"
    database_engine_version            = "16.4"
    database_instance_class            = "db.m6g.large"
    database_final_snapshot_identifier = "aegis-test-final"
    database_alarm_topic_arn           = "arn:aws:sns:us-east-1:123456789012:database-alarms"
    cache_identifier                   = "aegis-test-cache"
    cache_node_type                    = "cache.m6g.large"
    cache_final_snapshot_identifier    = "aegis-test-cache-final"
    cache_engine_version               = "7.1"
    workload_namespace                 = "aegis"
    api_service_account                = "aegis-api"
    worker_service_account             = "aegis-worker"
  }

  assert {
    condition     = module.vpc.private_subnets_cidr_blocks == tolist(["10.77.0.0/20", "10.77.16.0/20", "10.77.32.0/20"])
    error_message = "Private subnets must span three distinct CIDR ranges."
  }

  assert {
    condition     = module.vpc.database_subnets_cidr_blocks == tolist(["10.77.96.0/20", "10.77.112.0/20", "10.77.128.0/20"])
    error_message = "Database subnets must be separate from public and node subnets."
  }

  assert {
    condition     = aws_vpc_security_group_ingress_rule.operator_api["10.10.0.0/16"].from_port == 443
    error_message = "Operator access must be limited to the Kubernetes API port."
  }

  assert {
    condition     = length(module.eks.eks_managed_node_groups) == 3
    error_message = "An EKS managed node group is required in each zone."
  }

  assert {
    condition     = aws_db_instance.database.multi_az && !aws_db_instance.database.publicly_accessible && aws_db_instance.database.storage_encrypted && aws_db_instance.database.backup_retention_period == 35 && aws_db_instance.database.manage_master_user_password
    error_message = "The database must be private, Multi-AZ, encrypted, and backed up with managed credentials."
  }

  assert {
    condition     = aws_vpc_security_group_ingress_rule.database_from_nodes.from_port == 5432 && aws_vpc_security_group_ingress_rule.database_from_nodes.to_port == 5432
    error_message = "Database ingress must be limited to PostgreSQL."
  }

  assert {
    condition     = one(aws_db_parameter_group.database.parameter).name == "rds.force_ssl" && one(aws_db_parameter_group.database.parameter).value == "1"
    error_message = "PostgreSQL must require TLS."
  }

  assert {
    condition     = aws_elasticache_replication_group.broker.at_rest_encryption_enabled && aws_elasticache_replication_group.broker.transit_encryption_enabled && aws_elasticache_replication_group.broker.transit_encryption_mode == "required" && aws_elasticache_replication_group.broker.multi_az_enabled && aws_elasticache_replication_group.broker.automatic_failover_enabled
    error_message = "Redis must require TLS, encryption at rest and Multi-AZ failover."
  }

  assert {
    condition     = aws_elasticache_user.disabled_default.access_string == "off ~* -@all" && one(aws_elasticache_user.broker.authentication_mode).type == "iam"
    error_message = "The default Redis user must be disabled and the broker must use IAM."
  }

  assert {
    condition     = one(aws_elasticache_parameter_group.broker.parameter).name == "maxmemory-policy" && one(aws_elasticache_parameter_group.broker.parameter).value == "noeviction"
    error_message = "The Redis broker must not evict queued messages under memory pressure."
  }
}

run "reject_unrestricted_operator_network" {
  command = plan

  variables {
    cluster_name                       = "aegis-test"
    kubernetes_version                 = "1.36"
    vpc_cidr                           = "10.77.0.0/16"
    availability_zones                 = ["us-east-1a", "us-east-1b", "us-east-1c"]
    operator_cidrs                     = ["0.0.0.0/0"]
    cluster_admin_role_arn             = "arn:aws:iam::123456789012:role/aegis-admin"
    database_identifier                = "aegis-test-db"
    database_engine_version            = "16.4"
    database_instance_class            = "db.m6g.large"
    database_final_snapshot_identifier = "aegis-test-final"
    database_alarm_topic_arn           = "arn:aws:sns:us-east-1:123456789012:database-alarms"
    cache_identifier                   = "aegis-test-cache"
    cache_node_type                    = "cache.m6g.large"
    cache_final_snapshot_identifier    = "aegis-test-cache-final"
    cache_engine_version               = "7.1"
    workload_namespace                 = "aegis"
    api_service_account                = "aegis-api"
    worker_service_account             = "aegis-worker"
  }

  expect_failures = [var.operator_cidrs]
}
