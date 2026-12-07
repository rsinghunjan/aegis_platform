resource "aws_security_group" "cache" {
  name_prefix = "${var.cluster_name}-cache-"
  description = "Redis broker access from EKS nodes"
  vpc_id      = module.vpc.vpc_id
  tags        = local.tags
}

resource "aws_vpc_security_group_ingress_rule" "cache_from_nodes" {
  security_group_id            = aws_security_group.cache.id
  referenced_security_group_id = module.eks.node_security_group_id
  from_port                    = 6379
  to_port                      = 6379
  ip_protocol                  = "tcp"
  description                  = "Redis from EKS nodes"
}

resource "aws_elasticache_subnet_group" "broker" {
  name       = "${var.cache_identifier}-subnets"
  subnet_ids = module.vpc.database_subnets
  tags       = local.tags
}

resource "aws_elasticache_parameter_group" "broker" {
  name   = "${var.cache_identifier}-params"
  family = "redis7"

  parameter {
    name  = "maxmemory-policy"
    value = "noeviction"
  }

  tags = local.tags
}

resource "aws_elasticache_user" "disabled_default" {
  user_id              = "${var.cache_identifier}-default"
  user_name            = "default"
  engine               = "redis"
  access_string        = "off ~* -@all"
  no_password_required = true
  tags                 = local.tags
}

resource "aws_elasticache_user" "broker" {
  user_id       = "${var.cache_identifier}-broker"
  user_name     = "${var.cache_identifier}-broker"
  engine        = "redis"
  access_string = "on ~* &* +@all -@dangerous"
  authentication_mode {
    type = "iam"
  }
  tags = local.tags
}

resource "aws_elasticache_user_group" "broker" {
  engine        = "redis"
  user_group_id = "${var.cache_identifier}-users"
  user_ids = [
    aws_elasticache_user.disabled_default.user_id,
    aws_elasticache_user.broker.user_id,
  ]
  tags = local.tags
}

resource "aws_elasticache_replication_group" "broker" {
  replication_group_id        = var.cache_identifier
  description                 = "Aegis agent broker and result backend"
  engine                      = "redis"
  engine_version              = var.cache_engine_version
  node_type                   = var.cache_node_type
  num_cache_clusters          = 3
  preferred_cache_cluster_azs = var.availability_zones
  automatic_failover_enabled  = true
  multi_az_enabled            = true
  at_rest_encryption_enabled  = true
  transit_encryption_enabled  = true
  transit_encryption_mode     = "required"
  subnet_group_name           = aws_elasticache_subnet_group.broker.name
  parameter_group_name        = aws_elasticache_parameter_group.broker.name
  security_group_ids          = [aws_security_group.cache.id]
  user_group_ids              = [aws_elasticache_user_group.broker.id]
  snapshot_retention_limit    = 7
  final_snapshot_identifier   = var.cache_final_snapshot_identifier
  notification_topic_arn      = var.database_alarm_topic_arn
  auto_minor_version_upgrade  = true
  tags                        = local.tags

  lifecycle {
    prevent_destroy = true
  }
}

data "aws_iam_policy_document" "cache_connect" {
  statement {
    actions   = ["elasticache:Connect"]
    resources = [aws_elasticache_replication_group.broker.arn, aws_elasticache_user.broker.arn]
  }
}

data "aws_iam_policy_document" "cache_assume_role" {
  for_each = {
    api    = var.api_service_account
    worker = var.worker_service_account
  }

  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [module.eks.oidc_provider_arn]
    }
    condition {
      test     = "StringEquals"
      variable = "${replace(module.eks.cluster_oidc_issuer_url, "https://", "")}:aud"
      values   = ["sts.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "${replace(module.eks.cluster_oidc_issuer_url, "https://", "")}:sub"
      values   = ["system:serviceaccount:${var.workload_namespace}:${each.value}"]
    }
  }
}

resource "aws_iam_role" "cache_workload" {
  for_each           = data.aws_iam_policy_document.cache_assume_role
  name_prefix        = "aegis-cache-${each.key}-"
  assume_role_policy = each.value.json
  tags               = local.tags
}

resource "aws_iam_role_policy" "cache_connect" {
  for_each = aws_iam_role.cache_workload
  name     = "elasticache-connect"
  role     = each.value.id
  policy   = data.aws_iam_policy_document.cache_connect.json
}

resource "aws_cloudwatch_metric_alarm" "cache_memory" {
  alarm_name          = "${var.cache_identifier}-high-memory"
  namespace           = "AWS/ElastiCache"
  metric_name         = "DatabaseMemoryUsageCountedForEvictPercentage"
  statistic           = "Maximum"
  period              = 300
  evaluation_periods  = 2
  threshold           = 80
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = [var.database_alarm_topic_arn]
  dimensions          = { ReplicationGroupId = aws_elasticache_replication_group.broker.id }
  tags                = local.tags
}
