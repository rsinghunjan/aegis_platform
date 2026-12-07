output "vpc_id" {
  value = module.vpc.vpc_id
}

output "private_subnet_ids" {
  value = module.vpc.private_subnets
}

output "cluster_name" {
  value = module.eks.cluster_name
}

output "cluster_endpoint" {
  value = module.eks.cluster_endpoint
}

output "cluster_oidc_provider_arn" {
  value = module.eks.oidc_provider_arn
}

output "database_endpoint" {
  value = aws_db_instance.database.address
}

output "database_master_secret_arn" {
  value = aws_db_instance.database.master_user_secret[0].secret_arn
}

output "cache_primary_endpoint" {
  value = aws_elasticache_replication_group.broker.primary_endpoint_address
}

output "cache_iam_user" {
  value = aws_elasticache_user.broker.user_name
}

output "cache_workload_role_arns" {
  value = { for name, role in aws_iam_role.cache_workload : name => role.arn }
}
