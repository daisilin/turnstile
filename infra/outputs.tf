output "asg_name" {
  value = aws_autoscaling_group.runner.name
}

output "security_group_id" {
  value = aws_security_group.runner.id
}

output "codeartifact_domain" {
  value = aws_codeartifact_domain.turnstile.domain
}

output "codeartifact_repository" {
  value = aws_codeartifact_repository.python.repository
}
