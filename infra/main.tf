terraform {
  required_version = ">= 1.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
  backend "s3" {
    bucket         = "turnstile-tfstate-533267258830"
    key            = "infra/terraform.tfstate"
    region         = "us-east-1"
    dynamodb_table = "turnstile-terraform-lock"
    encrypt        = true
  }
}

provider "aws" {
  region = "us-east-1"
}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
  filter {
    name   = "default-for-az"
    values = ["true"]
  }
  filter {
    name   = "availability-zone"
    values = ["us-east-1a", "us-east-1b", "us-east-1c", "us-east-1d", "us-east-1f"]
  }
}

data "aws_ssm_parameter" "al2023_ami" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
}

data "aws_ssm_parameter" "github_token" {
  name            = "/turnstile/github-runner-pat"
  with_decryption = true
}

# --- IAM ---

resource "aws_iam_role" "runner" {
  name = "turnstile-gh-runner"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "ssm_read" {
  name = "ssm-read-github-token"
  role = aws_iam_role.runner.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["ssm:GetParameter"]
      Resource = "arn:aws:ssm:us-east-1:${data.aws_caller_identity.current.account_id}:parameter/turnstile/github-runner-pat"
    }]
  })
}

data "aws_caller_identity" "current" {}

resource "aws_iam_instance_profile" "runner" {
  name = "turnstile-gh-runner"
  role = aws_iam_role.runner.name
}

# --- Security Group ---

resource "aws_security_group" "runner" {
  name        = "turnstile-gh-runner"
  description = "GitHub Actions self-hosted runner - egress only"
  vpc_id      = data.aws_vpc.default.id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# --- Launch Template ---

resource "aws_launch_template" "runner" {
  name_prefix   = "turnstile-gh-runner-"
  image_id      = data.aws_ssm_parameter.al2023_ami.value
  instance_type = var.instance_type

  iam_instance_profile {
    arn = aws_iam_instance_profile.runner.arn
  }

  vpc_security_group_ids = [aws_security_group.runner.id]

  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      volume_size = 500
      volume_type = "gp3"
    }
  }

  user_data = base64encode(templatefile("${path.module}/user-data.sh", {
    github_owner   = var.github_owner
    github_repo    = var.github_repo
    runner_version = var.runner_version
  }))

  tag_specifications {
    resource_type = "instance"
    tags = {
      Name = "turnstile-gh-runner"
    }
  }
}

# --- ASG ---

resource "aws_autoscaling_group" "runner" {
  name                = "turnstile-gh-runner"
  min_size            = 3
  max_size            = 3
  desired_capacity    = 3
  vpc_zone_identifier = data.aws_subnets.default.ids

  launch_template {
    id      = aws_launch_template.runner.id
    version = "$Latest"
  }

  tag {
    key                 = "Name"
    value               = "turnstile-gh-runner"
    propagate_at_launch = true
  }
}

# --- CodeArtifact ---

resource "aws_codeartifact_domain" "turnstile" {
  domain = "turnstile"
}

resource "aws_codeartifact_repository" "python" {
  repository = "python"
  domain     = aws_codeartifact_domain.turnstile.domain
}

resource "aws_iam_role_policy" "codeartifact_publish" {
  name = "codeartifact-publish"
  role = aws_iam_role.runner.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["codeartifact:GetAuthorizationToken"]
        Resource = aws_codeartifact_domain.turnstile.arn
      },
      {
        Effect = "Allow"
        Action = [
          "codeartifact:GetRepositoryEndpoint",
          "codeartifact:ReadFromRepository",
        ]
        Resource = aws_codeartifact_repository.python.arn
      },
      {
        Effect = "Allow"
        Action = [
          "codeartifact:PublishPackageVersion",
          "codeartifact:PutPackageMetadata",
        ]
        Resource = "${replace(aws_codeartifact_repository.python.arn, ":repository/", ":package/")}/*"
      },
      {
        Effect   = "Allow"
        Action   = ["sts:GetServiceBearerToken"]
        Resource = "*"
        Condition = {
          StringEquals = {
            "sts:AWSServiceName" = "codeartifact.amazonaws.com"
          }
        }
      },
    ]
  })
}
